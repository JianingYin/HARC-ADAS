
import os
import json
import argparse
import warnings
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore", category=RuntimeWarning)

DEFAULT_DATA_PATH = r"F:\ADNI\PredictionAD\ADNI-MultiPredict\data\AD_multimodal_master_table_with_roi.csv"

CSF_ABETA_COL = "CSF_ABETA42"
CSF_COLS = ["CSF_ABETA42", "CSF_TAU", "CSF_PTAU"]
DEMOGRAPHIC_COLS = ["AGE", "PTGENDER", "PTEDUCAT"]

MRI_ROI_COLS = [
    "MRI_ROI_hippocampus__volume_ratio_to_brain",
    "MRI_ROI_amygdala__volume_ratio_to_brain",
    "MRI_ROI_parahippocampal__volume_ratio_to_brain",
    "MRI_ROI_fusiform__volume_ratio_to_brain",
    "MRI_ROI_medial_temporal_composite__volume_ratio_to_brain",
    "MRI_ROI_lateral_temporal_composite__volume_ratio_to_brain",
    "MRI_ROI_parietal_composite__volume_ratio_to_brain",
    "MRI_ROI_frontal_composite__volume_ratio_to_brain",
]

FDG_ROI_COLS = [
    "FDG_ROI_posterior_cingulate__mean",
    "FDG_ROI_precuneus__mean",
    "FDG_ROI_angular__mean",
    "FDG_ROI_inferior_parietal__mean",
    "FDG_ROI_middle_temporal__mean",
    "FDG_ROI_inferior_temporal__mean",
    "FDG_ROI_parietal_composite__mean",
    "FDG_ROI_fdg_ad_meta_roi__mean",
]

ABETA_ROI_COLS = [
    "ABETA_ROI_amyloid_cortical_composite__mean",
    "ABETA_ROI_posterior_cingulate__mean",
    "ABETA_ROI_precuneus__mean",
    "ABETA_ROI_angular__mean",
    "ABETA_ROI_middle_temporal__mean",
    "ABETA_ROI_inferior_temporal__mean",
    "ABETA_ROI_parietal_composite__mean",
    "ABETA_ROI_frontal_composite__mean",
]

AVAIL_COLS = ["MRI_ROI_available", "FDG_ROI_available", "ABETA_ROI_available"]
GAP_COLS = ["MRI_ROI_match_gap_days", "FDG_ROI_match_gap_days", "ABETA_ROI_match_gap_days"]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def find_adas_col(df: pd.DataFrame) -> str:
    candidates = ["ADAS-13", "ADAS13", "ADAS_13", "adas13", "ADAS"]
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"Cannot find ADAS column. Tried: {candidates}")


def normalize_gender_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors="coerce").astype(float)
    mapping = {
        "male": 1.0, "m": 1.0, "1": 1.0, "男": 1.0,
        "female": 0.0, "f": 0.0, "0": 0.0, "女": 0.0,
    }
    return s.astype(str).str.strip().str.lower().map(mapping).astype(float)


def load_table(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        df = pd.read_csv(path, low_memory=False)
    elif ext in [".xlsx", ".xls"]:
        df = pd.read_excel(path)
    else:
        raise ValueError(f"Unsupported file: {path}")
    if "patient_id" not in df.columns:
        raise KeyError("patient_id column is required.")
    if "delta_time" not in df.columns:
        raise KeyError("delta_time column is required.")
    df = df.copy()
    df["patient_id"] = df["patient_id"].astype(str)
    if "PTGENDER" in df.columns:
        df["PTGENDER"] = normalize_gender_series(df["PTGENDER"])
    return df


def existing_cols(df: pd.DataFrame, cols: List[str]) -> List[str]:
    return [c for c in cols if c in df.columns]


def to_numeric_frame(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for c in cols:
        if c in df.columns:
            out[c] = pd.to_numeric(df[c], errors="coerce")
    return out


def safe_pearson(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, int]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    n = int(mask.sum())
    if n < 3 or np.nanstd(x[mask]) < 1e-12 or np.nanstd(y[mask]) < 1e-12:
        return np.nan, np.nan, n
    r, p = stats.pearsonr(x[mask], y[mask])
    return float(r), float(p), n


def safe_spearman(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, int]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    n = int(mask.sum())
    if n < 3 or np.nanstd(x[mask]) < 1e-12 or np.nanstd(y[mask]) < 1e-12:
        return np.nan, np.nan, n
    r, p = stats.spearmanr(x[mask], y[mask])
    return float(r), float(p), n


def residualize_array(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    valid = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    resid = np.full_like(y, np.nan, dtype=float)
    if valid.sum() < max(5, X.shape[1] + 2):
        return resid
    lr = LinearRegression()
    lr.fit(X[valid], y[valid])
    resid[valid] = y[valid] - lr.predict(X[valid])
    return resid


def partial_corr_residual_method(df: pd.DataFrame, x_col: str, y_col: str, covariates: List[str], method: str = "pearson") -> Tuple[float, float, int]:
    cols = [x_col, y_col] + covariates
    sub = to_numeric_frame(df, [c for c in cols if c in df.columns]).dropna()
    if x_col not in sub.columns or y_col not in sub.columns:
        return np.nan, np.nan, 0
    covs = [c for c in covariates if c in sub.columns]
    if len(covs) == 0:
        if method == "spearman":
            return safe_spearman(sub[x_col].values, sub[y_col].values)
        return safe_pearson(sub[x_col].values, sub[y_col].values)
    if len(sub) < max(8, len(covs) + 5):
        return np.nan, np.nan, int(len(sub))
    X = sub[covs].values.astype(float)
    x_res = residualize_array(sub[x_col].values.astype(float), X)
    y_res = residualize_array(sub[y_col].values.astype(float), X)
    if method == "spearman":
        return safe_spearman(x_res, y_res)
    return safe_pearson(x_res, y_res)


def bootstrap_corr_by_patient(df: pd.DataFrame, x_col: str, y_col: str, n_boot: int = 1000, seed: int = 42) -> Tuple[float, float]:
    sub = df[["patient_id", x_col, y_col]].copy()
    sub[x_col] = pd.to_numeric(sub[x_col], errors="coerce")
    sub[y_col] = pd.to_numeric(sub[y_col], errors="coerce")
    sub = sub.dropna()
    if len(sub) < 5 or sub["patient_id"].nunique() < 5:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    pids = sub["patient_id"].dropna().unique()
    vals = []
    for _ in range(n_boot):
        sample_pids = rng.choice(pids, size=len(pids), replace=True)
        boot = pd.concat([sub[sub["patient_id"] == pid] for pid in sample_pids], ignore_index=True)
        r, _, n = safe_pearson(boot[x_col].values, boot[y_col].values)
        if np.isfinite(r):
            vals.append(r)
    if len(vals) < 20:
        return np.nan, np.nan
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() == 0:
        return {"n": 0, "mae": np.nan, "rmse": np.nan, "r2": np.nan}
    yt = y_true[mask]
    yp = y_pred[mask]
    mae = float(np.mean(np.abs(yt - yp)))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan
    return {"n": int(mask.sum()), "mae": mae, "rmse": rmse, "r2": r2}


def sort_visits(pdf: pd.DataFrame) -> pd.DataFrame:
    out = pdf.copy()
    out["__delta__"] = pd.to_numeric(out["delta_time"], errors="coerce")
    if "visit_time" in out.columns:
        out["__visit__"] = pd.to_datetime(out["visit_time"], errors="coerce")
    else:
        out["__visit__"] = pd.NaT
    out = out.sort_values(["__delta__", "__visit__"], kind="mergesort")
    return out.drop(columns=["__delta__", "__visit__"])


def build_next_visit_samples(df: pd.DataFrame) -> pd.DataFrame:
    adas_col = find_adas_col(df)
    rows = []
    for pid, pdf in df.groupby("patient_id"):
        pdf = sort_visits(pdf)
        records = pdf.to_dict("records")
        if len(records) < 2:
            continue
        hist_adas = []
        for i in range(len(records) - 1):
            curr = records[i]
            nxt = records[i + 1]
            curr_adas = pd.to_numeric(pd.Series([curr.get(adas_col)]), errors="coerce").iloc[0]
            next_adas = pd.to_numeric(pd.Series([nxt.get(adas_col)]), errors="coerce").iloc[0]
            if not np.isfinite(curr_adas) or not np.isfinite(next_adas):
                continue
            hist_vals = []
            for j in range(i + 1):
                v = pd.to_numeric(pd.Series([records[j].get(adas_col)]), errors="coerce").iloc[0]
                if np.isfinite(v):
                    hist_vals.append(float(v))
            if len(hist_vals) == 0:
                continue
            curr_delta = pd.to_numeric(pd.Series([curr.get("delta_time")]), errors="coerce").iloc[0]
            next_delta = pd.to_numeric(pd.Series([nxt.get("delta_time")]), errors="coerce").iloc[0]
            horizon = float(next_delta - curr_delta) if np.isfinite(curr_delta) and np.isfinite(next_delta) else np.nan
            slope = hist_vals[-1] - hist_vals[-2] if len(hist_vals) >= 2 else 0.0
            row = {
                "sample_key": f"{pid}__step_{i}",
                "patient_id": str(pid),
                "y_true": float(next_adas),
                "current_adas": float(curr_adas),
                "history_len": int(i + 1),
                "history_adas_mean": float(np.mean(hist_vals)),
                "history_adas_std": float(np.std(hist_vals)) if len(hist_vals) >= 2 else 0.0,
                "history_adas_slope_last": float(slope),
                "current_delta_time": float(curr_delta) if np.isfinite(curr_delta) else np.nan,
                "target_delta_time": float(next_delta) if np.isfinite(next_delta) else np.nan,
                "horizon": float(max(0.0, horizon)) if np.isfinite(horizon) else np.nan,
            }
            for c in CSF_COLS + DEMOGRAPHIC_COLS + MRI_ROI_COLS + FDG_ROI_COLS + ABETA_ROI_COLS + AVAIL_COLS + GAP_COLS:
                if c in df.columns:
                    row[c] = curr.get(c, np.nan)
            rows.append(row)
    out = pd.DataFrame(rows)
    if len(out) == 0:
        raise RuntimeError("No next-visit samples could be built. Check patient_id, delta_time, and ADAS column.")
    return out


def add_availability_flags(samples: pd.DataFrame) -> pd.DataFrame:
    out = samples.copy()
    for col, roi_cols, prefix in [
        ("MRI_ROI_available", MRI_ROI_COLS, "has_mri"),
        ("FDG_ROI_available", FDG_ROI_COLS, "has_fdg"),
        ("ABETA_ROI_available", ABETA_ROI_COLS, "has_abeta"),
    ]:
        if col in out.columns:
            out[prefix] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype(int)
        else:
            cols = existing_cols(out, roi_cols)
            out[prefix] = out[cols].notna().any(axis=1).astype(int) if cols else 0
    out["has_csf"] = out[existing_cols(out, CSF_COLS)].notna().any(axis=1).astype(int)
    out["has_any_image"] = ((out["has_mri"] == 1) | (out["has_fdg"] == 1) | (out["has_abeta"] == 1)).astype(int)
    out["has_csf_and_image"] = ((out["has_csf"] == 1) & (out["has_any_image"] == 1)).astype(int)
    return out


def add_missing_indicators(X: pd.DataFrame) -> pd.DataFrame:
    out = X.copy()
    for c in list(X.columns):
        out[f"{c}__missing"] = X[c].isna().astype(float)
    return out


def prepare_X(df: pd.DataFrame, cols: List[str], add_indicators: bool = True) -> pd.DataFrame:
    cols = [c for c in cols if c in df.columns]
    X = to_numeric_frame(df, cols)
    if add_indicators:
        X = add_missing_indicators(X)
    return X


def make_ridge_pipeline(alpha: float = 10.0) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=alpha, random_state=0)),
    ])


def make_hgb_model(seed: int = 42, max_iter: int = 200, learning_rate: float = 0.04):
    return HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=max_iter,
        learning_rate=learning_rate,
        max_leaf_nodes=15,
        l2_regularization=0.05,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=seed,
    )


def grouped_split(samples: pd.DataFrame, seed: int, train_ratio: float = 0.70, val_ratio: float = 0.15) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    groups = samples["patient_id"].astype(str).values
    idx = np.arange(len(samples))
    gss1 = GroupShuffleSplit(n_splits=1, train_size=train_ratio, random_state=seed)
    train_idx, rest_idx = next(gss1.split(idx, groups=groups))
    rest_groups = groups[rest_idx]
    val_frac = val_ratio / max(1e-9, (1.0 - train_ratio))
    gss2 = GroupShuffleSplit(n_splits=1, train_size=val_frac, random_state=seed + 17)
    val_rel, test_rel = next(gss2.split(rest_idx, groups=rest_groups))
    return train_idx, rest_idx[val_rel], rest_idx[test_rel]


def paired_bootstrap_delta_mae(df: pd.DataFrame, pred_a: str, pred_b: str, n_boot: int = 1000, seed: int = 42) -> Dict[str, float]:
    # Returns MAE(pred_b) - MAE(pred_a); negative means pred_b is better.
    needed = ["patient_id", "y_true", pred_a, pred_b]
    sub = df[needed].copy().dropna()
    if len(sub) == 0:
        return {"delta_mae": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_two_sided": np.nan}
    sub["err_a"] = np.abs(sub["y_true"].values - sub[pred_a].values)
    sub["err_b"] = np.abs(sub["y_true"].values - sub[pred_b].values)
    delta = float(sub["err_b"].mean() - sub["err_a"].mean())
    pids = sub["patient_id"].astype(str).unique()
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        bpid = rng.choice(pids, size=len(pids), replace=True)
        boot = pd.concat([sub[sub["patient_id"].astype(str) == pid] for pid in bpid], ignore_index=True)
        vals.append(float(boot["err_b"].mean() - boot["err_a"].mean()))
    vals = np.asarray(vals)
    ci_low, ci_high = np.percentile(vals, [2.5, 97.5])
    p_two = 2.0 * min(np.mean(vals <= 0), np.mean(vals >= 0))
    return {"delta_mae": delta, "ci_low": float(ci_low), "ci_high": float(ci_high), "p_two_sided": float(min(1.0, p_two))}


def plot_bar_with_values(names, values, out_path, title, ylabel="MAE"):
    fig, ax = plt.subplots(figsize=(max(7, len(names) * 1.4), 5))
    x = np.arange(len(names))
    ax.bar(x, values)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    for i, v in enumerate(values):
        if np.isfinite(v):
            ax.text(i, v, f"{v:.4f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_delta_ci(names, deltas, lows, highs, out_path, title):
    fig, ax = plt.subplots(figsize=(max(7, len(names) * 1.5), 5))
    x = np.arange(len(names))
    yerr = np.vstack([np.asarray(deltas) - np.asarray(lows), np.asarray(highs) - np.asarray(deltas)])
    ax.errorbar(x, deltas, yerr=yerr, fmt="o", capsize=5)
    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_ylabel("ΔMAE")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_json(obj: Dict, path: str) -> None:
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=conv)


BACKBONE_FEATURES = [
    "current_adas", "history_len", "history_adas_mean", "history_adas_std", "history_adas_slope_last",
    "current_delta_time", "target_delta_time", "horizon",
]

MODEL_SEQUENCES = {
    "backbone": [],
    "backbone_plus_csf": CSF_COLS + DEMOGRAPHIC_COLS + ["has_csf"],
    "backbone_plus_csf_mri": CSF_COLS + DEMOGRAPHIC_COLS + ["has_csf", "has_mri"] + MRI_ROI_COLS + ["MRI_ROI_match_gap_days"],
    "backbone_plus_csf_mri_fdg": CSF_COLS + DEMOGRAPHIC_COLS + ["has_csf", "has_mri", "has_fdg"] + MRI_ROI_COLS + FDG_ROI_COLS + ["MRI_ROI_match_gap_days", "FDG_ROI_match_gap_days"],
    "backbone_plus_csf_mri_fdg_abeta": CSF_COLS + DEMOGRAPHIC_COLS + ["has_csf", "has_mri", "has_fdg", "has_abeta"] + MRI_ROI_COLS + FDG_ROI_COLS + ABETA_ROI_COLS + ["MRI_ROI_match_gap_days", "FDG_ROI_match_gap_days", "ABETA_ROI_match_gap_days"],
}


def fit_predict_one_split(samples: pd.DataFrame, train_idx, val_idx, test_idx, seed: int, args) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train = samples.iloc[train_idx].copy()
    val = samples.iloc[val_idx].copy()
    test = samples.iloc[test_idx].copy()

    # Backbone proxy: ADAS-history-only model. This is not intended to replace your GRU-D; it is a controlled modality-increment screen.
    X_base_train = prepare_X(train, BACKBONE_FEATURES, add_indicators=True)
    X_base_val = prepare_X(val, BACKBONE_FEATURES, add_indicators=True)
    X_base_test = prepare_X(test, BACKBONE_FEATURES, add_indicators=True)
    y_train = train["y_true"].values.astype(float)
    y_val = val["y_true"].values.astype(float)
    y_test = test["y_true"].values.astype(float)

    if args.model_type == "ridge":
        base_model = make_ridge_pipeline(alpha=args.ridge_alpha)
    else:
        base_model = make_hgb_model(seed=seed, max_iter=args.max_iter, learning_rate=args.learning_rate)
    base_model.fit(X_base_train, y_train)
    train["pred_backbone"] = base_model.predict(X_base_train)
    val["pred_backbone"] = base_model.predict(X_base_val)
    test["pred_backbone"] = base_model.predict(X_base_test)
    train["residual_base"] = train["y_true"] - train["pred_backbone"]

    prev_name = "backbone"
    test_rows = []
    pred_cols = {"backbone": "pred_backbone"}

    for name, extra_cols in MODEL_SEQUENCES.items():
        if name == "backbone":
            continue
        use_cols = existing_cols(samples, extra_cols)
        X_train = prepare_X(train, use_cols, add_indicators=True)
        X_val = prepare_X(val, use_cols, add_indicators=True)
        X_test = prepare_X(test, use_cols, add_indicators=True)
        if args.model_type == "ridge":
            res_model = make_ridge_pipeline(alpha=args.residual_ridge_alpha)
        else:
            res_model = make_hgb_model(seed=seed + 100, max_iter=args.max_iter, learning_rate=args.learning_rate)
        res_model.fit(X_train, train["residual_base"].values.astype(float))
        pred_col = f"pred_{name}"
        train[pred_col] = train["pred_backbone"] + res_model.predict(X_train)
        val[pred_col] = val["pred_backbone"] + res_model.predict(X_val)
        test[pred_col] = test["pred_backbone"] + res_model.predict(X_test)
        pred_cols[name] = pred_col
        prev_name = name

    # Metrics for this split.
    metrics = []
    for name, col in pred_cols.items():
        m = compute_metrics(test["y_true"].values, test[col].values)
        m.update({"seed": seed, "model": name, "pred_col": col, "n_test": len(test)})
        metrics.append(m)
    metrics_df = pd.DataFrame(metrics)

    # Sequential incremental deltas.
    order = list(MODEL_SEQUENCES.keys())
    delta_rows = []
    for a, b in zip(order[:-1], order[1:]):
        boot = paired_bootstrap_delta_mae(test.rename(columns={pred_cols[a]: f"pred_{a}", pred_cols[b]: f"pred_{b}"}), f"pred_{a}", f"pred_{b}", n_boot=args.bootstrap, seed=seed)
        delta_rows.append({"seed": seed, "from_model": a, "to_model": b, **boot})
    delta_df = pd.DataFrame(delta_rows)

    # Save predictions for optional inspection.
    keep_cols = ["sample_key", "patient_id", "y_true", "has_csf", "has_mri", "has_fdg", "has_abeta", "has_any_image", "has_csf_and_image"]
    keep_cols = [c for c in keep_cols if c in test.columns]
    pred_df = test[keep_cols + list(pred_cols.values())].copy()
    pred_df["seed"] = seed
    return metrics_df, delta_df, pred_df


def main(args):
    ensure_dir(args.output_dir)
    df = load_table(args.data_path)
    print(f"[Info] Loaded table: {df.shape}")
    samples = build_next_visit_samples(df)
    samples = add_availability_flags(samples)
    print(f"[Info] Built next-visit samples: {samples.shape}; patients={samples['patient_id'].nunique()}")

    all_metrics, all_deltas, all_preds = [], [], []
    for i in range(args.n_repeats):
        seed = args.seed + i * 101
        tr, va, te = grouped_split(samples, seed=seed, train_ratio=args.train_ratio, val_ratio=args.val_ratio)
        metrics_df, delta_df, pred_df = fit_predict_one_split(samples, tr, va, te, seed, args)
        all_metrics.append(metrics_df)
        all_deltas.append(delta_df)
        all_preds.append(pred_df)
        print(f"[Info] repeat={i+1}/{args.n_repeats}, seed={seed}, test n={len(te)}")

    metrics = pd.concat(all_metrics, ignore_index=True)
    deltas = pd.concat(all_deltas, ignore_index=True)
    preds = pd.concat(all_preds, ignore_index=True)
    metrics.to_csv(os.path.join(args.output_dir, "01_conditional_increment_metrics_by_seed.csv"), index=False)
    deltas.to_csv(os.path.join(args.output_dir, "02_sequential_delta_mae_by_seed.csv"), index=False)
    preds.to_csv(os.path.join(args.output_dir, "03_test_predictions_all_repeats.csv"), index=False)

    # Aggregate metrics.
    agg = metrics.groupby("model").agg(
        mean_mae=("mae", "mean"), std_mae=("mae", "std"),
        mean_rmse=("rmse", "mean"), std_rmse=("rmse", "std"),
        mean_r2=("r2", "mean"), std_r2=("r2", "std"),
        n_repeats=("seed", "nunique"),
    ).reset_index()
    order = list(MODEL_SEQUENCES.keys())
    agg["model"] = pd.Categorical(agg["model"], categories=order, ordered=True)
    agg = agg.sort_values("model")
    agg.to_csv(os.path.join(args.output_dir, "04_conditional_increment_metrics_summary.csv"), index=False)

    delta_agg = deltas.groupby(["from_model", "to_model"]).agg(
        mean_delta_mae=("delta_mae", "mean"), std_delta_mae=("delta_mae", "std"),
        mean_ci_low=("ci_low", "mean"), mean_ci_high=("ci_high", "mean"),
        mean_p=("p_two_sided", "mean"), n_repeats=("seed", "nunique")
    ).reset_index()
    delta_agg.to_csv(os.path.join(args.output_dir, "05_sequential_delta_mae_summary.csv"), index=False)

    # Subset summary for the final repeat pooled predictions: model-level metrics by subgroup over pooled repeats.
    subset_defs = {
        "all": np.ones(len(preds), dtype=bool),
        "has_csf": preds.get("has_csf", pd.Series(0, index=preds.index)).astype(int).values == 1,
        "has_any_image": preds.get("has_any_image", pd.Series(0, index=preds.index)).astype(int).values == 1,
        "has_csf_and_image": preds.get("has_csf_and_image", pd.Series(0, index=preds.index)).astype(int).values == 1,
        "has_abeta": preds.get("has_abeta", pd.Series(0, index=preds.index)).astype(int).values == 1,
    }
    subset_rows = []
    for subset_name, mask in subset_defs.items():
        sub = preds.loc[mask]
        for model in order:
            col = "pred_backbone" if model == "backbone" else f"pred_{model}"
            if col not in sub.columns:
                continue
            m = compute_metrics(sub["y_true"].values, sub[col].values)
            subset_rows.append({"subset": subset_name, "model": model, **m})
    subset_df = pd.DataFrame(subset_rows)
    subset_df.to_csv(os.path.join(args.output_dir, "06_subset_metrics_pooled_repeats.csv"), index=False)

    # Figures.
    plot_bar_with_values(agg["model"].astype(str).tolist(), agg["mean_mae"].values, os.path.join(args.output_dir, "fig01_mae_by_model_sequence.png"), "Conditional incremental value: MAE by modality sequence")
    plot_delta_ci((delta_agg["from_model"] + "→" + delta_agg["to_model"]).tolist(), delta_agg["mean_delta_mae"].values, delta_agg["mean_ci_low"].values, delta_agg["mean_ci_high"].values, os.path.join(args.output_dir, "fig02_sequential_delta_mae_ci.png"), "Sequential ΔMAE: negative means added modality improved prediction")

    # Heatmap for subset MAE.
    pivot = subset_df.pivot(index="subset", columns="model", values="mae").reindex(columns=order)
    fig, ax = plt.subplots(figsize=(12, max(4, 0.6 * len(pivot))))
    im = ax.imshow(pivot.values, cmap="viridis")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_xticklabels(pivot.columns, rotation=30, ha="right")
    ax.set_yticklabels(pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            ax.text(j, i, f"{val:.3f}" if np.isfinite(val) else "NA", ha="center", va="center", fontsize=8, color="white")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Subset MAE across modality sequence")
    fig.tight_layout()
    fig.savefig(os.path.join(args.output_dir, "fig03_subset_mae_heatmap.png"), dpi=220)
    plt.close(fig)

    summary = {
        "model_sequence": order,
        "main_question": "Does Aβ PET provide conditional incremental value after CSF + MRI + FDG?",
        "key_row_to_check": "backbone_plus_csf_mri_fdg -> backbone_plus_csf_mri_fdg_abeta in 05_sequential_delta_mae_summary.csv",
        "negative_delta_mae_means_added_modality_improved": True,
        "n_next_visit_samples": int(len(samples)),
        "n_patients": int(samples["patient_id"].nunique()),
        "n_repeats": int(args.n_repeats),
        "model_type": args.model_type,
        "note": "This is a controlled tabular residual screen from the master table. For final paper numbers, confirm with your locked GRU-D backbone pipeline."
    }
    save_json(summary, os.path.join(args.output_dir, "analysis2_summary.json"))
    print("[Done] Analysis 2 outputs:", args.output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analysis 2: conditional incremental value of Aβ PET in residual correction")
    parser.add_argument("--data_path", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output_dir", type=str, default=r"F:\ADNI\PredictionAD\ADNI-MultiPredict\utils\analyze_abeta\analysis2_conditional_increment")
    parser.add_argument("--n_repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_ratio", type=float, default=0.70)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--model_type", type=str, default="hgb", choices=["hgb", "ridge"])
    parser.add_argument("--max_iter", type=int, default=200)
    parser.add_argument("--learning_rate", type=float, default=0.04)
    parser.add_argument("--ridge_alpha", type=float, default=10.0)
    parser.add_argument("--residual_ridge_alpha", type=float, default=10.0)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    main(args)
