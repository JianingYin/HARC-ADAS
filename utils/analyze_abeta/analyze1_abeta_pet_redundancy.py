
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


def main(args):
    ensure_dir(args.output_dir)
    df = load_table(args.data_path)
    adas_col = find_adas_col(df)
    print(f"[Info] Loaded table: {df.shape}; ADAS column = {adas_col}")

    abeta_cols = existing_cols(df, ABETA_ROI_COLS)
    if len(abeta_cols) == 0:
        raise KeyError("No ABETA ROI columns found in the table.")
    covariates = existing_cols(df, ["AGE", "PTGENDER", "PTEDUCAT", adas_col, "delta_time"])

    # Use rows with CSF Aβ42 and at least one Aβ PET ROI. If availability exists, require it too.
    sub = df.copy()
    sub[CSF_ABETA_COL] = pd.to_numeric(sub[CSF_ABETA_COL], errors="coerce")
    for c in abeta_cols + covariates:
        if c in sub.columns:
            sub[c] = pd.to_numeric(sub[c], errors="coerce")
    has_roi = sub[abeta_cols].notna().any(axis=1)
    if "ABETA_ROI_available" in sub.columns:
        has_roi = has_roi & (pd.to_numeric(sub["ABETA_ROI_available"], errors="coerce").fillna(0) == 1)
    sub = sub.loc[sub[CSF_ABETA_COL].notna() & has_roi].copy()
    print(f"[Info] Usable rows for Aβ PET ROI vs CSF_ABETA42: {len(sub)}; patients={sub['patient_id'].nunique()}")

    # Pairwise Pearson/Spearman + patient-bootstrap CI.
    rows = []
    for c in abeta_cols:
        r, p, n = safe_pearson(sub[c].values, sub[CSF_ABETA_COL].values)
        rho, sp, ns = safe_spearman(sub[c].values, sub[CSF_ABETA_COL].values)
        lo, hi = bootstrap_corr_by_patient(sub, c, CSF_ABETA_COL, n_boot=args.bootstrap, seed=args.seed)
        rows.append({
            "roi": c,
            "pearson_r": r,
            "pearson_p": p,
            "spearman_rho": rho,
            "spearman_p": sp,
            "bootstrap_pearson_ci_low": lo,
            "bootstrap_pearson_ci_high": hi,
            "sample_count": n,
            "patient_count": int(sub[["patient_id", c, CSF_ABETA_COL]].dropna()["patient_id"].nunique()),
        })
    corr_df = pd.DataFrame(rows).sort_values("pearson_r")
    corr_df.to_csv(os.path.join(args.output_dir, "01_pairwise_abeta_roi_vs_csf_abeta42.csv"), index=False)

    # Partial correlations.
    partial_rows = []
    for c in abeta_cols:
        pr, pp, pn = partial_corr_residual_method(sub, c, CSF_ABETA_COL, covariates, method="pearson")
        sr, sp, sn = partial_corr_residual_method(sub, c, CSF_ABETA_COL, covariates, method="spearman")
        partial_rows.append({
            "roi": c,
            "partial_pearson_r": pr,
            "partial_pearson_p": pp,
            "partial_spearman_rho": sr,
            "partial_spearman_p": sp,
            "sample_count": pn,
            "covariates": ";".join(covariates),
        })
    partial_df = pd.DataFrame(partial_rows).sort_values("partial_pearson_r")
    partial_df.to_csv(os.path.join(args.output_dir, "02_partial_corr_abeta_roi_vs_csf_abeta42.csv"), index=False)

    # PCA on complete Aβ ROI rows.
    pca_sub = sub[["patient_id", CSF_ABETA_COL] + abeta_cols + covariates].copy()
    pca_sub = pca_sub.dropna(subset=abeta_cols + [CSF_ABETA_COL])
    X = pca_sub[abeta_cols].values.astype(float)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    n_comp = min(5, Xs.shape[1], Xs.shape[0])
    pca = PCA(n_components=n_comp, random_state=args.seed)
    scores = pca.fit_transform(Xs)
    pca_var = pd.DataFrame({
        "PC": [f"PC{i+1}" for i in range(n_comp)],
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "cumulative_explained_variance": np.cumsum(pca.explained_variance_ratio_),
    })
    pca_var.to_csv(os.path.join(args.output_dir, "03_abeta_roi_pca_variance.csv"), index=False)
    loadings = pd.DataFrame(pca.components_.T, index=abeta_cols, columns=[f"PC{i+1}" for i in range(n_comp)])
    loadings.to_csv(os.path.join(args.output_dir, "04_abeta_roi_pca_loadings.csv"))

    pc1 = scores[:, 0]
    pc1_r, pc1_p, pc1_n = safe_pearson(pc1, pca_sub[CSF_ABETA_COL].values)
    pc1_rho, pc1_sp, _ = safe_spearman(pc1, pca_sub[CSF_ABETA_COL].values)
    pc1_df = pd.DataFrame({
        "metric": ["PC1_vs_CSF_ABETA42_pearson", "PC1_vs_CSF_ABETA42_spearman"],
        "correlation": [pc1_r, pc1_rho],
        "p_value": [pc1_p, pc1_sp],
        "sample_count": [pc1_n, pc1_n],
    })
    # Partial PC1.
    pca_sub = pca_sub.copy()
    pca_sub["ABETA_ROI_PC1"] = pc1
    pr_pc1, pp_pc1, pn_pc1 = partial_corr_residual_method(pca_sub, "ABETA_ROI_PC1", CSF_ABETA_COL, covariates, method="pearson")
    pc1_df.loc[len(pc1_df)] = ["PC1_vs_CSF_ABETA42_partial_pearson", pr_pc1, pp_pc1, pn_pc1]
    pc1_df.to_csv(os.path.join(args.output_dir, "05_pc1_vs_csf_abeta42.csv"), index=False)

    # Visuals.
    # Pairwise correlation bar.
    fig, ax = plt.subplots(figsize=(11, 5.5))
    y = np.arange(len(corr_df))
    ax.barh(y, corr_df["pearson_r"].values)
    ax.axvline(0, linestyle="--", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels([x.replace("ABETA_ROI_", "") for x in corr_df["roi"]], fontsize=8)
    ax.set_xlabel("Pearson r with CSF_ABETA42")
    ax.set_title("Aβ PET ROI vs CSF_ABETA42: pairwise correlation")
    fig.tight_layout()
    fig.savefig(os.path.join(args.output_dir, "fig01_pairwise_corr_bar.png"), dpi=220)
    plt.close(fig)

    # Partial correlation bar.
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ptmp = partial_df.copy().sort_values("partial_pearson_r")
    y = np.arange(len(ptmp))
    ax.barh(y, ptmp["partial_pearson_r"].values)
    ax.axvline(0, linestyle="--", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels([x.replace("ABETA_ROI_", "") for x in ptmp["roi"]], fontsize=8)
    ax.set_xlabel("Partial Pearson r")
    ax.set_title("Partial correlation controlled for age/sex/education/current ADAS/delta_time")
    fig.tight_layout()
    fig.savefig(os.path.join(args.output_dir, "fig02_partial_corr_bar.png"), dpi=220)
    plt.close(fig)

    # Composite scatter.
    composite = "ABETA_ROI_amyloid_cortical_composite__mean" if "ABETA_ROI_amyloid_cortical_composite__mean" in abeta_cols else abeta_cols[0]
    plot_df = sub[[composite, CSF_ABETA_COL]].dropna()
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.scatter(plot_df[composite], plot_df[CSF_ABETA_COL], alpha=0.65)
    if len(plot_df) >= 3:
        z = np.polyfit(plot_df[composite], plot_df[CSF_ABETA_COL], deg=1)
        xs = np.linspace(plot_df[composite].min(), plot_df[composite].max(), 100)
        ax.plot(xs, z[0] * xs + z[1], linewidth=2)
    ax.set_xlabel(composite)
    ax.set_ylabel("CSF_ABETA42")
    ax.set_title("Aβ PET composite vs CSF_ABETA42")
    fig.tight_layout()
    fig.savefig(os.path.join(args.output_dir, "fig03_composite_vs_csf_scatter.png"), dpi=220)
    plt.close(fig)

    # PCA variance.
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.bar(pca_var["PC"], pca_var["explained_variance_ratio"])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Explained variance ratio")
    ax.set_title("Aβ PET ROI PCA explained variance")
    for i, v in enumerate(pca_var["explained_variance_ratio"]):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(args.output_dir, "fig04_pca_variance.png"), dpi=220)
    plt.close(fig)

    # PC1 scatter.
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.scatter(pc1, pca_sub[CSF_ABETA_COL].values, alpha=0.65)
    if len(pc1) >= 3:
        z = np.polyfit(pc1, pca_sub[CSF_ABETA_COL].values, deg=1)
        xs = np.linspace(np.min(pc1), np.max(pc1), 100)
        ax.plot(xs, z[0] * xs + z[1], linewidth=2)
    ax.set_xlabel("Aβ PET ROI PC1")
    ax.set_ylabel("CSF_ABETA42")
    ax.set_title(f"Aβ PET PC1 vs CSF_ABETA42 (r={pc1_r:.3f}, p={pc1_p:.3g})")
    fig.tight_layout()
    fig.savefig(os.path.join(args.output_dir, "fig05_pc1_vs_csf_scatter.png"), dpi=220)
    plt.close(fig)

    # Heatmap.
    heat_cols = [CSF_ABETA_COL] + abeta_cols
    heat = to_numeric_frame(sub, heat_cols).corr()
    fig, ax = plt.subplots(figsize=(9.5, 8))
    im = ax.imshow(heat.values, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(np.arange(len(heat_cols)))
    ax.set_yticks(np.arange(len(heat_cols)))
    labels = [x.replace("ABETA_ROI_", "").replace("__mean", "") for x in heat_cols]
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    for i in range(len(heat_cols)):
        for j in range(len(heat_cols)):
            ax.text(j, i, f"{heat.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Correlation heatmap: CSF_ABETA42 and Aβ PET ROI")
    fig.tight_layout()
    fig.savefig(os.path.join(args.output_dir, "fig06_heatmap_csf_abeta_roi.png"), dpi=220)
    plt.close(fig)

    summary = {
        "n_rows_usable": int(len(sub)),
        "n_patients_usable": int(sub["patient_id"].nunique()),
        "abeta_roi_cols": abeta_cols,
        "covariates_for_partial_corr": covariates,
        "pca_pc1_explained_variance": float(pca.explained_variance_ratio_[0]) if n_comp > 0 else np.nan,
        "pc1_vs_csf_pearson_r": pc1_r,
        "pc1_vs_csf_pearson_p": pc1_p,
        "interpretation_hint": "High ROI-ROI correlations or PC1 variance indicate internal Aβ PET ROI collapse; high |ROI-vs-CSF| or |PC1-vs-CSF| indicates CSF overlap."
    }
    save_json(summary, os.path.join(args.output_dir, "analysis1_summary.json"))
    print("[Done] Analysis 1 outputs:", args.output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analysis 1: redundancy between Aβ PET ROI and CSF_ABETA42")
    parser.add_argument("--data_path", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output_dir", type=str, default=r"F:\ADNI\PredictionAD\ADNI-MultiPredict\utils\analyze_abeta\abeta_analy_result")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
