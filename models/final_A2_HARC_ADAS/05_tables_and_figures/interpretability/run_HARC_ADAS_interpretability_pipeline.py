#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
HARC_ADAS v9.3 interpretability analysis pipeline.

This script consumes the sample-level interpretability CSV exported by
train_HARC_ADAS_A2_v9_3_interpretability.py and optionally consumes the ROI
zero-perturbation table and B0-B4 ablation summary. It writes module-specific
CSV tables and publication-oriented figures under the user-provided output root.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


HORIZON_ORDER = ["12m", "24m", "36m", "48m", ">54m"]
MODALITIES = ["CSF", "MRI", "FDG", "ABETA"]
MODALITY_PRETTY = {"CSF": "CSF", "MRI": "MRI", "FDG": "FDG-PET", "ABETA": "Aβ-PET"}


# -----------------------------
# General utilities
# -----------------------------

def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def to_num(s, default=np.nan):
    return pd.to_numeric(s, errors="coerce").fillna(default)


def mean_or_nan(x) -> float:
    arr = pd.to_numeric(pd.Series(x), errors="coerce").values.astype(float)
    ok = np.isfinite(arr)
    return float(np.mean(arr[ok])) if ok.sum() else np.nan


def safe_div(numer, denom):
    if not np.isfinite(numer) or not np.isfinite(denom) or abs(denom) < 1e-12:
        return np.nan
    return float(numer) / float(denom)


def horizon_bin_from_months(m: float) -> str:
    try:
        m = float(m)
    except Exception:
        return "unknown"
    if not np.isfinite(m):
        return "unknown"
    if m <= 18:
        return "12m"
    if m <= 30:
        return "24m"
    if m <= 42:
        return "36m"
    if m <= 54:
        return "48m"
    return ">54m"


def prepare_sample_df(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "y_backbone" not in df.columns and "y_base" in df.columns:
        df["y_backbone"] = df["y_base"]
    for col in ["y_true", "y_backbone", "y_corrected"]:
        if col not in df.columns:
            raise KeyError(f"Required column `{col}` was not found in {path}")
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["error_backbone"] = df["y_backbone"] - df["y_true"]
    df["error_corrected"] = df["y_corrected"] - df["y_true"]
    df["abs_error_backbone"] = np.abs(df["error_backbone"])
    df["abs_error_corrected"] = np.abs(df["error_corrected"])
    df["delta_abs_error_corrected_minus_backbone"] = df["abs_error_corrected"] - df["abs_error_backbone"]
    df["helpful_flag"] = (df["delta_abs_error_corrected_minus_backbone"] < 0).astype(int)
    df["harmful_flag"] = (df["delta_abs_error_corrected_minus_backbone"] > 0).astype(int)

    if "horizon_bin_interpretability" in df.columns:
        df["horizon_bin_use"] = df["horizon_bin_interpretability"].astype(str)
    elif "horizon_bin" in df.columns:
        df["horizon_bin_use"] = df["horizon_bin"].astype(str)
    elif "horizon_months" in df.columns:
        df["horizon_bin_use"] = pd.to_numeric(df["horizon_months"], errors="coerce").apply(horizon_bin_from_months)
    else:
        df["horizon_bin_use"] = "unknown"

    for c in ["has_csf", "has_mri", "has_fdg", "has_abeta", "has_any_image", "has_any_effective_image"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(float)
    if "has_any_effective_image" not in df.columns:
        if "has_any_image" in df.columns:
            df["has_any_effective_image"] = df["has_any_image"]
        else:
            cols = [c for c in ["has_mri", "has_fdg", "has_abeta"] if c in df.columns]
            df["has_any_effective_image"] = (df[cols].sum(axis=1) > 0).astype(float) if cols else 0.0
    if "has_csf" not in df.columns:
        df["has_csf"] = 0.0
    df["subgroup_use"] = np.where(
        (df["has_csf"] >= 0.5) & (df["has_any_effective_image"] >= 0.5),
        "CSF+image",
        np.where(df["has_csf"] >= 0.5, "CSF-only", "other"),
    )

    # Harmonize correction columns.
    for raw, abs_col in [
        ("corr_csf", "abs_corr_csf"),
        ("corr_mri", "abs_corr_mri"),
        ("corr_fdg", "abs_corr_fdg"),
        ("corr_abeta", "abs_corr_abeta"),
        ("corr_img", "abs_corr_img"),
        ("correction", "abs_corr_total"),
    ]:
        if raw in df.columns:
            df[raw] = pd.to_numeric(df[raw], errors="coerce")
            df[abs_col] = np.abs(df[raw])
    if "correction" not in df.columns:
        df["correction"] = df["y_corrected"] - df["y_backbone"]
        df["abs_corr_total"] = np.abs(df["correction"])
    component_cols = [c for c in ["abs_corr_csf", "abs_corr_mri", "abs_corr_fdg", "abs_corr_abeta"] if c in df.columns]
    if component_cols:
        denom = df[component_cols].sum(axis=1).replace(0, np.nan)
        for c in component_cols:
            df[c.replace("abs_corr_", "relative_contribution_")] = df[c] / denom
        img_cols = [c for c in ["abs_corr_mri", "abs_corr_fdg", "abs_corr_abeta"] if c in df.columns]
        df["relative_contribution_image"] = df[img_cols].sum(axis=1) / denom if img_cols else np.nan
    return df


def mae(y_true, y_pred) -> float:
    y_true = pd.to_numeric(pd.Series(y_true), errors="coerce").values.astype(float)
    y_pred = pd.to_numeric(pd.Series(y_pred), errors="coerce").values.astype(float)
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    return float(np.mean(np.abs(y_pred[ok] - y_true[ok]))) if ok.sum() else np.nan


def rmse(y_true, y_pred) -> float:
    y_true = pd.to_numeric(pd.Series(y_true), errors="coerce").values.astype(float)
    y_pred = pd.to_numeric(pd.Series(y_pred), errors="coerce").values.astype(float)
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    return float(np.sqrt(np.mean((y_pred[ok] - y_true[ok]) ** 2))) if ok.sum() else np.nan


def metric_row(df: pd.DataFrame, name: str) -> Dict:
    return {
        "Group": name,
        "N": len(df),
        "Backbone_MAE": mae(df["y_true"], df["y_backbone"]),
        "Corrected_MAE": mae(df["y_true"], df["y_corrected"]),
        "Delta_MAE": mae(df["y_true"], df["y_corrected"]) - mae(df["y_true"], df["y_backbone"]),
        "Backbone_RMSE": rmse(df["y_true"], df["y_backbone"]),
        "Corrected_RMSE": rmse(df["y_true"], df["y_corrected"]),
        "Delta_RMSE": rmse(df["y_true"], df["y_corrected"]) - rmse(df["y_true"], df["y_backbone"]),
        "Helpful_Rate": mean_or_nan(df["helpful_flag"]),
        "Harmful_Rate": mean_or_nan(df["harmful_flag"]),
        "Mean_Abs_Correction": mean_or_nan(df["abs_corr_total"]),
    }


# -----------------------------
# Module 1: modality contribution
# -----------------------------

def compute_modality_contribution(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    specs = [
        ("CSF", "has_csf", "gate_csf", "corr_csf", "abs_corr_csf", "relative_contribution_csf"),
        ("MRI", "has_mri", "gate_mri", "corr_mri", "abs_corr_mri", "relative_contribution_mri"),
        ("FDG", "has_fdg", "gate_fdg", "corr_fdg", "abs_corr_fdg", "relative_contribution_fdg"),
        ("ABETA", "has_abeta", "gate_abeta", "corr_abeta", "abs_corr_abeta", "relative_contribution_abeta"),
    ]
    for mod, has_col, gate_col, corr_col, abs_col, rel_col in specs:
        has = df[has_col] if has_col in df.columns else pd.Series(np.nan, index=df.index)
        rows.append({
            "Modality": MODALITY_PRETTY.get(mod, mod),
            "Availability_Rate": mean_or_nan(has),
            "N_Available": int((pd.to_numeric(has, errors="coerce").fillna(0) >= 0.5).sum()) if has_col in df.columns else np.nan,
            "Mean_Gate_All": mean_or_nan(df[gate_col]) if gate_col in df.columns else np.nan,
            "Mean_Gate_Available": mean_or_nan(df.loc[pd.to_numeric(has, errors="coerce").fillna(0) >= 0.5, gate_col]) if gate_col in df.columns and has_col in df.columns else np.nan,
            "Mean_Abs_Correction_All": mean_or_nan(df[abs_col]) if abs_col in df.columns else np.nan,
            "Mean_Abs_Correction_Available": mean_or_nan(df.loc[pd.to_numeric(has, errors="coerce").fillna(0) >= 0.5, abs_col]) if abs_col in df.columns and has_col in df.columns else np.nan,
            "Relative_Contribution_All": mean_or_nan(df[rel_col]) if rel_col in df.columns else np.nan,
            "Relative_Contribution_Available": mean_or_nan(df.loc[pd.to_numeric(has, errors="coerce").fillna(0) >= 0.5, rel_col]) if rel_col in df.columns and has_col in df.columns else np.nan,
        })
    return pd.DataFrame(rows)


def plot_modality_gate_distribution(df: pd.DataFrame, out_path: Path) -> None:
    cols = [("CSF", "gate_csf"), ("MRI", "gate_mri"), ("FDG", "gate_fdg"), ("Aβ", "gate_abeta"), ("Image", "gate_img")]
    data, labels = [], []
    for label, col in cols:
        if col in df.columns:
            arr = pd.to_numeric(df[col], errors="coerce").dropna().values
            if len(arr) > 0:
                data.append(arr)
                labels.append(label)
    plt.figure(figsize=(8, 5))
    plt.boxplot(data, labels=labels, showfliers=False)
    plt.ylabel("Gate value")
    plt.title("HARC_ADAS modality gate distribution")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_modality_correction(mod_table: pd.DataFrame, out_path: Path) -> None:
    plt.figure(figsize=(8, 5))
    plt.bar(mod_table["Modality"], mod_table["Mean_Abs_Correction_All"])
    plt.ylabel("Mean absolute correction")
    plt.title("HARC_ADAS modality correction magnitude")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_modality_relative_contribution(mod_table: pd.DataFrame, out_path: Path) -> None:
    plt.figure(figsize=(8, 5))
    plt.bar(mod_table["Modality"], mod_table["Relative_Contribution_All"])
    plt.ylabel("Relative contribution ratio")
    plt.title("HARC_ADAS relative modality contribution")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


# -----------------------------
# Module 2: horizon contribution
# -----------------------------

def compute_horizon_contribution(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for h in HORIZON_ORDER:
        sub = df[df["horizon_bin_use"] == h]
        if len(sub) == 0:
            continue
        row = metric_row(sub, h)
        for mod, gate_col, abs_col, rel_col in [
            ("CSF", "gate_csf", "abs_corr_csf", "relative_contribution_csf"),
            ("MRI", "gate_mri", "abs_corr_mri", "relative_contribution_mri"),
            ("FDG", "gate_fdg", "abs_corr_fdg", "relative_contribution_fdg"),
            ("ABETA", "gate_abeta", "abs_corr_abeta", "relative_contribution_abeta"),
        ]:
            row[f"{mod}_Gate"] = mean_or_nan(sub[gate_col]) if gate_col in sub.columns else np.nan
            row[f"{mod}_Abs_Correction"] = mean_or_nan(sub[abs_col]) if abs_col in sub.columns else np.nan
            row[f"{mod}_Relative_Contribution"] = mean_or_nan(sub[rel_col]) if rel_col in sub.columns else np.nan
        row["Image_Abs_Correction"] = mean_or_nan(sub["abs_corr_img"]) if "abs_corr_img" in sub.columns else np.nan
        row["Image_Relative_Contribution"] = mean_or_nan(sub["relative_contribution_image"]) if "relative_contribution_image" in sub.columns else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def plot_horizon_abs_correction(horizon_table: pd.DataFrame, out_path: Path) -> None:
    x = np.arange(len(horizon_table))
    plt.figure(figsize=(9, 5))
    for col, label in [("CSF_Abs_Correction", "CSF"), ("Image_Abs_Correction", "Image"), ("Mean_Abs_Correction", "Total")]:
        if col in horizon_table.columns:
            plt.plot(x, horizon_table[col], marker="o", label=label)
    plt.xticks(x, horizon_table["Group"])
    plt.ylabel("Mean absolute correction")
    plt.xlabel("Prediction horizon")
    plt.title("Correction magnitude by horizon")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_horizon_relative_stack(horizon_table: pd.DataFrame, out_path: Path) -> None:
    x = np.arange(len(horizon_table))
    cols = [("CSF_Relative_Contribution", "CSF"), ("MRI_Relative_Contribution", "MRI"), ("FDG_Relative_Contribution", "FDG"), ("ABETA_Relative_Contribution", "Aβ")]
    bottom = np.zeros(len(horizon_table))
    plt.figure(figsize=(9, 5))
    for col, label in cols:
        vals = pd.to_numeric(horizon_table[col], errors="coerce").fillna(0).values if col in horizon_table.columns else np.zeros(len(horizon_table))
        plt.bar(x, vals, bottom=bottom, label=label)
        bottom += vals
    plt.xticks(x, horizon_table["Group"])
    plt.ylabel("Relative contribution ratio")
    plt.xlabel("Prediction horizon")
    plt.title("Relative modality contribution by horizon")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


# -----------------------------
# Module 3: subgroup contribution
# -----------------------------

def compute_subgroup_contribution(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in ["CSF-only", "CSF+image"]:
        sub = df[df["subgroup_use"] == name]
        if len(sub) == 0:
            continue
        row = metric_row(sub, name)
        for mod, gate_col, abs_col, rel_col in [
            ("CSF", "gate_csf", "abs_corr_csf", "relative_contribution_csf"),
            ("MRI", "gate_mri", "abs_corr_mri", "relative_contribution_mri"),
            ("FDG", "gate_fdg", "abs_corr_fdg", "relative_contribution_fdg"),
            ("ABETA", "gate_abeta", "abs_corr_abeta", "relative_contribution_abeta"),
        ]:
            row[f"{mod}_Gate"] = mean_or_nan(sub[gate_col]) if gate_col in sub.columns else np.nan
            row[f"{mod}_Abs_Correction"] = mean_or_nan(sub[abs_col]) if abs_col in sub.columns else np.nan
            row[f"{mod}_Relative_Contribution"] = mean_or_nan(sub[rel_col]) if rel_col in sub.columns else np.nan
        row["Image_Abs_Correction"] = mean_or_nan(sub["abs_corr_img"]) if "abs_corr_img" in sub.columns else np.nan
        row["Image_Relative_Contribution"] = mean_or_nan(sub["relative_contribution_image"]) if "relative_contribution_image" in sub.columns else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def plot_subgroup_abs_correction(subgroup_table: pd.DataFrame, out_path: Path) -> None:
    x = np.arange(len(subgroup_table))
    width = 0.35
    csf = pd.to_numeric(subgroup_table.get("CSF_Abs_Correction", 0), errors="coerce").fillna(0).values
    img = pd.to_numeric(subgroup_table.get("Image_Abs_Correction", 0), errors="coerce").fillna(0).values
    plt.figure(figsize=(7, 5))
    plt.bar(x - width/2, csf, width, label="CSF")
    plt.bar(x + width/2, img, width, label="Image")
    plt.xticks(x, subgroup_table["Group"])
    plt.ylabel("Mean absolute correction")
    plt.title("Correction magnitude by subgroup")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_csf_image_modality_breakdown(df: pd.DataFrame, out_path: Path) -> None:
    sub = df[df["subgroup_use"] == "CSF+image"]
    vals = []
    labels = []
    for label, col in [("MRI", "abs_corr_mri"), ("FDG", "abs_corr_fdg"), ("Aβ", "abs_corr_abeta")]:
        if col in sub.columns:
            vals.append(mean_or_nan(sub[col]))
            labels.append(label)
    plt.figure(figsize=(7, 5))
    plt.bar(labels, vals)
    plt.ylabel("Mean absolute correction")
    plt.title("Imaging-modality correction in CSF+image samples")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


# -----------------------------
# Module 4: ROI importance
# -----------------------------

def prepare_roi_importance(path: Path) -> pd.DataFrame:
    if path is None or not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if len(df) == 0:
        return df
    # Standardize column names from the training export.
    rename_map = {
        "Delta_MAE_Effective": "Delta_MAE_Effective",
        "Prediction_Sensitivity_Effective": "Correction_Sensitivity_Effective",
        "Prediction_Sensitivity_Long_Effective": "Correction_Sensitivity_Long_Effective",
    }
    df = df.rename(columns=rename_map)
    if "Correction_Sensitivity_Effective" not in df.columns and "Prediction_Sensitivity_Effective" in df.columns:
        df["Correction_Sensitivity_Effective"] = df["Prediction_Sensitivity_Effective"]
    if "Rank_By_Delta_MAE_Effective" not in df.columns and "Delta_MAE_Effective" in df.columns:
        df["Rank_By_Delta_MAE_Effective"] = df["Delta_MAE_Effective"].rank(ascending=False, method="min")
    return df.sort_values(["Rank_By_Delta_MAE_Effective", "Modality", "ROI"], na_position="last")


def plot_roi_top(df: pd.DataFrame, out_path: Path, top_n: int = 20) -> None:
    if df.empty:
        return
    metric = "Delta_MAE_Effective" if "Delta_MAE_Effective" in df.columns else "Correction_Sensitivity_Effective"
    d = df.sort_values(metric, ascending=False).head(top_n).copy()
    d["Label"] = d["Modality"].astype(str) + ": " + d["ROI"].astype(str)
    plt.figure(figsize=(10, max(5, 0.35 * len(d))))
    y = np.arange(len(d))
    plt.barh(y, d[metric].values)
    plt.yticks(y, d["Label"])
    plt.gca().invert_yaxis()
    plt.xlabel(metric)
    plt.title(f"Top {len(d)} ROI zero-perturbation importance")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_roi_by_modality(df: pd.DataFrame, out_dir: Path) -> List[Path]:
    paths = []
    if df.empty:
        return paths
    metric = "Delta_MAE_Effective" if "Delta_MAE_Effective" in df.columns else "Correction_Sensitivity_Effective"
    for mod in sorted(df["Modality"].dropna().unique().tolist()):
        d = df[df["Modality"] == mod].sort_values(metric, ascending=False)
        if len(d) == 0:
            continue
        p = out_dir / f"fig_roi_importance_{str(mod).lower()}.png"
        plt.figure(figsize=(9, max(4, 0.35 * len(d))))
        y = np.arange(len(d))
        plt.barh(y, d[metric].values)
        plt.yticks(y, d["ROI"].astype(str))
        plt.gca().invert_yaxis()
        plt.xlabel(metric)
        plt.title(f"{mod} ROI importance by zero perturbation")
        plt.tight_layout()
        plt.savefig(p, dpi=300)
        plt.close()
        paths.append(p)
    return paths


# -----------------------------
# Module 5: safety interpretation
# -----------------------------

def _read_ablation_summary(path: Optional[Path]) -> pd.DataFrame:
    if path is None or not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _find_col(cols: List[str], candidates: List[str]) -> Optional[str]:
    lower_map = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    for c in cols:
        lc = c.lower()
        if all(part.lower() in lc for part in candidates[0].split("*")):
            return c
    return None


def compute_safety_table(df: pd.DataFrame, ablation_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    # Always include final model from sample-level CSV.
    short = df[df["horizon_bin_use"] == "12m"]
    rows.append({
        "Model_ID": "B1",
        "Model": "Final HARC_ADAS",
        "Overall_MAE": mae(df["y_true"], df["y_corrected"]),
        "MAE_12m": mae(short["y_true"], short["y_corrected"]),
        "Endpoint_MAE": np.nan,
        "Helpful_Rate": mean_or_nan(df["helpful_flag"]),
        "Harmful_Rate": mean_or_nan(df["harmful_flag"]),
        "Mean_Abs_Correction": mean_or_nan(df["abs_corr_total"]),
    })
    if not ablation_summary.empty:
        cols = ablation_summary.columns.tolist()
        id_col = _find_col(cols, ["Ablation_ID", "Model_ID", "ID", "Ablation"])
        # Fall back to row labels in common generated table.
        if id_col is None:
            for c in cols:
                if "id" in c.lower() or "ablation" in c.lower():
                    id_col = c
                    break
        if id_col is not None:
            b4 = ablation_summary[ablation_summary[id_col].astype(str).str.contains("B4", case=False, na=False)]
            if len(b4) > 0:
                r = b4.iloc[0]
                def get(cands):
                    c = _find_col(cols, cands)
                    return r[c] if c is not None and c in r.index else np.nan
                rows.append({
                    "Model_ID": "B4",
                    "Model": "w/o short-horizon protection",
                    "Overall_MAE": get(["Corrected_Test_MAE", "Overall_MAE", "Corrected_MAE"]),
                    "MAE_12m": get(["Corrected_MAE_12m", "MAE_12m", "12m_MAE"]),
                    "Endpoint_MAE": get(["Endpoint_Corrected_MAE", "Endpoint_MAE"]),
                    "Helpful_Rate": get(["Correction_helpful_rate", "Helpful_Rate"]),
                    "Harmful_Rate": get(["Correction_harmful_rate", "Harmful_Rate"]),
                    "Mean_Abs_Correction": get(["Correction_mean_abs_correction", "Mean_Abs_Correction"]),
                })
    return pd.DataFrame(rows)


def plot_safety_table(safety: pd.DataFrame, out_path: Path) -> None:
    if safety.empty:
        return
    x = np.arange(len(safety))
    plt.figure(figsize=(7, 5))
    plt.bar(x, pd.to_numeric(safety["Mean_Abs_Correction"], errors="coerce"))
    plt.xticks(x, safety["Model_ID"] + "\n" + safety["Model"], rotation=0)
    plt.ylabel("Mean absolute correction")
    plt.title("Short-horizon safety interpretation")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


# -----------------------------
# Main pipeline
# -----------------------------

def run_pipeline(args) -> None:
    output_root = ensure_dir(Path(args.output_root))
    d1 = ensure_dir(output_root / "01_modality_contribution")
    d2 = ensure_dir(output_root / "02_horizon_contribution")
    d3 = ensure_dir(output_root / "03_subgroup_contribution")
    d4 = ensure_dir(output_root / "04_roi_importance")
    d5 = ensure_dir(output_root / "05_safety_interpretation")
    d6 = ensure_dir(output_root / "06_manuscript_figures")

    sample_path = Path(args.sample_csv)
    df = prepare_sample_df(sample_path)
    df.to_csv(output_root / "HARC_ADAS_interpretability_sample_level_test_processed.csv", index=False, encoding="utf-8-sig")

    # Module 1
    modality_table = compute_modality_contribution(df)
    modality_table.to_csv(d1 / "HARC_ADAS_modality_contribution_table.csv", index=False, encoding="utf-8-sig")
    fig_gate = d1 / "fig_modality_gate_distribution.png"
    fig_corr = d1 / "fig_modality_correction_magnitude.png"
    fig_rel = d1 / "fig_modality_relative_contribution.png"
    plot_modality_gate_distribution(df, fig_gate)
    plot_modality_correction(modality_table, fig_corr)
    plot_modality_relative_contribution(modality_table, fig_rel)

    # Module 2
    horizon_table = compute_horizon_contribution(df)
    horizon_table.to_csv(d2 / "HARC_ADAS_horizon_modality_contribution_table.csv", index=False, encoding="utf-8-sig")
    fig_h_corr = d2 / "fig_horizon_correction_magnitude.png"
    fig_h_rel = d2 / "fig_horizon_relative_modality_contribution.png"
    plot_horizon_abs_correction(horizon_table, fig_h_corr)
    plot_horizon_relative_stack(horizon_table, fig_h_rel)

    # Module 3
    subgroup_table = compute_subgroup_contribution(df)
    subgroup_table.to_csv(d3 / "HARC_ADAS_subgroup_modality_contribution_table.csv", index=False, encoding="utf-8-sig")
    fig_s_corr = d3 / "fig_subgroup_modality_contribution.png"
    fig_img_break = d3 / "fig_csf_image_imaging_modality_breakdown.png"
    plot_subgroup_abs_correction(subgroup_table, fig_s_corr)
    plot_csf_image_modality_breakdown(df, fig_img_break)

    # Module 4
    roi_table = prepare_roi_importance(Path(args.roi_importance_csv)) if args.roi_importance_csv else pd.DataFrame()
    if not roi_table.empty:
        roi_table.to_csv(d4 / "HARC_ADAS_roi_zero_perturbation_importance_table.csv", index=False, encoding="utf-8-sig")
        fig_roi_top = d4 / "fig_roi_importance_top20.png"
        plot_roi_top(roi_table, fig_roi_top, top_n=args.top_n_roi)
        roi_mod_figs = plot_roi_by_modality(roi_table, d4)
    else:
        fig_roi_top = None
        roi_mod_figs = []
        pd.DataFrame({"note": ["ROI importance CSV was not provided or was empty."]}).to_csv(d4 / "HARC_ADAS_roi_zero_perturbation_importance_table.csv", index=False, encoding="utf-8-sig")

    # Module 5
    ablation_summary = _read_ablation_summary(Path(args.ablation_summary_csv)) if args.ablation_summary_csv else pd.DataFrame()
    safety_table = compute_safety_table(df, ablation_summary)
    safety_table.to_csv(d5 / "HARC_ADAS_safety_interpretation_table.csv", index=False, encoding="utf-8-sig")
    fig_safety = d5 / "fig_safety_correction_behavior.png"
    plot_safety_table(safety_table, fig_safety)

    # Module 6: copy selected figures into manuscript folder.
    manuscript_figs = [fig_gate, fig_corr, fig_h_corr, fig_h_rel, fig_s_corr, fig_img_break, fig_safety]
    if fig_roi_top is not None:
        manuscript_figs.append(fig_roi_top)
    manuscript_figs.extend(roi_mod_figs)
    for p in manuscript_figs:
        if p is not None and Path(p).exists():
            shutil.copy2(p, d6 / Path(p).name)

    # Excel summary
    xlsx_path = output_root / "HARC_ADAS_interpretability_summary.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        modality_table.to_excel(writer, sheet_name="modality", index=False)
        horizon_table.to_excel(writer, sheet_name="horizon", index=False)
        subgroup_table.to_excel(writer, sheet_name="subgroup", index=False)
        safety_table.to_excel(writer, sheet_name="safety", index=False)
        if not roi_table.empty:
            roi_table.to_excel(writer, sheet_name="roi_importance", index=False)

    print(f"[Done] Interpretability outputs saved to: {output_root}")
    print(f"[Done] Excel summary: {xlsx_path}")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run HARC_ADAS v9.3 interpretability modules.")
    p.add_argument("--sample_csv", type=str, required=True, help="Path to HARC_ADAS_interpretability_sample_level_test.csv or corrected_test_predictions.csv.")
    p.add_argument("--roi_importance_csv", type=str, default="", help="Optional path to HARC_ADAS_roi_zero_perturbation_importance_test.csv.")
    p.add_argument("--ablation_summary_csv", type=str, default="", help="Optional B0-B4 ablation summary_by_run CSV for safety interpretation.")
    p.add_argument("--output_root", type=str, required=True, help="Root interpretability output directory.")
    p.add_argument("--top_n_roi", type=int, default=20)
    return p


def main():
    args = build_arg_parser().parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
