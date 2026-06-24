#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generate manuscript-ready figures for HARC_ADAS v9.3.

This fixed version is compatible with the current HARC_ADAS result tables:
- HARC_ADAS_A2_v9_3_main_3seed_mean_sd.csv
  columns: Metric, Mean, SD, Mean ± SD
- HARC_ADAS_A2_v9_3_horizon_3seed.csv
  columns: Train Seed, Horizon, N, Backbone MAE, A2 MAE, ...
- HARC_ADAS_A2_v9_3_trajectory_3seed.csv
  columns: Endpoint Backbone MAE, Endpoint A2 MAE, Slope Backbone MAE, Slope A2 MAE, ...
- HARC_ADAS_subgroup_modality_contribution_table.csv
  columns: Group, CSF_Abs_Correction, Image_Abs_Correction, ...
- HARC_ADAS_horizon_modality_contribution_table.csv
  columns: Group, Mean_Abs_Correction, CSF_Abs_Correction, Image_Abs_Correction, ...
- HARC_ADAS_safety_interpretation_table.csv
  columns: Model_ID, Model, MAE_12m, Helpful_Rate, Harmful_Rate, Mean_Abs_Correction, ...

Outputs:
- Figure1 framework source files: Mermaid + Graphviz DOT
- Figure2 main performance bar plot
- Figure3 horizon-wise performance line plot
- Figure4A subgroup modality contribution
- Figure4B safety behavior
- Figure4B helpful/harmful correction rate
- Figure4C horizon correction magnitude
- Data CSV files used to draw each figure

No custom colors/styles are specified; edit aesthetics later for journal formatting if needed.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, List, Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


HORIZON_ORDER = ["12m", "24m", "36m", "48m", ">54m"]
HORIZON_MAP = {
    "~12m": "12m", "12m": "12m", "12": "12m",
    "~24m": "24m", "24m": "24m", "24": "24m",
    "~36m": "36m", "36m": "36m", "36": "36m",
    "~48m": "48m", "48m": "48m", "48": "48m",
    ">54m": ">54m", ">54": ">54m", "gt54m": ">54m", "gt54": ">54m",
}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_current_figure(path: Path, dpi: int = 600) -> None:
    ensure_dir(path.parent)
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()


def find_file(root: Path, explicit: Optional[str], candidates: List[str]) -> Optional[Path]:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
        return None
    for name in candidates:
        matches = sorted(root.rglob(name), key=lambda x: (len(str(x)), str(x)))
        if matches:
            return matches[0]
    return None


def read_csv(path: Path, label: str) -> pd.DataFrame:
    if path is None or not path.exists():
        raise FileNotFoundError(f"Missing required {label} CSV: {path}")
    return pd.read_csv(path)


def norm_horizon(x: object) -> str:
    s = str(x).strip()
    return HORIZON_MAP.get(s, s)


def first_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def get_metric_from_long_table(df: pd.DataFrame, metric_name: str) -> Tuple[float, float]:
    """Read mean/sd from long-format table with columns Metric, Mean, SD."""
    if not {"Metric", "Mean", "SD"}.issubset(df.columns):
        raise ValueError("main_mean_sd_csv should contain Metric, Mean, SD columns.")
    hit = df[df["Metric"].astype(str).str.strip().str.lower() == metric_name.lower()]
    if hit.empty:
        raise ValueError(f"Metric not found in main mean±sd table: {metric_name}")
    return float(hit.iloc[0]["Mean"]), float(hit.iloc[0]["SD"])


def aggregate_horizon_3seed(df: pd.DataFrame) -> pd.DataFrame:
    required = ["Horizon", "N", "Backbone MAE", "A2 MAE", "ΔMAE"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"horizon_3seed_csv missing columns: {missing}")
    out = df.copy()
    out["Horizon_clean"] = out["Horizon"].apply(norm_horizon)
    out = out[out["Horizon_clean"].isin(HORIZON_ORDER)].copy()
    if out.empty:
        raise ValueError("No recognized horizon rows found after normalization.")

    agg = out.groupby("Horizon_clean", sort=False).agg(
        N=("N", "first"),
        Backbone_MAE_mean=("Backbone MAE", "mean"),
        Backbone_MAE_sd=("Backbone MAE", "std"),
        HARC_ADAS_MAE_mean=("A2 MAE", "mean"),
        HARC_ADAS_MAE_sd=("A2 MAE", "std"),
        Delta_MAE_mean=("ΔMAE", "mean"),
        Delta_MAE_sd=("ΔMAE", "std"),
    ).reset_index().rename(columns={"Horizon_clean": "Horizon"})
    agg["order"] = agg["Horizon"].map({h: i for i, h in enumerate(HORIZON_ORDER)})
    agg = agg.sort_values("order").drop(columns=["order"])
    return agg


def aggregate_trajectory_3seed(df: pd.DataFrame) -> pd.DataFrame:
    required = ["Endpoint N Anchors", "Endpoint Backbone MAE", "Endpoint A2 MAE", "Endpoint ΔMAE",
                "Slope N Anchors", "Slope Backbone MAE", "Slope A2 MAE", "Slope ΔMAE"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"trajectory_3seed_csv missing columns: {missing}")

    rows = []
    rows.append({
        "Metric": "Endpoint MAE",
        "N": int(df["Endpoint N Anchors"].iloc[0]),
        "Backbone_MAE_mean": df["Endpoint Backbone MAE"].mean(),
        "Backbone_MAE_sd": df["Endpoint Backbone MAE"].std(),
        "HARC_ADAS_MAE_mean": df["Endpoint A2 MAE"].mean(),
        "HARC_ADAS_MAE_sd": df["Endpoint A2 MAE"].std(),
        "Delta_MAE_mean": df["Endpoint ΔMAE"].mean(),
        "Delta_MAE_sd": df["Endpoint ΔMAE"].std(),
    })
    rows.append({
        "Metric": "Slope MAE",
        "N": int(df["Slope N Anchors"].iloc[0]),
        "Backbone_MAE_mean": df["Slope Backbone MAE"].mean(),
        "Backbone_MAE_sd": df["Slope Backbone MAE"].std(),
        "HARC_ADAS_MAE_mean": df["Slope A2 MAE"].mean(),
        "HARC_ADAS_MAE_sd": df["Slope A2 MAE"].std(),
        "Delta_MAE_mean": df["Slope ΔMAE"].mean(),
        "Delta_MAE_sd": df["Slope ΔMAE"].std(),
    })
    return pd.DataFrame(rows)


def build_figure2_data(main_df: pd.DataFrame, horizon_agg: pd.DataFrame, traj_agg: pd.DataFrame) -> pd.DataFrame:
    backbone_overall_mean, backbone_overall_sd = get_metric_from_long_table(main_df, "Backbone MAE")
    harc_overall_mean, harc_overall_sd = get_metric_from_long_table(main_df, "A2 MAE")
    delta_overall_mean, delta_overall_sd = get_metric_from_long_table(main_df, "ΔMAE")

    row54 = horizon_agg[horizon_agg["Horizon"] == ">54m"]
    if row54.empty:
        raise ValueError("Cannot find >54m row in aggregated horizon table.")
    row54 = row54.iloc[0]

    endpoint = traj_agg[traj_agg["Metric"] == "Endpoint MAE"].iloc[0]
    slope = traj_agg[traj_agg["Metric"] == "Slope MAE"].iloc[0]

    rows = [
        {
            "Metric": "Overall MAE",
            "Backbone_mean": backbone_overall_mean,
            "Backbone_sd": backbone_overall_sd,
            "HARC_ADAS_mean": harc_overall_mean,
            "HARC_ADAS_sd": harc_overall_sd,
            "Delta_mean": delta_overall_mean,
            "Delta_sd": delta_overall_sd,
        },
        {
            "Metric": ">54m MAE",
            "Backbone_mean": row54["Backbone_MAE_mean"],
            "Backbone_sd": row54["Backbone_MAE_sd"],
            "HARC_ADAS_mean": row54["HARC_ADAS_MAE_mean"],
            "HARC_ADAS_sd": row54["HARC_ADAS_MAE_sd"],
            "Delta_mean": row54["Delta_MAE_mean"],
            "Delta_sd": row54["Delta_MAE_sd"],
        },
        {
            "Metric": "Endpoint MAE",
            "Backbone_mean": endpoint["Backbone_MAE_mean"],
            "Backbone_sd": endpoint["Backbone_MAE_sd"],
            "HARC_ADAS_mean": endpoint["HARC_ADAS_MAE_mean"],
            "HARC_ADAS_sd": endpoint["HARC_ADAS_MAE_sd"],
            "Delta_mean": endpoint["Delta_MAE_mean"],
            "Delta_sd": endpoint["Delta_MAE_sd"],
        },
        {
            "Metric": "Slope MAE",
            "Backbone_mean": slope["Backbone_MAE_mean"],
            "Backbone_sd": slope["Backbone_MAE_sd"],
            "HARC_ADAS_mean": slope["HARC_ADAS_MAE_mean"],
            "HARC_ADAS_sd": slope["HARC_ADAS_MAE_sd"],
            "Delta_mean": slope["Delta_MAE_mean"],
            "Delta_sd": slope["Delta_MAE_sd"],
        },
    ]
    return pd.DataFrame(rows)


def plot_figure2(df: pd.DataFrame, out_path: Path, dpi: int) -> None:
    if df.empty:
        raise ValueError("Figure2 data is empty.")
    x = np.arange(len(df))
    width = 0.36
    plt.figure(figsize=(8.2, 5.2))
    plt.bar(x - width / 2, df["Backbone_mean"], width, yerr=df["Backbone_sd"], capsize=4, label="ADAS-only backbone")
    plt.bar(x + width / 2, df["HARC_ADAS_mean"], width, yerr=df["HARC_ADAS_sd"], capsize=4, label="HARC_ADAS")
    plt.xticks(x, df["Metric"], rotation=25, ha="right")
    plt.ylabel("MAE")
    plt.title("Main predictive performance")
    plt.legend(frameon=False)
    save_current_figure(out_path, dpi)


def plot_figure3(horizon_agg: pd.DataFrame, out_path: Path, dpi: int) -> None:
    if horizon_agg.empty:
        raise ValueError("Horizon data is empty.")
    x = np.arange(len(horizon_agg))
    plt.figure(figsize=(8.2, 5.2))
    plt.errorbar(x, horizon_agg["Backbone_MAE_mean"], yerr=horizon_agg["Backbone_MAE_sd"], marker="o", capsize=4, label="ADAS-only backbone")
    plt.errorbar(x, horizon_agg["HARC_ADAS_MAE_mean"], yerr=horizon_agg["HARC_ADAS_MAE_sd"], marker="o", capsize=4, label="HARC_ADAS")
    plt.xticks(x, horizon_agg["Horizon"])
    plt.xlabel("Prediction horizon")
    plt.ylabel("MAE")
    plt.title("Horizon-wise ADAS prediction performance")
    plt.legend(frameon=False)
    save_current_figure(out_path, dpi)


def plot_figure4a(subgroup_df: pd.DataFrame, out_path: Path, dpi: int) -> pd.DataFrame:
    required = ["Group", "CSF_Abs_Correction", "Image_Abs_Correction"]
    missing = [c for c in required if c not in subgroup_df.columns]
    if missing:
        raise ValueError(f"subgroup_contribution_csv missing columns: {missing}")
    df = subgroup_df[required + [c for c in ["Image_Relative_Contribution"] if c in subgroup_df.columns]].copy()
    x = np.arange(len(df))
    width = 0.36
    plt.figure(figsize=(7.4, 5.0))
    plt.bar(x - width / 2, df["CSF_Abs_Correction"], width, label="CSF")
    plt.bar(x + width / 2, df["Image_Abs_Correction"], width, label="Image")
    plt.xticks(x, df["Group"], rotation=20, ha="right")
    plt.ylabel("Mean absolute modality correction")
    plt.title("Modality contribution by subgroup")
    plt.legend(frameon=False)
    save_current_figure(out_path, dpi)
    return df


def plot_figure4b(safety_df: pd.DataFrame, out_dir: Path, dpi: int) -> pd.DataFrame:
    required = ["Model_ID", "Model", "MAE_12m", "Mean_Abs_Correction", "Helpful_Rate", "Harmful_Rate"]
    missing = [c for c in required if c not in safety_df.columns]
    if missing:
        raise ValueError(f"safety_interpretation_csv missing columns: {missing}")
    df = safety_df.copy()
    labels = df["Model_ID"] + "\n" + df["Model"].astype(str)
    x = np.arange(len(df))
    width = 0.36

    plt.figure(figsize=(8.2, 5.0))
    plt.bar(x - width / 2, df["Mean_Abs_Correction"], width, label="Mean abs correction")
    plt.bar(x + width / 2, df["MAE_12m"], width, label="12m MAE")
    plt.xticks(x, labels, rotation=15, ha="right")
    plt.ylabel("Value")
    plt.title("Short-horizon safety behavior")
    plt.legend(frameon=False)
    save_current_figure(out_dir / "Figure4B_safety_behavior.png", dpi)

    plt.figure(figsize=(7.4, 5.0))
    plt.bar(x, df["Helpful_Rate"], label="Helpful correction")
    plt.bar(x, df["Harmful_Rate"], bottom=df["Helpful_Rate"], label="Harmful correction")
    plt.xticks(x, labels, rotation=15, ha="right")
    plt.ylabel("Rate")
    plt.ylim(0, 1.0)
    plt.title("Helpful and harmful correction rates")
    plt.legend(frameon=False)
    save_current_figure(out_dir / "Figure4B_helpful_harmful_rate.png", dpi)
    return df


def plot_figure4c(horizon_contrib_df: pd.DataFrame, out_path: Path, dpi: int) -> pd.DataFrame:
    required = ["Group", "Mean_Abs_Correction", "CSF_Abs_Correction", "Image_Abs_Correction"]
    missing = [c for c in required if c not in horizon_contrib_df.columns]
    if missing:
        raise ValueError(f"horizon_contribution_csv missing columns: {missing}")
    df = horizon_contrib_df.copy()
    df["Horizon"] = df["Group"].apply(norm_horizon)
    df = df[df["Horizon"].isin(HORIZON_ORDER)].copy()
    df["order"] = df["Horizon"].map({h: i for i, h in enumerate(HORIZON_ORDER)})
    df = df.sort_values("order")
    x = np.arange(len(df))

    plt.figure(figsize=(8.2, 5.2))
    plt.plot(x, df["Mean_Abs_Correction"], marker="o", label="Total correction")
    plt.plot(x, df["CSF_Abs_Correction"], marker="o", label="CSF correction")
    plt.plot(x, df["Image_Abs_Correction"], marker="o", label="Image correction")
    plt.xticks(x, df["Horizon"])
    plt.xlabel("Prediction horizon")
    plt.ylabel("Mean absolute correction")
    plt.title("Correction magnitude by prediction horizon")
    plt.legend(frameon=False)
    save_current_figure(out_path, dpi)
    return df[["Horizon", "N", "Mean_Abs_Correction", "CSF_Abs_Correction", "Image_Abs_Correction"]]


def create_framework_sources(out_dir: Path) -> None:
    ensure_dir(out_dir)
    mermaid = r"""
flowchart LR
    A[Longitudinal ADAS history] --> B[ADAS-only GRU-D backbone]
    B --> C[Backbone prediction]

    D[CSF biomarkers] --> E[Missingness-aware CSF gate]
    F[MRI ROI-derived features] --> G[Historical image memory]
    H[FDG-PET ROI-derived features] --> G
    I[Aβ-PET ROI-derived features] --> G

    G --> J[Image quality / availability weights]
    J --> K[Missingness-aware image gates]
    E --> L[Modality-specific residual correction]
    K --> L

    L --> M[Modality shortcut adapter]
    M --> N[Raw residual correction]

    O[Prediction horizon] --> P[Horizon-aware correction scaling]
    O --> Q[Short-horizon protection]
    N --> P
    P --> Q
    C --> R[Corrected ADAS prediction]
    Q --> R
""".strip()

    dot = r"""
digraph HARC_ADAS {
    rankdir=LR;
    node [shape=box, fontname="Arial"];

    ADAS [label="Longitudinal ADAS history"];
    Backbone [label="ADAS-only GRU-D backbone"];
    BasePred [label="Backbone prediction"];

    CSF [label="CSF biomarkers"];
    MRI [label="MRI ROI-derived features"];
    FDG [label="FDG-PET ROI-derived features"];
    ABETA [label="Aβ-PET ROI-derived features"];

    CSFGate [label="Missingness-aware CSF gate"];
    Memory [label="Historical image memory"];
    Quality [label="Image quality / availability weights"];
    ImgGate [label="Missingness-aware image gates"];
    Residual [label="Modality-specific residual correction"];
    Shortcut [label="Modality shortcut adapter"];
    RawCorr [label="Raw residual correction"];
    Horizon [label="Prediction horizon"];
    HorizonScale [label="Horizon-aware correction scaling"];
    ShortProtect [label="Short-horizon protection"];
    FinalPred [label="Corrected ADAS prediction"];

    ADAS -> Backbone -> BasePred;
    CSF -> CSFGate -> Residual;
    MRI -> Memory;
    FDG -> Memory;
    ABETA -> Memory;
    Memory -> Quality -> ImgGate -> Residual;
    Residual -> Shortcut -> RawCorr;
    Horizon -> HorizonScale;
    Horizon -> ShortProtect;
    RawCorr -> HorizonScale -> ShortProtect;
    BasePred -> FinalPred;
    ShortProtect -> FinalPred;
}
""".strip()

    (out_dir / "HARC_ADAS_framework_mermaid.txt").write_text(mermaid, encoding="utf-8")
    (out_dir / "HARC_ADAS_framework.dot").write_text(dot, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate final manuscript figures for HARC_ADAS v9.3.")
    parser.add_argument("--project_root", default=r"F:\ADNI\PredictionAD\ADNI-MultiPredict\models\final_A2_HARC_ADAS")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--main_mean_sd_csv", default=None)
    parser.add_argument("--horizon_3seed_csv", default=None)
    parser.add_argument("--trajectory_3seed_csv", default=None)
    parser.add_argument("--subgroup_contribution_csv", default=None)
    parser.add_argument("--safety_interpretation_csv", default=None)
    parser.add_argument("--horizon_contribution_csv", default=None)
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()

    root = Path(args.project_root)
    out_dir = Path(args.output_dir) if args.output_dir else root / "05_tables_and_figures" / "final_manuscript_figures"
    ensure_dir(out_dir)

    create_framework_sources(out_dir / "Figure1_framework")

    main_path = find_file(root, args.main_mean_sd_csv, ["HARC_ADAS_A2_v9_3_main_3seed_mean_sd.csv"])
    horizon_path = find_file(root, args.horizon_3seed_csv, ["HARC_ADAS_A2_v9_3_horizon_3seed.csv"])
    traj_path = find_file(root, args.trajectory_3seed_csv, ["HARC_ADAS_A2_v9_3_trajectory_3seed.csv"])
    subgroup_path = find_file(root, args.subgroup_contribution_csv, ["HARC_ADAS_subgroup_modality_contribution_table.csv"])
    safety_path = find_file(root, args.safety_interpretation_csv, ["HARC_ADAS_safety_interpretation_table.csv"])
    horizon_contrib_path = find_file(root, args.horizon_contribution_csv, ["HARC_ADAS_horizon_modality_contribution_table.csv"])

    print("[Input] main_mean_sd_csv:", main_path)
    print("[Input] horizon_3seed_csv:", horizon_path)
    print("[Input] trajectory_3seed_csv:", traj_path)
    print("[Input] subgroup_contribution_csv:", subgroup_path)
    print("[Input] safety_interpretation_csv:", safety_path)
    print("[Input] horizon_contribution_csv:", horizon_contrib_path)

    main_df = read_csv(main_path, "main mean±sd")
    horizon_df = read_csv(horizon_path, "horizon 3seed")
    traj_df = read_csv(traj_path, "trajectory 3seed")

    horizon_agg = aggregate_horizon_3seed(horizon_df)
    traj_agg = aggregate_trajectory_3seed(traj_df)
    fig2_df = build_figure2_data(main_df, horizon_agg, traj_agg)

    horizon_agg.to_csv(out_dir / "Figure3_horizon_performance_data.csv", index=False, encoding="utf-8-sig")
    traj_agg.to_csv(out_dir / "Trajectory_performance_aggregated_data.csv", index=False, encoding="utf-8-sig")
    fig2_df.to_csv(out_dir / "Figure2_main_performance_data.csv", index=False, encoding="utf-8-sig")

    plot_figure2(fig2_df, out_dir / "Figure2_main_performance.png", args.dpi)
    plot_figure3(horizon_agg, out_dir / "Figure3_horizon_performance.png", args.dpi)

    fig4_dir = out_dir / "Figure4_interpretability_panels"
    ensure_dir(fig4_dir)

    subgroup_df = read_csv(subgroup_path, "subgroup contribution")
    fig4a_data = plot_figure4a(subgroup_df, fig4_dir / "Figure4A_subgroup_modality_contribution.png", args.dpi)
    fig4a_data.to_csv(fig4_dir / "Figure4A_subgroup_modality_contribution_data.csv", index=False, encoding="utf-8-sig")

    safety_df = read_csv(safety_path, "safety interpretation")
    fig4b_data = plot_figure4b(safety_df, fig4_dir, args.dpi)
    fig4b_data.to_csv(fig4_dir / "Figure4B_safety_behavior_data.csv", index=False, encoding="utf-8-sig")

    horizon_contrib_df = read_csv(horizon_contrib_path, "horizon contribution")
    fig4c_data = plot_figure4c(horizon_contrib_df, fig4_dir / "Figure4C_horizon_correction_magnitude.png", args.dpi)
    fig4c_data.to_csv(fig4_dir / "Figure4C_horizon_correction_magnitude_data.csv", index=False, encoding="utf-8-sig")

    print("[Done] Figures saved to:", out_dir)


if __name__ == "__main__":
    main()
