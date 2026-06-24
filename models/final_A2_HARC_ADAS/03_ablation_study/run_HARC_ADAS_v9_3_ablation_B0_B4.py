#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Run and summarize B0-B4 ablation experiments for HARC_ADAS v9.3.

Final model definition:
  HARC_ADAS v9.3 = A2 = no ROI-token Transformer.

This wrapper intentionally excludes the ROI-token Transformer add-on variant from
ablation reporting. Every B0-B4 run explicitly passes --no_transformer_adapter.

Ablation design:
  B0  ADAS-only GRU-D backbone
      Residual correction is forced to zero so that y_corrected == y_backbone,
      while preserving the same metrics JSON format as other runs.

  B1  Final HARC_ADAS
      No ROI-token Transformer; shortcut adapter, historical image memory,
      horizon-aware residual scaling and short-horizon protection are retained.

  B2  HARC_ADAS w/o modality shortcut adapter
      Disables shortcut adapter and its shortcut regularization.

  B3  HARC_ADAS w/o historical image memory
      Disables time-decayed historical MRI/FDG/Aβ image carry-forward.

  B4  HARC_ADAS w/o short-horizon protection
      Disables horizon gate, short-horizon safe loss, short-horizon checkpoint
      selection penalty, and short/mid horizon-specific final caps.

Example dry run:
  python run_HARC_ADAS_v9_3_ablation_B0_B4.py --dry_run

Example run:
  python run_HARC_ADAS_v9_3_ablation_B0_B4.py

Example summary-only after runs have completed:
  python run_HARC_ADAS_v9_3_ablation_B0_B4.py --summarize_only
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


METRICS_FILENAME = "metrics_HARC_ADAS_A2_v9_3.json"
LEGACY_METRICS_FILENAME = "metrics_taskC_v9_2_trend_roi.json"

DEFAULT_BASE_OUTPUT_DIR = r"F:\ADNI\PredictionAD\ADNI-MultiPredict\models\final_A2_HARC_ADAS\03_ablation_study"
DEFAULT_SCRIPT_PATH = r"F:\ADNI\PredictionAD\ADNI-MultiPredict\models\final_A2_HARC_ADAS\00_scripts\train_HARC_ADAS_A2_v9_3_no_roi_transformer.py"
DEFAULT_DATA_PATH = r"F:\ADNI\PredictionAD\ADNI-MultiPredict\data\AD_multimodal_master_table_with_roi.csv"
DEFAULT_SPLIT_JSON_PATH = r"F:\ADNI\PredictionAD\ADNI-MultiPredict\models\HARC_ADAS_paper_experiments\00_fixed_split\fixed_patient_split_seed42.json"


ABLATIONS: Dict[str, Dict[str, Any]] = {
    "B0_backbone_only": {
        "id": "B0",
        "display_name": "ADAS-only GRU-D backbone",
        "folder": "B0_backbone_only",
        "component_status": "baseline",
        "note": (
            "ADAS-only GRU-D backbone. Residual correction capacity is forced to zero "
            "so y_corrected equals y_backbone while preserving the common metrics format."
        ),
        "flags": [
            "--max_abs_delta_csf", "0.0",
            "--max_abs_delta_img", "0.0",
            "--shortcut_scale_csf", "0.0",
            "--shortcut_scale_mri", "0.0",
            "--shortcut_scale_fdg", "0.0",
            "--shortcut_scale_abeta", "0.0",
            "--safe_correction_loss_weight", "0.0",
            "--short_horizon_safe_loss_weight", "0.0",
            "--direction_loss_weight", "0.0",
            "--shortcut_l2_weight", "0.0",
            "--shortcut_safe_loss_weight", "0.0",
            "--gate_l1", "0.0",
            "--image_gate_penalty", "0.0",
            "--delta_l2", "0.0",
            "--csf_image_overlap_penalty", "0.0",
            "--csf_image_corr_penalty", "0.0",
            "--correction_epochs", "1",
            "--correction_patience", "1",
        ],
    },
    "B1_final_HARC_ADAS": {
        "id": "B1",
        "display_name": "Final HARC_ADAS",
        "folder": "B1_final_HARC_ADAS",
        "component_status": "final_model",
        "note": (
            "Final HARC_ADAS v9.3. ROI-token Transformer is disabled; shortcut adapter, "
            "historical image memory, horizon-aware residual scaling and short-horizon protection are retained."
        ),
        "flags": [],
    },
    "B2_no_shortcut_adapter": {
        "id": "B2",
        "display_name": "HARC_ADAS w/o modality shortcut adapter",
        "folder": "B2_no_shortcut_adapter",
        "component_status": "removed_shortcut_adapter",
        "note": (
            "Disable modality shortcut adapter and shortcut-specific regularization. "
            "The main gated residual heads are retained."
        ),
        "flags": [
            "--no_modality_shortcut",
            "--shortcut_l2_weight", "0.0",
            "--shortcut_safe_loss_weight", "0.0",
        ],
    },
    "B3_no_image_history_memory": {
        "id": "B3",
        "display_name": "HARC_ADAS w/o historical image memory",
        "folder": "B3_no_image_history_memory",
        "component_status": "removed_image_history_memory",
        "note": (
            "Disable time-decayed historical MRI/FDG/Aβ image memory. "
            "Only current imaging evidence can contribute to the image branches."
        ),
        "flags": [
            "--no_image_history_memory",
        ],
    },
    "B4_no_short_horizon_protection": {
        "id": "B4",
        "display_name": "HARC_ADAS w/o short-horizon protection",
        "folder": "B4_no_short_horizon_protection",
        "component_status": "removed_short_horizon_protection",
        "note": (
            "Disable short-horizon protection: no deterministic horizon gate, no short-horizon safe loss, "
            "no short-horizon selection penalty, and no short/mid-specific tighter correction caps."
        ),
        "flags": [
            "--no_horizon_gate",
            "--short_horizon_safe_loss_weight", "0.0",
            "--short_selection_penalty_weight", "0.0",
            "--short_horizon_final_cap", "3.0",
            "--mid_horizon_final_cap", "3.0",
            "--long_horizon_final_cap", "3.0",
        ],
    },
}

DEFAULT_ABLATIONS = [
    "B0_backbone_only",
    "B1_final_HARC_ADAS",
    "B2_no_shortcut_adapter",
    "B3_no_image_history_memory",
    "B4_no_short_horizon_protection",
]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def as_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    try:
        return float(x)
    except Exception:
        return None


def as_int(x: Any) -> Optional[int]:
    if x is None:
        return None
    try:
        return int(x)
    except Exception:
        return None


def nested_get(d: Dict[str, Any], path: Iterable[Any], default: Any = None) -> Any:
    cur: Any = d
    for key in path:
        if isinstance(cur, dict) and key in cur:
            cur = cur[key]
        else:
            return default
    return cur


def metrics_triplet(prefix: str, block: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    block = block or {}
    return {
        f"{prefix}_MAE": as_float(block.get("mae")),
        f"{prefix}_RMSE": as_float(block.get("rmse")),
        f"{prefix}_R2": as_float(block.get("r2")),
    }


def delta_triplet(prefix: str, block: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    block = block or {}
    return {
        f"{prefix}_MAE": as_float(block.get("mae")),
        f"{prefix}_RMSE": as_float(block.get("rmse")),
        f"{prefix}_R2": as_float(block.get("r2")),
    }


def find_group(rows: List[Dict[str, Any]], group_name: str) -> Optional[Dict[str, Any]]:
    for r in rows or []:
        if str(r.get("group")) == group_name:
            return r
    return None


def extract_horizon(metrics: Dict[str, Any], group: str, label: str) -> Dict[str, Any]:
    rows = nested_get(metrics, ["trend_evaluation", "test", "horizon_bin_comparison"], []) or []
    g = find_group(rows, group)
    if not g:
        return {
            f"N_{label}": None,
            f"Backbone_MAE_{label}": None,
            f"Corrected_MAE_{label}": None,
            f"Delta_MAE_{label}": None,
            f"Backbone_RMSE_{label}": None,
            f"Corrected_RMSE_{label}": None,
            f"Delta_RMSE_{label}": None,
            f"Backbone_R2_{label}": None,
            f"Corrected_R2_{label}": None,
            f"Delta_R2_{label}": None,
        }
    return {
        f"N_{label}": g.get("n"),
        f"Backbone_MAE_{label}": as_float(nested_get(g, ["backbone", "mae"])),
        f"Corrected_MAE_{label}": as_float(nested_get(g, ["corrected", "mae"])),
        f"Delta_MAE_{label}": as_float(nested_get(g, ["delta_corrected_vs_backbone", "mae"])),
        f"Backbone_RMSE_{label}": as_float(nested_get(g, ["backbone", "rmse"])),
        f"Corrected_RMSE_{label}": as_float(nested_get(g, ["corrected", "rmse"])),
        f"Delta_RMSE_{label}": as_float(nested_get(g, ["delta_corrected_vs_backbone", "rmse"])),
        f"Backbone_R2_{label}": as_float(nested_get(g, ["backbone", "r2"])),
        f"Corrected_R2_{label}": as_float(nested_get(g, ["corrected", "r2"])),
        f"Delta_R2_{label}": as_float(nested_get(g, ["delta_corrected_vs_backbone", "r2"])),
    }


def extract_future_step(metrics: Dict[str, Any], group: str, label: str) -> Dict[str, Any]:
    rows = nested_get(metrics, ["trend_evaluation", "test", "future_step_comparison"], []) or []
    g = find_group(rows, str(group))
    if not g:
        return {
            f"N_future_step_{label}": None,
            f"Backbone_MAE_future_step_{label}": None,
            f"Corrected_MAE_future_step_{label}": None,
            f"Delta_MAE_future_step_{label}": None,
        }
    return {
        f"N_future_step_{label}": g.get("n"),
        f"Backbone_MAE_future_step_{label}": as_float(nested_get(g, ["backbone", "mae"])),
        f"Corrected_MAE_future_step_{label}": as_float(nested_get(g, ["corrected", "mae"])),
        f"Delta_MAE_future_step_{label}": as_float(nested_get(g, ["delta_corrected_vs_backbone", "mae"])),
    }


def extract_subset(metrics: Dict[str, Any], subset: str, prefix: str) -> Dict[str, Any]:
    block = nested_get(metrics, ["gated_correction", "subset_comparison", "test", subset], {}) or {}
    return {
        f"{prefix}_N": block.get("n"),
        f"{prefix}_Backbone_MAE": as_float(nested_get(block, ["backbone", "mae"])),
        f"{prefix}_Corrected_MAE": as_float(nested_get(block, ["corrected", "mae"])),
        f"{prefix}_Delta_MAE": as_float(nested_get(block, ["delta_corrected_vs_backbone", "mae"])),
        f"{prefix}_Backbone_RMSE": as_float(nested_get(block, ["backbone", "rmse"])),
        f"{prefix}_Corrected_RMSE": as_float(nested_get(block, ["corrected", "rmse"])),
        f"{prefix}_Delta_RMSE": as_float(nested_get(block, ["delta_corrected_vs_backbone", "rmse"])),
        f"{prefix}_Backbone_R2": as_float(nested_get(block, ["backbone", "r2"])),
        f"{prefix}_Corrected_R2": as_float(nested_get(block, ["corrected", "r2"])),
        f"{prefix}_Delta_R2": as_float(nested_get(block, ["delta_corrected_vs_backbone", "r2"])),
    }


def extract_gate_stats(metrics: Dict[str, Any], subset: str, prefix: str) -> Dict[str, Any]:
    block = nested_get(metrics, ["gated_correction", "gate_stats", "test", subset], {}) or {}
    wanted = [
        "gate_csf_mean", "gate_img_mean", "gate_mri_mean", "gate_fdg_mean", "gate_abeta_mean",
        "abs_corr_csf_mean", "abs_corr_img_mean", "abs_corr_mri_mean", "abs_corr_fdg_mean", "abs_corr_abeta_mean",
        "abs_correction_raw_mean", "abs_correction_final_mean", "abs_shortcut_correction_mean",
        "horizon_scale_mean", "joint_img_scale_mean", "csf_strength_mean",
    ]
    return {f"{prefix}_{k}": as_float(block.get(k)) for k in wanted}


def extract_one_metrics(metrics_path: Path, ablation_key: str) -> Dict[str, Any]:
    with metrics_path.open("r", encoding="utf-8") as f:
        m = json.load(f)

    meta = ABLATIONS.get(ablation_key, {})
    row: Dict[str, Any] = {
        "Ablation_Key": ablation_key,
        "Ablation_ID": meta.get("id", ""),
        "Ablation_Name": meta.get("display_name", ablation_key),
        "Component_Status": meta.get("component_status", ""),
        "Ablation_Note": meta.get("note", ""),
        "Train_Seed": m.get("train_seed", m.get("seed")),
        "Split_Seed": m.get("split_seed"),
        "OOF_Seed": m.get("oof_seed"),
        "Task": m.get("task"),
        "Metrics_Path": str(metrics_path),
        "Run_Dir": str(metrics_path.parent),
    }

    split = m.get("split_summary", {}) or {}
    row.update({
        "Correction_Test_Patients": split.get("correction_test_patients"),
        "Correction_Test_Anchors": split.get("correction_test_anchors"),
        "Correction_Test_Samples": split.get("correction_test_samples"),
        "Full_Backbone_Test_Patients": split.get("full_backbone_test_patients"),
        "Full_Backbone_Test_Samples": split.get("full_backbone_test_samples"),
    })

    usage = nested_get(m, ["v9_3_correction_cohort_filter", "modality_usage_by_split"], []) or []
    test_usage = None
    for u in usage:
        if str(u.get("split")) == "test_correction":
            test_usage = u
            break
    if test_usage:
        row.update({
            "Test_CSF_Rate": as_float(test_usage.get("csf_rate")),
            "Test_Any_Effective_Image_Rate": as_float(test_usage.get("any_effective_image_rate")),
            "Test_MRI_Effective_Rate": as_float(test_usage.get("mri_effective_rate")),
            "Test_FDG_Effective_Rate": as_float(test_usage.get("fdg_effective_rate")),
            "Test_ABeta_Effective_Rate": as_float(test_usage.get("abeta_effective_rate")),
            "Test_Mean_Effective_Image_Count": as_float(test_usage.get("mean_effective_image_count")),
        })

    overall = nested_get(m, ["trend_evaluation", "test", "overall_sample_level"], {}) or {}
    row.update(metrics_triplet("Backbone_Test", overall.get("backbone")))
    row.update(metrics_triplet("Corrected_Test", overall.get("corrected")))
    row.update(delta_triplet("Delta_Test", nested_get(overall, ["delta_corrected_vs_backbone"], None)))

    if row.get("Delta_Test_MAE") is None:
        row["Delta_Test_MAE"] = as_float(nested_get(m, ["gated_correction", "delta_vs_backbone", "test_mae"]))
        row["Delta_Test_RMSE"] = as_float(nested_get(m, ["gated_correction", "delta_vs_backbone", "test_rmse"]))
        row["Delta_Test_R2"] = as_float(nested_get(m, ["gated_correction", "delta_vs_backbone", "test_r2"]))

    for group, label in [("~12m", "12m"), ("~24m", "24m"), ("~36m", "36m"), ("~48m", "48m"), (">54m", "gt54m")]:
        row.update(extract_horizon(m, group, label))

    for step in ["1", "2", "3", "4"]:
        row.update(extract_future_step(m, step, step))

    endpoint = nested_get(m, ["trend_evaluation", "test", "endpoint_comparison"], {}) or {}
    row.update({
        "Endpoint_N_Anchors": endpoint.get("n_anchors"),
        "Endpoint_Mean_Horizon_Months": as_float(endpoint.get("mean_endpoint_horizon_months")),
        "Endpoint_Backbone_MAE": as_float(nested_get(endpoint, ["backbone", "mae"])),
        "Endpoint_Corrected_MAE": as_float(nested_get(endpoint, ["corrected", "mae"])),
        "Endpoint_Delta_MAE": as_float(nested_get(endpoint, ["delta_corrected_vs_backbone", "mae"])),
        "Endpoint_Backbone_RMSE": as_float(nested_get(endpoint, ["backbone", "rmse"])),
        "Endpoint_Corrected_RMSE": as_float(nested_get(endpoint, ["corrected", "rmse"])),
        "Endpoint_Delta_RMSE": as_float(nested_get(endpoint, ["delta_corrected_vs_backbone", "rmse"])),
        "Endpoint_Backbone_R2": as_float(nested_get(endpoint, ["backbone", "r2"])),
        "Endpoint_Corrected_R2": as_float(nested_get(endpoint, ["corrected", "r2"])),
        "Endpoint_Delta_R2": as_float(nested_get(endpoint, ["delta_corrected_vs_backbone", "r2"])),
    })

    slope = nested_get(m, ["trend_evaluation", "test", "slope_comparison"], {}) or {}
    row.update({
        "Slope_N_Anchors": slope.get("n_anchors"),
        "Slope_Backbone_MAE": as_float(nested_get(slope, ["backbone", "slope_mae"])),
        "Slope_Corrected_MAE": as_float(nested_get(slope, ["corrected", "slope_mae"])),
        "Slope_Delta_MAE": as_float(nested_get(slope, ["delta_corrected_vs_backbone", "slope_mae"])),
        "Slope_Backbone_RMSE": as_float(nested_get(slope, ["backbone", "slope_rmse"])),
        "Slope_Corrected_RMSE": as_float(nested_get(slope, ["corrected", "slope_rmse"])),
        "Slope_Delta_RMSE": as_float(nested_get(slope, ["delta_corrected_vs_backbone", "slope_rmse"])),
        "Slope_Backbone_Direction_Accuracy": as_float(nested_get(slope, ["backbone", "direction_accuracy"])),
        "Slope_Corrected_Direction_Accuracy": as_float(nested_get(slope, ["corrected", "direction_accuracy"])),
        "Slope_Delta_Direction_Accuracy": as_float(nested_get(slope, ["delta_corrected_vs_backbone", "direction_accuracy"])),
    })

    row.update(extract_subset(m, "has_csf_only", "CSF_Only"))
    row.update(extract_subset(m, "has_csf_and_image", "CSF_Image"))
    row.update(extract_subset(m, "has_any_image", "Any_Image"))

    diag = nested_get(m, ["correction_diagnostics", "test", "overall"], {}) or {}
    row.update({
        "Correction_Mean_Gain": as_float(diag.get("mean_gain")),
        "Correction_Median_Gain": as_float(diag.get("median_gain")),
        "Correction_Helpful_Rate": as_float(diag.get("helpful_rate")),
        "Correction_Harmful_Rate": as_float(diag.get("harmful_rate")),
        "Correction_Mean_Abs_Correction": as_float(diag.get("mean_abs_correction")),
    })

    row.update(extract_gate_stats(m, "all", "Gate_All"))
    row.update(extract_gate_stats(m, "has_csf_and_image", "Gate_CSF_Image"))
    row.update(extract_gate_stats(m, "has_csf_only", "Gate_CSF_Only"))

    config = m.get("config", {}) or {}
    for k in [
        "no_transformer_adapter", "no_modality_shortcut", "no_image_history_memory", "no_horizon_gate",
        "horizon_gate_min_scale", "horizon_gate_max_scale", "horizon_gate_start_months", "horizon_gate_end_months",
        "short_horizon_safe_loss_weight", "short_horizon_safe_months", "short_horizon_final_cap", "mid_horizon_final_cap", "long_horizon_final_cap",
        "short_selection_penalty_weight", "short_selection_margin", "max_abs_delta_csf", "max_abs_delta_img",
        "safe_correction_loss_weight", "direction_loss_weight", "shortcut_l2_weight", "shortcut_safe_loss_weight",
        "shortcut_scale_csf", "shortcut_scale_mri", "shortcut_scale_fdg", "shortcut_scale_abeta",
    ]:
        if k in config:
            row[f"Config_{k}"] = config[k]

    return row


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    fields: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fields:
                fields.append(k)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, obj: Any) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def quote_cmd(cmd: Sequence[str]) -> str:
    return " ".join([f'"{c}"' if (" " in str(c) or "\\" in str(c)) else str(c) for c in cmd])


def validate_script_path(script_path: Path, wrapper_path: Path) -> None:
    try:
        script_resolved = script_path.resolve()
        wrapper_resolved = wrapper_path.resolve()
    except Exception:
        script_resolved = script_path
        wrapper_resolved = wrapper_path
    if script_resolved == wrapper_resolved:
        raise ValueError(
            "--script_path points to this ablation wrapper itself. It must point to "
            "train_HARC_ADAS_A2_v9_3_no_roi_transformer.py."
        )
    if script_path.name.startswith("run_HARC_ADAS") or script_path.name.startswith("run_A2"):
        raise ValueError(
            f"--script_path appears to be a wrapper script: {script_path}. "
            "Please provide train_HARC_ADAS_A2_v9_3_no_roi_transformer.py."
        )
    if script_path.name != "train_HARC_ADAS_A2_v9_3_no_roi_transformer.py":
        print(f"[Warn] --script_path does not use the expected training script name: {script_path.name}")


def resolve_ablations(values: List[str]) -> List[str]:
    if not values or values == ["default"] or values == ["all"]:
        vals = list(DEFAULT_ABLATIONS)
    else:
        vals = values
    unknown = [v for v in vals if v not in ABLATIONS]
    if unknown:
        raise ValueError(f"Unknown ablation(s): {unknown}. Choices: {sorted(ABLATIONS)}")
    return vals


def expected_metrics_path(output_dir: Path, split_seed: int, train_seed: int, no_seed_output_subdir: bool) -> Path:
    if no_seed_output_subdir:
        return output_dir / METRICS_FILENAME
    return output_dir / f"split{split_seed}_train{train_seed}" / METRICS_FILENAME


def build_command(args: argparse.Namespace, ablation_key: str, train_seed: int) -> Tuple[List[str], Path]:
    ab = ABLATIONS[ablation_key]
    out_dir = Path(args.base_output_dir) / ab["folder"]
    ensure_dir(out_dir)

    run_config = {
        "ablation_key": ablation_key,
        "ablation_id": ab["id"],
        "display_name": ab["display_name"],
        "component_status": ab["component_status"],
        "note": ab["note"],
        "flags": ab["flags"],
        "train_seed": train_seed,
        "split_seed": args.split_seed,
        "oof_seed": args.oof_seed if args.oof_seed is not None else args.split_seed,
        "script_path": args.script_path,
        "data_path": args.data_path,
        "split_json_path": args.split_json_path,
        "output_dir": str(out_dir),
        "metrics_filename": METRICS_FILENAME,
    }
    write_json(out_dir / "run_config_ablation.json", run_config)

    cmd = [
        args.python_executable,
        args.script_path,
        "--data_path", args.data_path,
        "--split_seed", str(args.split_seed),
        "--train_seed", str(train_seed),
        "--oof_seed", str(args.oof_seed if args.oof_seed is not None else args.split_seed),
        "--output_dir", str(out_dir),
        "--cohort_filter", args.cohort_filter,
        "--no_transformer_adapter",
    ]
    if args.split_json_path:
        cmd += ["--split_json_path", args.split_json_path]
    if args.force_cpu:
        cmd += ["--force_cpu"]
    if args.no_seed_output_subdir:
        cmd += ["--no_seed_output_subdir"]
    if args.write_legacy_metrics_name:
        cmd += ["--write_legacy_metrics_name"]
    cmd += list(ab["flags"])
    if args.extra_train_args:
        cmd += list(args.extra_train_args)

    exp_metrics = expected_metrics_path(out_dir, args.split_seed, train_seed, args.no_seed_output_subdir)
    return cmd, exp_metrics


def run_commands(args: argparse.Namespace, ablations: List[str]) -> List[Dict[str, Any]]:
    plan: List[Dict[str, Any]] = []
    for ablation_key in ablations:
        for seed in args.train_seeds:
            train_seed = int(seed)
            cmd, exp_metrics = build_command(args, ablation_key, train_seed)
            meta = ABLATIONS[ablation_key]
            row = {
                "Ablation_Key": ablation_key,
                "Ablation_ID": meta["id"],
                "Ablation_Name": meta["display_name"],
                "Train_Seed": train_seed,
                "Expected_Metrics_Path": str(exp_metrics),
                "Output_Folder": str(Path(args.base_output_dir) / meta["folder"]),
                "Command": quote_cmd(cmd),
                "Status": "planned",
            }
            plan.append(row)

            print("\n" + "=" * 120)
            print(f"[Plan] {meta['id']} {meta['display_name']} | train_seed={train_seed}")
            print(row["Command"])

            if args.skip_existing and exp_metrics.exists():
                row["Status"] = "skipped_existing"
                print(f"[Skip] Existing metrics found: {exp_metrics}")
                continue
            if args.dry_run:
                row["Status"] = "dry_run"
                continue

            try:
                subprocess.run(cmd, check=True)
                row["Status"] = "success"
            except subprocess.CalledProcessError as exc:
                row["Status"] = "failed"
                row["Return_Code"] = exc.returncode
                print(f"[Error] Command failed for {ablation_key}, seed={train_seed}: {exc}")
                if not args.continue_on_error:
                    raise
    return plan


def collect_summary(base_output_dir: Path, ablations: List[str]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    found: List[Dict[str, Any]] = []
    for ablation_key in ablations:
        folder = ABLATIONS[ablation_key]["folder"]
        ablation_dir = base_output_dir / folder
        metrics_files = sorted(ablation_dir.rglob(METRICS_FILENAME)) if ablation_dir.exists() else []
        # Fallback for legacy compatible metrics only if primary v9.3 metrics are absent.
        if not metrics_files and ablation_dir.exists():
            metrics_files = sorted(ablation_dir.rglob(LEGACY_METRICS_FILENAME))
        for mp in metrics_files:
            item = {
                "Ablation_Key": ablation_key,
                "Ablation_ID": ABLATIONS[ablation_key]["id"],
                "Ablation_Folder": str(ablation_dir),
                "Metrics_Path": str(mp),
                "Parse_Status": "pending",
            }
            try:
                row = extract_one_metrics(mp, ablation_key)
                rows.append(row)
                item["Parse_Status"] = "success"
            except Exception as exc:
                item["Parse_Status"] = "failed"
                item["Parse_Error"] = repr(exc)
            found.append(item)
    order = {k: i for i, k in enumerate(DEFAULT_ABLATIONS)}
    rows.sort(key=lambda r: (order.get(r.get("Ablation_Key"), 999), as_int(r.get("Train_Seed")) or 0, r.get("Metrics_Path", "")))
    return rows, found


def make_compact_main_table(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    compact: List[Dict[str, Any]] = []
    for r in rows:
        compact.append({
            "Ablation_ID": r.get("Ablation_ID"),
            "Model": r.get("Ablation_Name"),
            "Removed_or_Changed_Component": r.get("Component_Status"),
            "Train_Seed": r.get("Train_Seed"),
            "Overall_MAE": r.get("Corrected_Test_MAE"),
            "Overall_RMSE": r.get("Corrected_Test_RMSE"),
            "Overall_R2": r.get("Corrected_Test_R2"),
            "Delta_MAE_vs_Backbone": r.get("Delta_Test_MAE"),
            "Delta_RMSE_vs_Backbone": r.get("Delta_Test_RMSE"),
            "Delta_R2_vs_Backbone": r.get("Delta_Test_R2"),
            "MAE_12m": r.get("Corrected_MAE_12m"),
            "Delta_MAE_12m": r.get("Delta_MAE_12m"),
            "MAE_gt54m": r.get("Corrected_MAE_gt54m"),
            "Delta_MAE_gt54m": r.get("Delta_MAE_gt54m"),
            "Endpoint_MAE": r.get("Endpoint_Corrected_MAE"),
            "Endpoint_Delta_MAE": r.get("Endpoint_Delta_MAE"),
            "Slope_MAE": r.get("Slope_Corrected_MAE"),
            "Slope_Delta_MAE": r.get("Slope_Delta_MAE"),
            "CSF_Only_MAE": r.get("CSF_Only_Corrected_MAE"),
            "CSF_Only_Delta_MAE": r.get("CSF_Only_Delta_MAE"),
            "CSF_Image_MAE": r.get("CSF_Image_Corrected_MAE"),
            "CSF_Image_Delta_MAE": r.get("CSF_Image_Delta_MAE"),
            "Helpful_Rate": r.get("Correction_Helpful_Rate"),
            "Harmful_Rate": r.get("Correction_Harmful_Rate"),
            "Mean_Abs_Correction": r.get("Correction_Mean_Abs_Correction"),
        })
    return compact


def main() -> None:
    parser = argparse.ArgumentParser(description="Run B0-B4 ablation study for HARC_ADAS v9.3 final model.")
    parser.add_argument("--script_path", type=str, default=DEFAULT_SCRIPT_PATH, help="Path to train_HARC_ADAS_A2_v9_3_no_roi_transformer.py.")
    parser.add_argument("--base_output_dir", type=str, default=DEFAULT_BASE_OUTPUT_DIR, help="Ablation-study root folder. Subfolders B0-B4 are created here.")
    parser.add_argument("--data_path", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("--split_json_path", type=str, default=DEFAULT_SPLIT_JSON_PATH)
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--train_seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--oof_seed", type=int, default=None)
    parser.add_argument("--cohort_filter", type=str, default="csf_required")
    parser.add_argument("--ablations", nargs="+", default=["default"], help="Ablation keys, or 'default'/'all'. Choices: B0_backbone_only, B1_final_HARC_ADAS, B2_no_shortcut_adapter, B3_no_image_history_memory, B4_no_short_horizon_protection.")
    parser.add_argument("--python_executable", type=str, default=sys.executable)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--summarize_only", action="store_true", help="Do not train; recursively summarize existing metrics JSON files.")
    parser.add_argument("--skip_existing", action="store_true", help="Skip a run when its expected metrics_HARC_ADAS_A2_v9_3.json already exists.")
    parser.add_argument("--continue_on_error", action="store_true")
    parser.add_argument("--force_cpu", action="store_true")
    parser.add_argument("--no_seed_output_subdir", action="store_true", help="Pass through to training script. Usually keep False so outputs go to split42_train42.")
    parser.add_argument("--write_legacy_metrics_name", action="store_true", help="Ask training script to additionally write metrics_taskC_v9_2_trend_roi.json.")
    parser.add_argument("--summary_filename", type=str, default="HARC_ADAS_v9_3_ablation_B0_B4_summary_by_run.csv")
    parser.add_argument("--compact_summary_filename", type=str, default="HARC_ADAS_v9_3_ablation_B0_B4_main_table.csv")
    parser.add_argument("--found_index_filename", type=str, default="HARC_ADAS_v9_3_ablation_B0_B4_found_metrics_index.csv")
    parser.add_argument("--plan_filename", type=str, default="HARC_ADAS_v9_3_ablation_B0_B4_plan.csv")
    parser.add_argument("--wrapper_config_filename", type=str, default="HARC_ADAS_v9_3_ablation_B0_B4_wrapper_config.json")
    parser.add_argument("--extra_train_args", nargs=argparse.REMAINDER, help="Optional extra training-script arguments appended to every command. Put this last.")
    args = parser.parse_args()

    wrapper_path = Path(__file__)
    script_path = Path(args.script_path)
    validate_script_path(script_path, wrapper_path)

    base_output_dir = Path(args.base_output_dir)
    ensure_dir(base_output_dir)
    ablations = resolve_ablations(args.ablations)

    wrapper_config = {
        "model_name": "HARC_ADAS",
        "model_version": "v9.3",
        "ablation_design": "B0-B4 final-model-centered ablation; ROI-token Transformer is excluded by design.",
        "metrics_filename": METRICS_FILENAME,
        "script_path": args.script_path,
        "base_output_dir": args.base_output_dir,
        "data_path": args.data_path,
        "split_json_path": args.split_json_path,
        "split_seed": args.split_seed,
        "train_seeds": args.train_seeds,
        "oof_seed": args.oof_seed if args.oof_seed is not None else args.split_seed,
        "ablations": {k: ABLATIONS[k] for k in ablations},
    }
    write_json(base_output_dir / args.wrapper_config_filename, wrapper_config)

    print("[Info] Ablation root:", base_output_dir)
    print("[Info] Training script:", args.script_path)
    print("[Info] Ablations:", ", ".join(ablations))
    print("[Info] Train seeds:", args.train_seeds)
    print("[Info] ROI-token Transformer: excluded; every run uses --no_transformer_adapter.")

    if not args.summarize_only:
        plan = run_commands(args, ablations)
        write_csv(base_output_dir / args.plan_filename, plan)
        print("[Info] Saved plan:", base_output_dir / args.plan_filename)

    rows, found = collect_summary(base_output_dir, ablations)
    write_csv(base_output_dir / args.summary_filename, rows)
    write_csv(base_output_dir / args.compact_summary_filename, make_compact_main_table(rows))
    write_csv(base_output_dir / args.found_index_filename, found)

    print("\n[Info] Found metrics files:", len(found))
    print("[Info] Successfully summarized rows:", len(rows))
    print("[Info] Full summary CSV:", base_output_dir / args.summary_filename)
    print("[Info] Compact main table CSV:", base_output_dir / args.compact_summary_filename)
    print("[Info] Found-index CSV:", base_output_dir / args.found_index_filename)

    if not rows:
        print("[Warn] No summary rows were created. Check whether metrics_HARC_ADAS_A2_v9_3.json exists under each B0-B4 folder.")


if __name__ == "__main__":
    main()
