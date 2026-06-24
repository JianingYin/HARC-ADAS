#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
HARC-ADAS A2/v9.3 parameter sensitivity: short_horizon_safe_loss_weight

One-factor-at-a-time parameter sensitivity script for final HARC-ADAS A2 / v9.3.
This script calls train_HARC_ADAS_A2_v9_3_no_roi_transformer.py repeatedly while
varying ONLY one target parameter. The ROI-token Transformer adapter is explicitly
disabled by passing --no_transformer_adapter.

Default Windows example:
python run_A2_v9_3_sensitivity_short_horizon_safe_loss_weight.py --dry_run
python run_A2_v9_3_sensitivity_short_horizon_safe_loss_weight.py
python run_A2_v9_3_sensitivity_short_horizon_safe_loss_weight.py --summarize_only

Any unknown arguments are forwarded directly to the training script, e.g.:
python run_A2_v9_3_sensitivity_short_horizon_safe_loss_weight.py --correction_epochs 80 --backbone_epochs 80
"""

import argparse
import csv
import json
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

EXPERIMENT = "short_horizon_safe_loss_weight"
PARAM_ARG = "--short_horizon_safe_loss_weight"
VALUES = ['0.10', '0.25', '0.40']
DEFAULT_VALUE = "0.25"
METRICS_FILENAMES = ["metrics_HARC_ADAS_A2_v9_3.json", "metrics_taskC_v9_2_trend_roi.json"]

DEFAULT_SCRIPT_PATH = r"F:\ADNI\PredictionAD\ADNI-MultiPredict\models\final_A2_HARC_ADAS\00_scripts\train_HARC_ADAS_A2_v9_3_no_roi_transformer.py"
DEFAULT_BASE_OUTPUT_DIR = r"F:\ADNI\PredictionAD\ADNI-MultiPredict\models\final_A2_HARC_ADAS\02_parameter_sensitivity"
DEFAULT_DATA_PATH = r"F:\ADNI\PredictionAD\ADNI-MultiPredict\data\AD_multimodal_master_table_with_roi.csv"
DEFAULT_SPLIT_JSON_PATH = r"F:\ADNI\PredictionAD\ADNI-MultiPredict\models\HARC_ADAS_paper_experiments\00_fixed_split\fixed_patient_split_seed42.json"


def value_to_cli_value(value: str) -> str:
    s = str(value).strip().lower()
    if s in {"no_cap", "none", "inf", "infinite"}:
        # The v9.3 training script expects a finite float. 999.0 is effectively
        # uncapped for ADAS residual correction and matches the previous protocol.
        return "999.0"
    return str(value)


def value_to_label(value: str) -> str:
    s = str(value).strip().lower()
    if s in {"no_cap", "none", "inf", "infinite"}:
        return "no_cap"
    return s.replace(".", "p").replace("-", "m")


def safe_get(d: Any, path: Iterable[Any], default: Any = None) -> Any:
    cur = d
    for key in path:
        if isinstance(cur, dict) and key in cur:
            cur = cur[key]
        elif isinstance(cur, list) and isinstance(key, int) and 0 <= key < len(cur):
            cur = cur[key]
        else:
            return default
    return cur


def find_group(rows: List[Dict[str, Any]], group: str) -> Optional[Dict[str, Any]]:
    for row in rows or []:
        if str(row.get("group")) == str(group):
            return row
    return None


def fmt_float_for_comparison(value: str) -> Optional[float]:
    try:
        return float(value_to_cli_value(value))
    except Exception:
        return None


def is_default_value(value: str) -> bool:
    a = fmt_float_for_comparison(value)
    b = fmt_float_for_comparison(DEFAULT_VALUE)
    if a is None or b is None:
        return str(value).strip().lower() == str(DEFAULT_VALUE).strip().lower()
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


def flatten_metrics(metrics: Dict[str, Any], value: str, train_seed: int, metrics_path: Path) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "Experiment": EXPERIMENT,
        "Parameter_Arg": PARAM_ARG,
        "Parameter_Value": str(value),
        "Parameter_CLI_Value": value_to_cli_value(value),
        "Default_v9_3": DEFAULT_VALUE,
        "Is_Default_v9_3": is_default_value(value),
        "Train_Seed": int(train_seed),
        "Split_Seed": metrics.get("split_seed"),
        "OOF_Seed": metrics.get("oof_seed"),
        "Task": metrics.get("task"),
        "Metrics_Path": str(metrics_path),
        "Run_Dir": str(metrics_path.parent.parent if metrics_path.parent.name.startswith("split") else metrics_path.parent),
        "Backbone_Best_Epoch": safe_get(metrics, ["backbone", "best_epoch"]),
        "Correction_Best_Epoch": safe_get(metrics, ["gated_correction", "best_epoch"]),
        "Selection_Score": safe_get(metrics, ["gated_correction", "best_selection_score"]),
        "Val_Short_Selection_Penalty": safe_get(metrics, ["gated_correction", "best_selection_breakdown", "short_selection_penalty"]),
        "Correction_Train_Samples": safe_get(metrics, ["split_summary", "correction_train_samples"]),
        "Correction_Val_Samples": safe_get(metrics, ["split_summary", "correction_val_samples"]),
        "Correction_Test_Samples": safe_get(metrics, ["split_summary", "correction_test_samples"]),
        "Correction_Test_Patients": safe_get(metrics, ["split_summary", "correction_test_patients"]),
    }

    for split in ["train", "val", "test"]:
        for metric in ["mae", "rmse", "r2"]:
            row[f"Backbone_{split.capitalize()}_{metric.upper()}"] = safe_get(metrics, ["backbone", split, metric])
            row[f"Corrected_{split.capitalize()}_{metric.upper()}"] = safe_get(metrics, ["gated_correction", split, metric])

    for metric in ["test_mae", "test_rmse", "test_r2", "val_mae", "val_rmse", "val_r2"]:
        row[f"Delta_{metric.upper()}"] = safe_get(metrics, ["gated_correction", "delta_vs_backbone", metric])

    # Horizon bins.
    horizon_rows = safe_get(metrics, ["trend_evaluation", "test", "horizon_bin_comparison"], []) or []
    for group, label in [("~12m", "12m"), ("~24m", "24m"), ("~36m", "36m"), ("~48m", "48m"), (">54m", "gt54m")]:
        g = find_group(horizon_rows, group)
        if g is not None:
            row[f"N_{label}"] = g.get("n")
            row[f"Backbone_MAE_{label}"] = safe_get(g, ["backbone", "mae"])
            row[f"Corrected_MAE_{label}"] = safe_get(g, ["corrected", "mae"])
            row[f"Delta_MAE_{label}"] = safe_get(g, ["delta_corrected_vs_backbone", "mae"])
            row[f"Backbone_RMSE_{label}"] = safe_get(g, ["backbone", "rmse"])
            row[f"Corrected_RMSE_{label}"] = safe_get(g, ["corrected", "rmse"])
            row[f"Delta_RMSE_{label}"] = safe_get(g, ["delta_corrected_vs_backbone", "rmse"])
            row[f"Backbone_R2_{label}"] = safe_get(g, ["backbone", "r2"])
            row[f"Corrected_R2_{label}"] = safe_get(g, ["corrected", "r2"])
            row[f"Delta_R2_{label}"] = safe_get(g, ["delta_corrected_vs_backbone", "r2"])

    # Future steps.
    step_rows = safe_get(metrics, ["trend_evaluation", "test", "future_step_comparison"], []) or []
    for step in ["1", "2", "3", "4"]:
        g = find_group(step_rows, step)
        if g is not None:
            row[f"N_step{step}"] = g.get("n")
            row[f"Backbone_MAE_step{step}"] = safe_get(g, ["backbone", "mae"])
            row[f"Corrected_MAE_step{step}"] = safe_get(g, ["corrected", "mae"])
            row[f"Delta_MAE_step{step}"] = safe_get(g, ["delta_corrected_vs_backbone", "mae"])

    # Endpoint / slope / smoothness.
    for metric in ["mae", "rmse", "r2"]:
        row[f"Endpoint_Backbone_{metric.upper()}"] = safe_get(metrics, ["trend_evaluation", "test", "endpoint_comparison", "backbone", metric])
        row[f"Endpoint_Corrected_{metric.upper()}"] = safe_get(metrics, ["trend_evaluation", "test", "endpoint_comparison", "corrected", metric])
        row[f"Endpoint_Delta_{metric.upper()}"] = safe_get(metrics, ["trend_evaluation", "test", "endpoint_comparison", "delta_corrected_vs_backbone", metric])
    row["Endpoint_N_Anchors"] = safe_get(metrics, ["trend_evaluation", "test", "endpoint_comparison", "n_anchors"])
    row["Endpoint_Mean_Horizon_Months"] = safe_get(metrics, ["trend_evaluation", "test", "endpoint_comparison", "mean_endpoint_horizon_months"])

    for metric in ["slope_mae", "slope_rmse", "direction_accuracy"]:
        out_name = metric.upper()
        row[f"Slope_Backbone_{out_name}"] = safe_get(metrics, ["trend_evaluation", "test", "slope_comparison", "backbone", metric])
        row[f"Slope_Corrected_{out_name}"] = safe_get(metrics, ["trend_evaluation", "test", "slope_comparison", "corrected", metric])
        row[f"Slope_Delta_{out_name}"] = safe_get(metrics, ["trend_evaluation", "test", "slope_comparison", "delta_corrected_vs_backbone", metric])
    row["Slope_N_Anchors"] = safe_get(metrics, ["trend_evaluation", "test", "slope_comparison", "n_anchors"])

    row["Smoothness_Backbone_Gap_To_True"] = safe_get(metrics, ["trend_evaluation", "test", "smoothness_comparison", "backbone", "mean_gap_to_true"])
    row["Smoothness_Corrected_Gap_To_True"] = safe_get(metrics, ["trend_evaluation", "test", "smoothness_comparison", "corrected", "mean_gap_to_true"])
    row["Smoothness_Delta_Gap_To_True"] = safe_get(metrics, ["trend_evaluation", "test", "smoothness_comparison", "delta_corrected_vs_backbone", "mean_gap_to_true"])

    # Subgroups.
    for subset, label in [("has_csf_only", "CSF_Only"), ("has_csf_and_image", "CSF_Image"), ("has_any_image", "Any_Image")]:
        row[f"{label}_N"] = safe_get(metrics, ["gated_correction", "subset_comparison", "test", subset, "n"])
        for metric in ["mae", "rmse", "r2"]:
            row[f"{label}_Backbone_{metric.upper()}"] = safe_get(metrics, ["gated_correction", "subset_comparison", "test", subset, "backbone", metric])
            row[f"{label}_Corrected_{metric.upper()}"] = safe_get(metrics, ["gated_correction", "subset_comparison", "test", subset, "corrected", metric])
            row[f"{label}_Delta_{metric.upper()}"] = safe_get(metrics, ["gated_correction", "subset_comparison", "test", subset, "delta_corrected_vs_backbone", metric])

    # Correction diagnostics, if present.
    for metric in ["mean_gain", "helpful_rate", "harmful_rate", "mean_abs_correction"]:
        row[f"Correction_{metric}"] = safe_get(metrics, ["correction_diagnostics", "test", "overall", metric])

    # Gate / correction magnitude stats.
    for subset, subset_label in [("all", "All"), ("has_csf_and_image", "CSF_Image")]:
        for metric in [
            "gate_csf_mean", "gate_img_mean", "gate_mri_mean", "gate_fdg_mean", "gate_abeta_mean",
            "abs_corr_csf_mean", "abs_corr_img_mean", "abs_correction_final_mean", "abs_shortcut_correction_mean",
        ]:
            row[f"Gate_{subset_label}_{metric}"] = safe_get(metrics, ["gated_correction", "gate_stats", "test", subset, metric])

    return row


def write_rows_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for row in rows:
        for k in row.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def locate_metrics(run_dir: Path, split_seed: int, train_seed: int) -> Optional[Path]:
    candidates: List[Path] = []
    for filename in METRICS_FILENAMES:
        candidates.append(run_dir / f"split{split_seed}_train{train_seed}" / filename)
        candidates.append(run_dir / filename)
    for c in candidates:
        if c.exists():
            return c
    for filename in METRICS_FILENAMES:
        found = list(run_dir.rglob(filename)) if run_dir.exists() else []
        if found:
            seed_tag = f"split{split_seed}_train{train_seed}"
            for f in found:
                if seed_tag in str(f):
                    return f
            return found[0]
    return None


def build_plan(args: argparse.Namespace, forwarded_args: List[str]) -> List[Dict[str, Any]]:
    plan: List[Dict[str, Any]] = []
    exp_dir = Path(args.base_output_dir) / EXPERIMENT
    for value in args.values:
        label = value_to_label(value)
        cli_value = value_to_cli_value(value)
        for seed in args.train_seeds:
            run_dir = exp_dir / f"{EXPERIMENT}_{label}_seed{seed}"
            cmd = [
                args.python_exe,
                args.script_path,
                "--data_path", args.data_path,
                "--split_seed", str(args.split_seed),
                "--train_seed", str(seed),
                "--oof_seed", str(args.oof_seed),
                "--split_json_path", args.split_json_path,
                "--output_dir", str(run_dir),
                "--no_transformer_adapter",
                PARAM_ARG, str(cli_value),
            ]
            cmd.extend(forwarded_args)
            plan.append({
                "Experiment": EXPERIMENT,
                "Parameter_Arg": PARAM_ARG,
                "Parameter_Value": str(value),
                "Parameter_CLI_Value": str(cli_value),
                "Default_v9_3": DEFAULT_VALUE,
                "Is_Default_v9_3": is_default_value(value),
                "Train_Seed": int(seed),
                "Split_Seed": int(args.split_seed),
                "Run_Dir": str(run_dir),
                "Expected_Metrics_Path": str(run_dir / f"split{args.split_seed}_train{seed}" / METRICS_FILENAMES[0]),
                "Command": " ".join(f'"{x}"' if " " in str(x) else str(x) for x in cmd),
                "Command_List": cmd,
            })
    return plan


def save_plan_and_config(args: argparse.Namespace, forwarded_args: List[str], plan: List[Dict[str, Any]], exp_dir: Path) -> None:
    exp_dir.mkdir(parents=True, exist_ok=True)
    plan_rows = [{k: v for k, v in item.items() if k != "Command_List"} for item in plan]
    write_rows_csv(plan_rows, exp_dir / f"{EXPERIMENT}_parameter_sensitivity_plan.csv")
    config = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "experiment": EXPERIMENT,
        "parameter_arg": PARAM_ARG,
        "values": args.values,
        "default_v9_3": DEFAULT_VALUE,
        "script_path": args.script_path,
        "data_path": args.data_path,
        "split_json_path": args.split_json_path,
        "base_output_dir": args.base_output_dir,
        "train_seeds": args.train_seeds,
        "split_seed": args.split_seed,
        "oof_seed": args.oof_seed,
        "forced_flags": ["--no_transformer_adapter"],
        "forwarded_train_args": forwarded_args,
        "note": "Final A2/v9.3 parameter sensitivity. ROI-token Transformer is explicitly disabled for every run.",
    }
    with (exp_dir / f"{EXPERIMENT}_wrapper_config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)


def run_command(cmd: List[str], dry_run: bool, continue_on_error: bool) -> int:
    printable = " ".join(f'"{x}"' if " " in str(x) else str(x) for x in cmd)
    print("\n[Run]", printable)
    if dry_run:
        return 0
    try:
        completed = subprocess.run(cmd, check=True)
        return int(completed.returncode)
    except subprocess.CalledProcessError as e:
        print(f"[Error] Command failed with return code {e.returncode}")
        if not continue_on_error:
            raise
        return int(e.returncode)


def summarize(plan: List[Dict[str, Any]], exp_dir: Path) -> None:
    rows: List[Dict[str, Any]] = []
    found_rows: List[Dict[str, Any]] = []
    missing_rows: List[Dict[str, Any]] = []
    for item in plan:
        run_dir = Path(item["Run_Dir"])
        seed = int(item["Train_Seed"])
        split_seed = int(item["Split_Seed"])
        metrics_path = locate_metrics(run_dir, split_seed=split_seed, train_seed=seed)
        if metrics_path is None:
            missing_rows.append({k: v for k, v in item.items() if k != "Command_List"})
            continue
        with metrics_path.open("r", encoding="utf-8") as f:
            metrics = json.load(f)
        rows.append(flatten_metrics(metrics, value=str(item["Parameter_Value"]), train_seed=seed, metrics_path=metrics_path))
        found_rows.append({
            "Experiment": EXPERIMENT,
            "Parameter_Value": item["Parameter_Value"],
            "Train_Seed": seed,
            "Run_Dir": str(run_dir),
            "Expected_Metrics_Path": item["Expected_Metrics_Path"],
            "Resolved_Metrics_Path": str(metrics_path),
        })

    summary_path = exp_dir / f"{EXPERIMENT}_parameter_sensitivity_summary_by_run.csv"
    found_path = exp_dir / f"{EXPERIMENT}_found_metrics_index.csv"
    write_rows_csv(rows, summary_path)
    write_rows_csv(found_rows, found_path)
    if missing_rows:
        write_rows_csv(missing_rows, exp_dir / f"{EXPERIMENT}_missing_metrics.csv")
        print(f"[Warn] Missing metrics: {len(missing_rows)}. See {EXPERIMENT}_missing_metrics.csv")
    print(f"[Info] Found metrics: {len(found_rows)}")
    print(f"[Info] Summary rows: {len(rows)}")
    print(f"[Info] Summary saved to: {summary_path}")


def parse_args() -> Tuple[argparse.Namespace, List[str]]:
    parser = argparse.ArgumentParser(
        description=f"Run A2/v9.3 one-factor sensitivity experiment for {EXPERIMENT}.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--script_path", type=str, default=DEFAULT_SCRIPT_PATH, help="Path to train_HARC_ADAS_A2_v9_3_no_roi_transformer.py")
    parser.add_argument("--base_output_dir", type=str, default=DEFAULT_BASE_OUTPUT_DIR, help="Base output directory. This script writes into base_output_dir/EXPERIMENT.")
    parser.add_argument("--data_path", type=str, default=DEFAULT_DATA_PATH, help="Input master table CSV/XLSX path.")
    parser.add_argument("--split_json_path", type=str, default=DEFAULT_SPLIT_JSON_PATH, help="Fixed patient split JSON path.")
    parser.add_argument("--split_seed", type=int, default=42, help="Fixed patient split seed.")
    parser.add_argument("--train_seeds", type=int, nargs="+", default=[42], help="Training seeds. For parameter screening, use only 42.")
    parser.add_argument("--oof_seed", type=int, default=42, help="Fixed OOF fold seed.")
    parser.add_argument("--values", type=str, nargs="+", default=VALUES, help="Parameter values to test. Defaults to the planned A2 grid.")
    parser.add_argument("--python_exe", type=str, default=sys.executable, help="Python executable used to launch training.")
    parser.add_argument("--dry_run", action="store_true", help="Print commands and write plan, but do not run training.")
    parser.add_argument("--summarize_only", action="store_true", help="Do not run training; only summarize existing metrics for the planned values/seeds.")
    parser.add_argument("--skip_existing", action="store_true", help="Skip a run when its metrics file already exists.")
    parser.add_argument("--continue_on_error", action="store_true", help="Continue if one run fails.")
    args, forwarded_args = parser.parse_known_args()
    return args, forwarded_args


def main() -> None:
    args, forwarded_args = parse_args()
    exp_dir = Path(args.base_output_dir) / EXPERIMENT
    exp_dir.mkdir(parents=True, exist_ok=True)

    plan = build_plan(args, forwarded_args)
    save_plan_and_config(args, forwarded_args, plan, exp_dir)

    print(f"[Info] HARC-ADAS A2/v9.3 parameter sensitivity: {EXPERIMENT}")
    print(f"[Info] Values: {args.values}")
    print(f"[Info] Train seeds: {args.train_seeds}")
    print(f"[Info] Experiment output directory: {exp_dir}")
    print(f"[Info] Planned runs: {len(plan)}")
    print(f"[Info] Plan saved to: {exp_dir / (EXPERIMENT + '_parameter_sensitivity_plan.csv')}")

    if not args.summarize_only:
        for item in plan:
            run_dir = Path(item["Run_Dir"])
            run_dir.mkdir(parents=True, exist_ok=True)
            existing = locate_metrics(run_dir, split_seed=int(item["Split_Seed"]), train_seed=int(item["Train_Seed"]))
            if args.skip_existing and existing is not None:
                print(f"[Skip] Existing metrics found: {existing}")
                continue
            run_cfg = {k: v for k, v in item.items() if k != "Command_List"}
            run_cfg["Command_List"] = item["Command_List"]
            with (run_dir / "run_config_parameter_sensitivity.json").open("w", encoding="utf-8") as f:
                json.dump(run_cfg, f, indent=2, ensure_ascii=False)
            run_command(item["Command_List"], dry_run=args.dry_run, continue_on_error=args.continue_on_error)

    if args.dry_run:
        print("[Info] Dry run only. No training was launched and no summary was created.")
    else:
        summarize(plan, exp_dir)


if __name__ == "__main__":
    main()
