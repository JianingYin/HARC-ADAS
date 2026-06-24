#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Audit CSF / MRI / FDG / Aβ missingness and historical image supplementation.

Purpose
-------
1) Reproduce the current Task-C image historical memory rule:
   - current image available -> use current evidence, confidence=1
   - current image missing -> search nearest previous same-patient same-modality image
   - historical image is accepted only within modality-specific lookback window
   - confidence = exp(-gap_months / tau_months)
   - CSF is NOT historically carried forward

2) Count, at visit / anchor / flattened sample level:
   - how many MRI / FDG / Aβ are current, history-filled, still missing
   - how many have CSF but no image / all images / MRI / FDG / Aβ
   - counts before and after historical image supplementation

3) Export recommended candidate cohorts for less extreme missingness.

Example
-------
python audit_csf_image_missingness_and_cohorts.py \
  --data_path F:/ADNI/PredictionAD/ADNI-MultiPredict/data/AD_multimodal_master_table_with_roi.csv \
  --output_dir F:/ADNI/PredictionAD/ADNI-MultiPredict/data/audit_missingness_v1
"""

import argparse
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

DAYS_PER_MONTH = 30.4375


def safe_float(x, default=np.nan) -> float:
    try:
        if pd.isna(x):
            return default
        return float(x)
    except Exception:
        return default


def as_binary_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.zeros(len(df), dtype=np.int8), index=df.index)
    return (pd.to_numeric(df[col], errors="coerce").fillna(0.0) == 1.0).astype(np.int8)


def delta_to_months(delta: float, unit: str) -> float:
    if not np.isfinite(delta):
        return np.nan
    if unit == "years":
        return float(delta) * 12.0
    if unit == "days":
        return float(delta) / DAYS_PER_MONTH
    return float(delta)


def exp_decay_confidence(gap_months: float, tau_months: float, max_months: float) -> float:
    if not np.isfinite(gap_months):
        return 0.0
    if tau_months <= 1e-8 or max_months <= 1e-8:
        return 0.0
    if gap_months < 0 or gap_months > max_months:
        return 0.0
    return float(math.exp(-gap_months / max(tau_months, 1e-8)))


def detect_roi_cols(df: pd.DataFrame, prefix: str, availability_col: str, gap_col: str) -> List[str]:
    bad_suffixes = (
        "available", "match_gap_days", "history", "confidence", "gap_months", "memory_scale",
        "current", "effective", "source"
    )
    cols = []
    for c in df.columns:
        if not c.startswith(prefix):
            continue
        if c in {availability_col, gap_col}:
            continue
        lc = c.lower()
        if any(s in lc for s in bad_suffixes):
            continue
        if pd.api.types.is_numeric_dtype(df[c]) or pd.to_numeric(df[c], errors="coerce").notna().any():
            cols.append(c)
    return cols


def current_available(row: pd.Series, availability_col: str, roi_cols: Optional[List[str]] = None) -> int:
    if availability_col in row.index:
        return int(safe_float(row.get(availability_col), 0.0) == 1.0)
    if roi_cols:
        vals = [safe_float(row.get(c), np.nan) for c in roi_cols]
        return int(np.isfinite(vals).any())
    return 0


def annotate_effective_modality(
    pdf: pd.DataFrame,
    modality: str,
    availability_col: str,
    match_gap_col: str,
    time_col: str,
    delta_time_unit: str,
    tau_months: float,
    max_lookback_months: float,
    roi_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Annotate one patient's sorted dataframe for one image modality."""
    n = len(pdf)
    has_current = np.zeros(n, dtype=np.int8)
    has_history = np.zeros(n, dtype=np.int8)
    has_effective = np.zeros(n, dtype=np.int8)
    history_gap_months = np.full(n, np.nan, dtype=float)
    history_conf = np.zeros(n, dtype=float)
    effective_conf = np.zeros(n, dtype=float)
    source_pos = np.full(n, -1, dtype=int)

    rows = list(pdf.to_dict("records"))
    times = [safe_float(r.get(time_col), np.nan) for r in rows]

    for i, r in enumerate(rows):
        cur = current_available(pd.Series(r), availability_col, roi_cols)
        if cur == 1:
            has_current[i] = 1
            has_effective[i] = 1
            effective_conf[i] = 1.0
            history_gap_months[i] = 0.0
            source_pos[i] = i
            continue

        current_time = times[i]
        best_j = -1
        best_gap = np.inf
        for j in range(i - 1, -1, -1):
            prev = rows[j]
            if current_available(pd.Series(prev), availability_col, roi_cols) != 1:
                continue
            prev_time = times[j]
            if not np.isfinite(current_time) or not np.isfinite(prev_time):
                continue
            visit_gap_months = delta_to_months(current_time - prev_time, delta_time_unit)
            if not np.isfinite(visit_gap_months) or visit_gap_months < 0:
                continue
            prev_match_gap_days = safe_float(prev.get(match_gap_col), 0.0)
            if not np.isfinite(prev_match_gap_days):
                prev_match_gap_days = 0.0
            total_gap_months = visit_gap_months + max(0.0, prev_match_gap_days) / DAYS_PER_MONTH
            if total_gap_months <= max_lookback_months and total_gap_months < best_gap:
                best_gap = total_gap_months
                best_j = j

        if best_j >= 0:
            conf = exp_decay_confidence(best_gap, tau_months, max_lookback_months)
            if conf > 0.0:
                has_history[i] = 1
                has_effective[i] = 1
                history_gap_months[i] = best_gap
                history_conf[i] = conf
                effective_conf[i] = conf
                source_pos[i] = best_j

    out = pdf.copy()
    out[f"has_{modality}_current_audit"] = has_current
    out[f"has_{modality}_history_audit"] = has_history
    out[f"has_{modality}_effective_audit"] = has_effective
    out[f"{modality}_history_gap_months_audit"] = history_gap_months
    out[f"{modality}_history_confidence_audit"] = history_conf
    out[f"{modality}_effective_confidence_audit"] = effective_conf
    out[f"{modality}_history_source_pos_audit"] = source_pos
    return out


def sort_visits(df: pd.DataFrame, patient_col: str, time_col: str) -> pd.DataFrame:
    out = df.copy()
    out[time_col] = pd.to_numeric(out[time_col], errors="coerce")
    return out.sort_values([patient_col, time_col], kind="mergesort").reset_index(drop=False).rename(columns={"index": "original_row_index"})


def annotate_all_effective_images(df: pd.DataFrame, args) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    specs = {
        "mri": ("MRI_ROI_available", "MRI_ROI_match_gap_days", args.mri_memory_tau_months, args.mri_memory_max_months, "MRI_ROI_"),
        "fdg": ("FDG_ROI_available", "FDG_ROI_match_gap_days", args.fdg_memory_tau_months, args.fdg_memory_max_months, "FDG_ROI_"),
        "abeta": ("ABETA_ROI_available", "ABETA_ROI_match_gap_days", args.abeta_memory_tau_months, args.abeta_memory_max_months, "ABETA_ROI_"),
    }
    roi_cols = {}
    for m, (avail, gap, _, _, prefix) in specs.items():
        roi_cols[m] = detect_roi_cols(df, prefix, avail, gap)

    sorted_df = sort_visits(df, args.patient_col, args.time_col)
    parts = []
    for _, pdf in sorted_df.groupby(args.patient_col, sort=False):
        cur = pdf.copy()
        for m, (avail, gap, tau, max_months, _) in specs.items():
            cur = annotate_effective_modality(
                cur, m, avail, gap, args.time_col, args.delta_time_unit,
                tau, max_months, roi_cols=roi_cols[m]
            )
        parts.append(cur)
    annotated = pd.concat(parts, axis=0).sort_values("original_row_index").reset_index(drop=True)

    csf_cols = [c for c in ["CSF_ABETA42", "CSF_TAU", "CSF_PTAU", "csf_abeta42", "csf_tau", "csf_ptau"] if c in annotated.columns]
    if "has_csf" in annotated.columns:
        annotated["has_csf_audit"] = as_binary_series(annotated, "has_csf")
    elif csf_cols:
        annotated["has_csf_audit"] = annotated[csf_cols].apply(lambda r: int(pd.to_numeric(r, errors="coerce").notna().any()), axis=1)
    else:
        raise ValueError("Cannot detect CSF columns. Expected has_csf or CSF_ABETA42/CSF_TAU/CSF_PTAU.")

    annotated["n_current_images_audit"] = (
        annotated["has_mri_current_audit"] + annotated["has_fdg_current_audit"] + annotated["has_abeta_current_audit"]
    )
    annotated["n_effective_images_audit"] = (
        annotated["has_mri_effective_audit"] + annotated["has_fdg_effective_audit"] + annotated["has_abeta_effective_audit"]
    )
    annotated["has_any_current_image_audit"] = (annotated["n_current_images_audit"] > 0).astype(np.int8)
    annotated["has_any_effective_image_audit"] = (annotated["n_effective_images_audit"] > 0).astype(np.int8)
    annotated["has_all_current_images_audit"] = (annotated["n_current_images_audit"] == 3).astype(np.int8)
    annotated["has_all_effective_images_audit"] = (annotated["n_effective_images_audit"] == 3).astype(np.int8)
    return annotated, roi_cols


def build_anchor_and_sample_tables(annotated: pd.DataFrame, args) -> Tuple[pd.DataFrame, pd.DataFrame]:
    anchors = []
    samples = []
    for pid, pdf in annotated.sort_values([args.patient_col, args.time_col]).groupby(args.patient_col, sort=False):
        rows = list(pdf.to_dict("records"))
        n = len(rows)
        for i in range(n - 1):
            cur = rows[i]
            current_adas = safe_float(cur.get(args.adas_col), np.nan)
            if not np.isfinite(current_adas):
                continue
            hist_len = i + 1
            if hist_len < args.min_history:
                continue
            n_future_available = n - i - 1
            if n_future_available < args.min_future_targets:
                continue
            n_future_used = min(n_future_available, args.max_future_visits)

            anchor_id = f"{pid}__anchor_{i}"
            base = {
                "anchor_id": anchor_id,
                "patient_id": pid,
                "anchor_pos": i,
                "original_row_index": cur.get("original_row_index", np.nan),
                "visit_time": cur.get(args.time_col, np.nan),
                "history_len": hist_len,
                "n_future_available": n_future_available,
                "n_future_used_max": n_future_used,
                "has_csf": int(cur.get("has_csf_audit", 0)),
                "has_mri_current": int(cur.get("has_mri_current_audit", 0)),
                "has_fdg_current": int(cur.get("has_fdg_current_audit", 0)),
                "has_abeta_current": int(cur.get("has_abeta_current_audit", 0)),
                "has_mri_history": int(cur.get("has_mri_history_audit", 0)),
                "has_fdg_history": int(cur.get("has_fdg_history_audit", 0)),
                "has_abeta_history": int(cur.get("has_abeta_history_audit", 0)),
                "has_mri_effective": int(cur.get("has_mri_effective_audit", 0)),
                "has_fdg_effective": int(cur.get("has_fdg_effective_audit", 0)),
                "has_abeta_effective": int(cur.get("has_abeta_effective_audit", 0)),
                "mri_history_confidence": float(cur.get("mri_history_confidence_audit", 0.0)),
                "fdg_history_confidence": float(cur.get("fdg_history_confidence_audit", 0.0)),
                "abeta_history_confidence": float(cur.get("abeta_history_confidence_audit", 0.0)),
            }
            base["n_current_images"] = base["has_mri_current"] + base["has_fdg_current"] + base["has_abeta_current"]
            base["n_effective_images"] = base["has_mri_effective"] + base["has_fdg_effective"] + base["has_abeta_effective"]
            base["has_any_current_image"] = int(base["n_current_images"] > 0)
            base["has_any_effective_image"] = int(base["n_effective_images"] > 0)
            base["has_all_current_images"] = int(base["n_current_images"] == 3)
            base["has_all_effective_images"] = int(base["n_effective_images"] == 3)
            anchors.append(base)

            for step in range(1, n_future_used + 1):
                target_idx = i + step
                target = rows[target_idx]
                target_adas = safe_float(target.get(args.adas_col), np.nan)
                if not np.isfinite(target_adas):
                    continue
                cur_time = safe_float(cur.get(args.time_col), np.nan)
                tgt_time = safe_float(target.get(args.time_col), np.nan)
                horizon_months = delta_to_months(tgt_time - cur_time, args.delta_time_unit) if np.isfinite(cur_time) and np.isfinite(tgt_time) else np.nan
                rec = base.copy()
                rec.update({
                    "sample_key": f"{anchor_id}__future_{step}",
                    "future_step": step,
                    "target_pos": target_idx,
                    "target_time": tgt_time,
                    "horizon_months": horizon_months,
                })
                samples.append(rec)

    return pd.DataFrame(anchors), pd.DataFrame(samples)


def basic_counts(table: pd.DataFrame, level_name: str) -> Dict:
    out = {"level": level_name, "n": int(len(table))}
    if table.empty:
        return out
    if "patient_id" in table.columns:
        out["n_patients"] = int(table["patient_id"].nunique())
    for m in ["mri", "fdg", "abeta"]:
        cur = f"has_{m}_current"
        hist = f"has_{m}_history"
        eff = f"has_{m}_effective"
        if cur not in table.columns and f"has_{m}_current_audit" in table.columns:
            cur = f"has_{m}_current_audit"
            hist = f"has_{m}_history_audit"
            eff = f"has_{m}_effective_audit"
        n_cur = int(table[cur].sum()) if cur in table.columns else 0
        n_hist = int(table[hist].sum()) if hist in table.columns else 0
        n_eff = int(table[eff].sum()) if eff in table.columns else 0
        n_missing_current = int(len(table) - n_cur)
        n_still_missing = int(len(table) - n_eff)
        out[m] = {
            "current_observed": n_cur,
            "history_filled": n_hist,
            "effective_after_history": n_eff,
            "missing_current": n_missing_current,
            "still_missing_after_history": n_still_missing,
            "fill_rate_among_current_missing": float(n_hist / n_missing_current) if n_missing_current > 0 else None,
            "effective_rate": float(n_eff / len(table)) if len(table) > 0 else None,
        }
    return out


def csf_image_counts(table: pd.DataFrame, level_name: str) -> pd.DataFrame:
    if table.empty:
        return pd.DataFrame()
    def col(name):
        return name if name in table.columns else name + "_audit"

    has_csf = table[col("has_csf")].astype(bool)
    rows = []
    denom = int(has_csf.sum())

    queries = {
        "CSF": has_csf,
        "CSF + no current image": has_csf & (table[col("has_any_current_image")].eq(0)),
        "CSF + no effective image": has_csf & (table[col("has_any_effective_image")].eq(0)),
        "CSF + any current image": has_csf & (table[col("has_any_current_image")].eq(1)),
        "CSF + any effective image": has_csf & (table[col("has_any_effective_image")].eq(1)),
        "CSF + all current images": has_csf & (table[col("has_all_current_images")].eq(1)),
        "CSF + all effective images": has_csf & (table[col("has_all_effective_images")].eq(1)),
        "CSF + current MRI": has_csf & (table[col("has_mri_current")].eq(1)),
        "CSF + effective MRI": has_csf & (table[col("has_mri_effective")].eq(1)),
        "CSF + current FDG": has_csf & (table[col("has_fdg_current")].eq(1)),
        "CSF + effective FDG": has_csf & (table[col("has_fdg_effective")].eq(1)),
        "CSF + current Aβ": has_csf & (table[col("has_abeta_current")].eq(1)),
        "CSF + effective Aβ": has_csf & (table[col("has_abeta_effective")].eq(1)),
        "CSF + effective MRI + effective FDG": has_csf & table[col("has_mri_effective")].eq(1) & table[col("has_fdg_effective")].eq(1),
        "CSF + effective MRI + effective Aβ": has_csf & table[col("has_mri_effective")].eq(1) & table[col("has_abeta_effective")].eq(1),
        "CSF + effective FDG + effective Aβ": has_csf & table[col("has_fdg_effective")].eq(1) & table[col("has_abeta_effective")].eq(1),
    }
    for label, mask in queries.items():
        n = int(mask.sum())
        rec = {"level": level_name, "condition": label, "n": n, "pct_of_csf": float(n / denom) if denom > 0 else np.nan}
        if "patient_id" in table.columns:
            rec["n_patients"] = int(table.loc[mask, "patient_id"].nunique())
        rows.append(rec)
    return pd.DataFrame(rows)


def candidate_cohorts(anchors: pd.DataFrame, samples: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
    cohorts = {
        "A_csf_required": "has_csf == 1",
        "B_csf_any_effective_image": "has_csf == 1 and has_any_effective_image == 1",
        "C_csf_mri_effective": "has_csf == 1 and has_mri_effective == 1",
        "D_csf_mri_effective_plus_fdg_or_abeta": "has_csf == 1 and has_mri_effective == 1 and (has_fdg_effective == 1 or has_abeta_effective == 1)",
        "E_csf_at_least_two_effective_images": "has_csf == 1 and n_effective_images >= 2",
        "F_csf_all_effective_images": "has_csf == 1 and has_all_effective_images == 1",
        "G_csf_mri_current": "has_csf == 1 and has_mri_current == 1",
        "H_csf_mri_current_plus_fdg_or_abeta_effective": "has_csf == 1 and has_mri_current == 1 and (has_fdg_effective == 1 or has_abeta_effective == 1)",
    }
    summary = []
    anchor_out = {}
    sample_out = {}
    for name, expr in cohorts.items():
        a = anchors.query(expr).copy() if not anchors.empty else anchors.copy()
        anchor_ids = set(a["anchor_id"].tolist()) if "anchor_id" in a.columns else set()
        s = samples[samples["anchor_id"].isin(anchor_ids)].copy() if not samples.empty else samples.copy()
        anchor_out[name] = a
        sample_out[name] = s
        rec = {
            "cohort": name,
            "rule": expr,
            "n_anchors": int(len(a)),
            "n_anchor_patients": int(a["patient_id"].nunique()) if not a.empty else 0,
            "n_samples": int(len(s)),
            "n_sample_patients": int(s["patient_id"].nunique()) if not s.empty else 0,
        }
        if len(a) > 0:
            rec["mri_effective_rate"] = float(a["has_mri_effective"].mean())
            rec["fdg_effective_rate"] = float(a["has_fdg_effective"].mean())
            rec["abeta_effective_rate"] = float(a["has_abeta_effective"].mean())
            rec["mean_effective_image_count"] = float(a["n_effective_images"].mean())
        summary.append(rec)
    return pd.DataFrame(summary), anchor_out, sample_out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--patient_col", type=str, default="patient_id")
    p.add_argument("--time_col", type=str, default="delta_time")
    p.add_argument("--adas_col", type=str, default="ADAS-13")
    p.add_argument("--delta_time_unit", type=str, default="months", choices=["months", "days", "years"])
    p.add_argument("--min_history", type=int, default=2)
    p.add_argument("--max_future_visits", type=int, default=4)
    p.add_argument("--min_future_targets", type=int, default=1)
    p.add_argument("--mri_memory_tau_months", type=float, default=24.0)
    p.add_argument("--fdg_memory_tau_months", type=float, default=18.0)
    p.add_argument("--abeta_memory_tau_months", type=float, default=36.0)
    p.add_argument("--mri_memory_max_months", type=float, default=36.0)
    p.add_argument("--fdg_memory_max_months", type=float, default=24.0)
    p.add_argument("--abeta_memory_max_months", type=float, default=48.0)
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_path = Path(args.data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"data_path not found: {data_path}")

    if data_path.suffix.lower() in [".xlsx", ".xls"]:
        df = pd.read_excel(data_path)
    else:
        df = pd.read_csv(data_path)

    required = [args.patient_col, args.time_col, args.adas_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Available columns include: {list(df.columns)[:30]}")

    annotated, roi_cols = annotate_all_effective_images(df, args)
    anchors, samples = build_anchor_and_sample_tables(annotated, args)

    # Build visit-level columns compatible with count functions.
    visit_for_counts = annotated.rename(columns={
        "has_csf_audit": "has_csf",
        "has_mri_current_audit": "has_mri_current",
        "has_fdg_current_audit": "has_fdg_current",
        "has_abeta_current_audit": "has_abeta_current",
        "has_mri_history_audit": "has_mri_history",
        "has_fdg_history_audit": "has_fdg_history",
        "has_abeta_history_audit": "has_abeta_history",
        "has_mri_effective_audit": "has_mri_effective",
        "has_fdg_effective_audit": "has_fdg_effective",
        "has_abeta_effective_audit": "has_abeta_effective",
        "n_current_images_audit": "n_current_images",
        "n_effective_images_audit": "n_effective_images",
        "has_any_current_image_audit": "has_any_current_image",
        "has_any_effective_image_audit": "has_any_effective_image",
        "has_all_current_images_audit": "has_all_current_images",
        "has_all_effective_images_audit": "has_all_effective_images",
    })

    count_report = {
        "config": vars(args),
        "roi_cols_detected": roi_cols,
        "visit_level": basic_counts(visit_for_counts, "visit"),
        "anchor_level": basic_counts(anchors, "anchor"),
        "sample_level": basic_counts(samples, "sample"),
        "interpretation_note": (
            "sample_level is closest to the flattened rows used by Task-C training; "
            "anchor_level is better for cohort design; visit_level describes the raw master table."
        ),
    }
    with open(out_dir / "missingness_report.json", "w", encoding="utf-8") as f:
        json.dump(count_report, f, ensure_ascii=False, indent=2)

    combo_df = pd.concat([
        csf_image_counts(visit_for_counts, "visit"),
        csf_image_counts(anchors, "anchor"),
        csf_image_counts(samples, "sample"),
    ], ignore_index=True)
    combo_df.to_csv(out_dir / "csf_image_combination_counts.csv", index=False, encoding="utf-8-sig")

    modality_summary = pd.DataFrame([
        {"level": "visit", **{f"{m}_{k}": v for m, d in count_report["visit_level"].items() if isinstance(d, dict) for k, v in d.items()}},
        {"level": "anchor", **{f"{m}_{k}": v for m, d in count_report["anchor_level"].items() if isinstance(d, dict) for k, v in d.items()}},
        {"level": "sample", **{f"{m}_{k}": v for m, d in count_report["sample_level"].items() if isinstance(d, dict) for k, v in d.items()}},
    ])
    modality_summary.to_csv(out_dir / "image_history_fill_counts.csv", index=False, encoding="utf-8-sig")

    cohort_summary, anchor_cohorts, sample_cohorts = candidate_cohorts(anchors, samples)
    cohort_summary.to_csv(out_dir / "candidate_cohorts_summary.csv", index=False, encoding="utf-8-sig")

    annotated.to_csv(out_dir / "master_table_with_audit_effective_flags.csv", index=False, encoding="utf-8-sig")
    anchors.to_csv(out_dir / "eligible_anchors_all.csv", index=False, encoding="utf-8-sig")
    samples.to_csv(out_dir / "eligible_samples_all.csv", index=False, encoding="utf-8-sig")

    cohort_dir = out_dir / "candidate_cohorts"
    cohort_dir.mkdir(exist_ok=True)
    for name, a in anchor_cohorts.items():
        a.to_csv(cohort_dir / f"{name}_anchors.csv", index=False, encoding="utf-8-sig")
        sample_cohorts[name].to_csv(cohort_dir / f"{name}_samples.csv", index=False, encoding="utf-8-sig")

    # Console summary for quick reading.
    print("\n=== Image historical fill counts ===")
    print(modality_summary.to_string(index=False))
    print("\n=== CSF / image combination counts ===")
    print(combo_df.to_string(index=False))
    print("\n=== Candidate cohorts ===")
    print(cohort_summary.to_string(index=False))
    print(f"\nSaved outputs to: {out_dir}")


if __name__ == "__main__":
    main()
