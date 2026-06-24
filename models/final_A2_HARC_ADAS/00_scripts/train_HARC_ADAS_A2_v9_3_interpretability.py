#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
HARC-ADAS A2 / v9.3 clean final training script.

Final model definition:
    - Full-data ADAS-only GRU-D backbone.
    - CSF-required residual-correction cohort.
    - ROI-derived MRI / FDG / Aβ imaging features are retained.
    - ROI-tokenized Transformer adapter is DISABLED by default.
    - Modality-specific gated residual correction, shortcut adapters, historical image memory,
      and horizon-aware short-horizon protection are retained.

This file is intentionally independent from the older v9.2 Full model.
Use --use_transformer_adapter only for an add-on comparison variant; it is not the default final model.
"""

import os
import json
import math
import random
import argparse
import copy
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - tqdm is optional at runtime
    def tqdm(iterable=None, **kwargs):
        return iterable if iterable is not None else []


# ============================================================
# Utilities
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def safe_float(x, default=np.nan):
    try:
        if pd.isna(x):
            return default
        return float(x)
    except Exception:
        return default


def to_serializable(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    return obj


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, loss_value: float = np.nan) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mae = float(np.mean(np.abs(y_true - y_pred))) if len(y_true) > 0 else np.nan
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2))) if len(y_true) > 0 else np.nan
    ss_res = float(np.sum((y_true - y_pred) ** 2)) if len(y_true) > 0 else np.nan
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2)) if len(y_true) > 0 else np.nan
    r2 = float(1.0 - ss_res / ss_tot) if len(y_true) > 0 and ss_tot > 0 else np.nan
    return {
        "loss": float(loss_value) if not np.isnan(loss_value) else np.nan,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
    }


# ============================================================
# Trend horizon helpers (Task C-v5.2)
# ============================================================

HORIZON_BIN_LABELS = ["~12m", "~24m", "~36m", "~48m", ">54m"]
HORIZON_BIN_EDGES_MONTHS = [0.0, 18.0, 30.0, 42.0, 54.0, float("inf")]


def horizon_months_to_years(horizon_months: float, delta_time_unit: str = "months") -> float:
    """Convert dataset delta_time difference to years. ADNI master table uses months by default."""
    h = safe_float(horizon_months, 0.0)
    if delta_time_unit == "days":
        return h / 365.25
    if delta_time_unit == "years":
        return h
    return h / 12.0


def assign_horizon_bin_months(horizon_months: float) -> Tuple[str, int]:
    h = safe_float(horizon_months, np.nan)
    if not np.isfinite(h):
        return "unknown", -1
    for idx, (left, right) in enumerate(zip(HORIZON_BIN_EDGES_MONTHS[:-1], HORIZON_BIN_EDGES_MONTHS[1:])):
        if h > left and h <= right:
            return HORIZON_BIN_LABELS[idx], idx
    if h == 0:
        return HORIZON_BIN_LABELS[0], 0
    return HORIZON_BIN_LABELS[-1], len(HORIZON_BIN_LABELS) - 1


def safe_divide(numer: float, denom: float, default: float = 0.0) -> float:
    if not np.isfinite(numer) or not np.isfinite(denom) or abs(denom) < 1e-6:
        return default
    return float(numer / denom)


def load_main_table(data_path: str, sheet_name: Optional[str] = None) -> pd.DataFrame:
    ext = os.path.splitext(data_path)[1].lower()
    if ext == '.csv':
        return pd.read_csv(data_path)
    if ext in ['.xlsx', '.xls']:
        if sheet_name is None:
            return pd.read_excel(data_path)
        return pd.read_excel(data_path, sheet_name=sheet_name)
    raise ValueError(f'Unsupported data file format: {data_path}')


# ============================================================
# Data + features for Task A backbone (ADAS-only)
# ============================================================

def normalize_gender_column(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    mapping = {
        "male": 1.0,
        "m": 1.0,
        "1": 1.0,
        "female": 0.0,
        "f": 0.0,
        "0": 0.0,
    }
    out = []
    for v in series.astype(str):
        key = v.strip().lower()
        out.append(mapping.get(key, np.nan))
    return pd.Series(out, index=series.index, dtype=float)


@dataclass
class FeatureSpec:
    feature_names: List[str]
    empirical_mean: np.ndarray
    empirical_std: np.ndarray
    adas_index: int
    scalar_cols: List[str]


def get_backbone_feature_columns(df: pd.DataFrame) -> Dict[str, List[str]]:
    scalar_cols = ["ADAS-13"]
    missing = [c for c in scalar_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns for backbone: {missing}")
    return {"scalar": scalar_cols}


def split_patients_by_id(patient_ids: List[str], train_ratio: float, val_ratio: float, seed: int) -> Tuple[set, set, set]:
    ids = list(patient_ids)
    rng = random.Random(seed)
    rng.shuffle(ids)

    n = len(ids)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    if n_train < 1:
        n_train = 1
    if n_val < 1:
        n_val = 1
    n_test = n - n_train - n_val
    if n_test <= 0:
        n_test = 1
        n_train = max(1, n_train - 1)

    train_ids = set(ids[:n_train])
    val_ids = set(ids[n_train:n_train + n_val])
    test_ids = set(ids[n_train + n_val:])
    return train_ids, val_ids, test_ids



def save_patient_split_json(path: str, train_ids: set, val_ids: set, test_ids: set, split_seed: int, train_ratio: float, val_ratio: float) -> None:
    """Save a fixed patient-level split for repeatable multi-training-seed experiments."""
    ensure_dir(os.path.dirname(path) or '.')
    payload = {
        'split_seed': int(split_seed),
        'train_ratio': float(train_ratio),
        'val_ratio': float(val_ratio),
        'train_patients': sorted([str(x) for x in train_ids]),
        'val_patients': sorted([str(x) for x in val_ids]),
        'test_patients': sorted([str(x) for x in test_ids]),
    }
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_patient_split_json(path: str, valid_patient_ids: List[str]) -> Tuple[set, set, set, Dict]:
    """Load a saved patient-level split and validate it against the current table."""
    with open(path, 'r', encoding='utf-8') as f:
        payload = json.load(f)
    valid_set = set(str(x) for x in valid_patient_ids)
    train_ids = set(str(x) for x in payload.get('train_patients', []))
    val_ids = set(str(x) for x in payload.get('val_patients', []))
    test_ids = set(str(x) for x in payload.get('test_patients', []))
    missing = (train_ids | val_ids | test_ids) - valid_set
    if missing:
        preview = sorted(list(missing))[:10]
        raise ValueError(f'Saved split contains patient IDs not present in current data: {preview}')
    if (train_ids & val_ids) or (train_ids & test_ids) or (val_ids & test_ids):
        raise ValueError('Saved split has overlapping patient IDs across train/val/test.')
    if len(train_ids) == 0 or len(val_ids) == 0 or len(test_ids) == 0:
        raise ValueError(f'Saved split has an empty split: train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}')
    return train_ids, val_ids, test_ids, payload


def fit_normalization_stats(df: pd.DataFrame, train_ids: set, feature_cols: Dict[str, List[str]]) -> FeatureSpec:
    scalar_cols = feature_cols["scalar"]
    feature_names = scalar_cols[:]
    train_df = df[df["patient_id"].isin(train_ids)].copy()

    means, stds = [], []
    for col in feature_names:
        vals = pd.to_numeric(train_df[col], errors="coerce").astype(float)
        mean = float(vals.mean()) if vals.notna().any() else 0.0
        std = float(vals.std(ddof=0)) if vals.notna().any() else 1.0
        if not np.isfinite(std) or std < 1e-6:
            std = 1.0
        means.append(mean)
        stds.append(std)

    return FeatureSpec(
        feature_names=feature_names,
        empirical_mean=np.asarray(means, dtype=np.float32),
        empirical_std=np.asarray(stds, dtype=np.float32),
        adas_index=feature_names.index("ADAS-13"),
        scalar_cols=scalar_cols,
    )


def sort_patient_visits(patient_df: pd.DataFrame) -> pd.DataFrame:
    out = patient_df.copy()
    out["__delta_num__"] = pd.to_numeric(out["delta_time"], errors="coerce")
    if "visit_time" in out.columns:
        out["__visit_ord__"] = pd.to_datetime(out["visit_time"], errors="coerce")
    else:
        out["__visit_ord__"] = pd.NaT
    out = out.sort_values(["__delta_num__", "__visit_ord__"], kind="mergesort")
    return out.drop(columns=["__delta_num__", "__visit_ord__"])


def build_visit_feature_vector(row: pd.Series, spec: FeatureSpec) -> Tuple[np.ndarray, np.ndarray]:
    x = np.zeros(len(spec.feature_names), dtype=np.float32)
    m = np.zeros(len(spec.feature_names), dtype=np.float32)
    idx = 0
    for col in spec.scalar_cols:
        val = pd.to_numeric(row.get(col), errors="coerce")
        if pd.notna(val):
            x[idx] = (float(val) - spec.empirical_mean[idx]) / spec.empirical_std[idx]
            m[idx] = 1.0
        idx += 1
    return x, m


def build_delta_matrix(m_seq: np.ndarray, times: np.ndarray) -> np.ndarray:
    T, F = m_seq.shape
    d = np.zeros((T, F), dtype=np.float32)
    if T <= 1:
        return d

    time_since = np.zeros(F, dtype=np.float32)
    prev_time = float(times[0])
    for t in range(1, T):
        curr_time = float(times[t])
        dt = max(0.0, curr_time - prev_time)
        time_since += dt
        observed_now = m_seq[t] > 0.5
        time_since[observed_now] = 0.0
        d[t] = time_since
        prev_time = curr_time
    return d


def build_step_dt(times: np.ndarray) -> np.ndarray:
    times = np.asarray(times, dtype=np.float32)
    if len(times) == 0:
        return np.zeros((0,), dtype=np.float32)
    out = np.zeros_like(times, dtype=np.float32)
    if len(times) > 1:
        out[1:] = np.maximum(0.0, times[1:] - times[:-1])
    return out


LOWDIM_MRI_DEFAULT_COLS = [
    'MRI_ROI_hippocampus__volume_ratio_to_brain',
    'MRI_ROI_amygdala__volume_ratio_to_brain',
    'MRI_ROI_parahippocampal__volume_ratio_to_brain',
    'MRI_ROI_fusiform__volume_ratio_to_brain',
    'MRI_ROI_medial_temporal_composite__volume_ratio_to_brain',
    'MRI_ROI_lateral_temporal_composite__volume_ratio_to_brain',
    'MRI_ROI_parietal_composite__volume_ratio_to_brain',
    'MRI_ROI_frontal_composite__volume_ratio_to_brain',
]

LOWDIM_FDG_DEFAULT_COLS = [
    'FDG_ROI_posterior_cingulate__mean',
    'FDG_ROI_precuneus__mean',
    'FDG_ROI_angular__mean',
    'FDG_ROI_inferior_parietal__mean',
    'FDG_ROI_middle_temporal__mean',
    'FDG_ROI_inferior_temporal__mean',
    'FDG_ROI_parietal_composite__mean',
    'FDG_ROI_fdg_ad_meta_roi__mean',
]

LOWDIM_ABETA_DEFAULT_COLS = [
    'ABETA_ROI_amyloid_cortical_composite__mean',
    'ABETA_ROI_posterior_cingulate__mean',
    'ABETA_ROI_precuneus__mean',
    'ABETA_ROI_angular__mean',
    'ABETA_ROI_middle_temporal__mean',
    'ABETA_ROI_inferior_temporal__mean',
    'ABETA_ROI_parietal_composite__mean',
    'ABETA_ROI_frontal_composite__mean',
]


def parse_optional_col_list(text: Optional[str]) -> Optional[List[str]]:
    if text is None:
        return None
    s = str(text).strip()
    if s == '':
        return None
    return [x.strip() for x in s.split(',') if x.strip()]


def resolve_lowdim_roi_feature_cols(df: pd.DataFrame, requested_cols: List[str], modality_name: str) -> List[str]:
    available = [c for c in requested_cols if c in df.columns]
    missing = [c for c in requested_cols if c not in df.columns]
    if len(missing) > 0:
        print(f'[Warn] {modality_name} ROI columns missing and will be skipped: {missing}')
    if len(available) == 0:
        raise KeyError(f'No usable low-dimensional ROI columns found for {modality_name}.')
    return available


def extract_modality_vector(row: Dict, cols: List[str], available: bool) -> np.ndarray:
    if len(cols) == 0:
        return np.zeros((0,), dtype=np.float32)
    arr = np.zeros((len(cols),), dtype=np.float32)
    if not available:
        return arr
    for i, c in enumerate(cols):
        arr[i] = safe_float(row.get(c), 0.0)
    arr[np.isnan(arr)] = 0.0
    return arr


def delta_time_to_months(delta: float, delta_time_unit: str = "months") -> float:
    if not np.isfinite(delta):
        return np.nan
    if delta_time_unit == "months":
        return float(delta)
    if delta_time_unit == "years":
        return float(delta) * 12.0
    if delta_time_unit == "days":
        return float(delta) / 30.4375
    return float(delta)


def months_to_days(months: float) -> float:
    if not np.isfinite(months):
        return np.nan
    return float(months) * 30.4375


def exp_decay_confidence(gap_months: float, tau_months: float, max_months: float) -> float:
    if not np.isfinite(gap_months) or tau_months <= 1e-6 or max_months <= 1e-6:
        return 0.0
    if gap_months < 0 or gap_months > max_months:
        return 0.0
    return float(np.exp(-gap_months / max(tau_months, 1e-6)))


def get_effective_image_modality(
    rows: List[Dict],
    anchor_idx: int,
    current_time: float,
    cols: List[str],
    availability_col: str,
    match_gap_col: str,
    delta_time_unit: str,
    use_history_memory: bool,
    tau_months: float,
    max_lookback_months: float,
) -> Dict:
    """Return current image ROI if available; otherwise nearest past ROI as time-decayed weak evidence.

    Historical memory is past-only and image-only. It is never used for CSF. The returned
    `has_effective` flag indicates whether the model may use the token. The `has_current`
    and `has_history` flags distinguish true current evidence from weak historical memory.
    """
    current = rows[anchor_idx]
    has_current = int(safe_float(current.get(availability_col), 0.0) == 1.0)
    if has_current == 1:
        gap_days = safe_float(current.get(match_gap_col), 0.0)
        if not np.isfinite(gap_days):
            gap_days = 0.0
        return {
            'has_effective': 1,
            'has_current': 1,
            'has_history': 0,
            'history_gap_months': 0.0,
            'history_confidence': 0.0,
            'effective_confidence': 1.0,
            'effective_gap_days': float(max(0.0, gap_days)),
            'source_index': anchor_idx,
            'vector': extract_modality_vector(current, cols, True),
        }

    if not use_history_memory:
        return {
            'has_effective': 0, 'has_current': 0, 'has_history': 0,
            'history_gap_months': np.nan, 'history_confidence': 0.0,
            'effective_confidence': 0.0, 'effective_gap_days': np.nan,
            'source_index': -1, 'vector': extract_modality_vector(current, cols, False),
        }

    best = None
    best_gap_months = np.inf
    for j in range(anchor_idx - 1, -1, -1):
        prev = rows[j]
        if int(safe_float(prev.get(availability_col), 0.0) == 1.0) != 1:
            continue
        prev_time = safe_float(prev.get('delta_time'), np.nan)
        if not np.isfinite(prev_time):
            continue
        visit_gap_months = delta_time_to_months(current_time - prev_time, delta_time_unit=delta_time_unit)
        if not np.isfinite(visit_gap_months) or visit_gap_months < 0:
            continue
        prev_match_gap_days = safe_float(prev.get(match_gap_col), 0.0)
        if not np.isfinite(prev_match_gap_days):
            prev_match_gap_days = 0.0
        total_gap_months = visit_gap_months + max(0.0, prev_match_gap_days) / 30.4375
        if total_gap_months <= max_lookback_months and total_gap_months < best_gap_months:
            best = prev
            best_gap_months = total_gap_months
        # rows are sorted, so the first valid previous is the nearest in visit time; keep loop robust anyway

    if best is None:
        return {
            'has_effective': 0, 'has_current': 0, 'has_history': 0,
            'history_gap_months': np.nan, 'history_confidence': 0.0,
            'effective_confidence': 0.0, 'effective_gap_days': np.nan,
            'source_index': -1, 'vector': extract_modality_vector(current, cols, False),
        }

    conf = exp_decay_confidence(best_gap_months, tau_months=tau_months, max_months=max_lookback_months)
    if conf <= 0.0:
        return {
            'has_effective': 0, 'has_current': 0, 'has_history': 0,
            'history_gap_months': np.nan, 'history_confidence': 0.0,
            'effective_confidence': 0.0, 'effective_gap_days': np.nan,
            'source_index': -1, 'vector': extract_modality_vector(current, cols, False),
        }

    return {
        'has_effective': 1,
        'has_current': 0,
        'has_history': 1,
        'history_gap_months': float(best_gap_months),
        'history_confidence': float(conf),
        'effective_confidence': float(conf),
        'effective_gap_days': float(months_to_days(best_gap_months)),
        'source_index': -1,
        'vector': extract_modality_vector(best, cols, True),
    }


def make_samples(
    df: pd.DataFrame,
    patient_ids: set,
    spec: FeatureSpec,
    mri_cols: List[str],
    fdg_cols: List[str],
    abeta_cols: List[str],
    min_history: int = 2,
    max_future_visits: int = 4,
    min_future_targets: int = 1,
    delta_time_unit: str = "months",
    use_image_history_memory: bool = True,
    mri_memory_tau_months: float = 24.0,
    fdg_memory_tau_months: float = 18.0,
    abeta_memory_tau_months: float = 36.0,
    mri_memory_max_months: float = 36.0,
    fdg_memory_max_months: float = 24.0,
    abeta_memory_max_months: float = 48.0,
) -> List[Dict]:
    """Build flattened multi-horizon trend samples.

    Each anchor visit with at least `min_history` observed ADAS history contributes up to
    `max_future_visits` scalar target rows: future_step=1..K. This preserves the v4.1
    scalar residual-correction pipeline while allowing 12/24/36/48-month trajectory
    evaluation at the anchor level.
    """
    samples = []
    subset = df[df["patient_id"].isin(patient_ids)]
    for pid, pdf in subset.groupby("patient_id"):
        pdf = sort_patient_visits(pdf)
        rows = list(pdf.to_dict("records"))
        if len(rows) < (min_history + min_future_targets):
            continue

        seq_x, seq_m, seq_time = [], [], []
        adas_values = []
        for row in rows:
            row_s = pd.Series(row)
            x, m = build_visit_feature_vector(row_s, spec)
            seq_x.append(x)
            seq_m.append(m)
            seq_time.append(safe_float(row_s.get("delta_time"), 0.0))
            adas_values.append(safe_float(row_s.get("ADAS-13"), np.nan))

        seq_x = np.asarray(seq_x, dtype=np.float32)
        seq_m = np.asarray(seq_m, dtype=np.float32)
        seq_time = np.asarray(seq_time, dtype=np.float32)
        seq_d = build_delta_matrix(seq_m, seq_time)
        seq_step_dt = build_step_dt(seq_time)
        adas_values = np.asarray(adas_values, dtype=np.float32)

        for i in range(len(rows) - 1):
            current = rows[i]
            current_adas = safe_float(current.get("ADAS-13"), np.nan)
            if np.isnan(current_adas):
                continue
            hist_len = i + 1
            if hist_len < min_history:
                continue

            n_future_available = len(rows) - i - 1
            if n_future_available < min_future_targets:
                continue
            n_future_used = min(n_future_available, max_future_visits)

            current_time = safe_float(current.get("delta_time"), 0.0)
            hist_adas = adas_values[:hist_len]
            hist_mean = float(np.nanmean(hist_adas)) if np.isfinite(hist_adas).any() else np.nan
            hist_std = float(np.nanstd(hist_adas)) if np.isfinite(hist_adas).any() else np.nan
            if hist_len >= 2 and np.isfinite(hist_adas[hist_len - 2]):
                adas_slope_last = float(hist_adas[hist_len - 1] - hist_adas[hist_len - 2])
                prev_time = safe_float(rows[i - 1].get("delta_time"), current_time) if i >= 1 else current_time
                dt_last = max(0.0, current_time - prev_time)
                dt_last_years = horizon_months_to_years(dt_last, delta_time_unit=delta_time_unit)
                adas_slope_last_annualized = safe_divide(adas_slope_last, dt_last_years, default=0.0)
            else:
                adas_slope_last = 0.0
                adas_slope_last_annualized = 0.0

            csf_abeta42 = safe_float(current.get("CSF_ABETA42"), np.nan)
            csf_tau = safe_float(current.get("CSF_TAU"), np.nan)
            csf_ptau = safe_float(current.get("CSF_PTAU"), np.nan)
            age = safe_float(current.get("AGE"), np.nan)
            gender = safe_float(current.get("PTGENDER"), np.nan)
            education = safe_float(current.get("PTEDUCAT"), np.nan)

            has_csf = int(np.isfinite(csf_abeta42) or np.isfinite(csf_tau) or np.isfinite(csf_ptau))

            # Task-C v5.2: image-only time-decayed historical modality memory.
            # CSF is intentionally kept current-only. For MRI/FDG/Aβ-PET, if the
            # current anchor does not have the modality, the nearest past observation
            # from the same patient can be used as weak evidence with explicit gap and
            # decay confidence.
            mri_eff = get_effective_image_modality(
                rows, i, current_time, mri_cols,
                availability_col="MRI_ROI_available", match_gap_col="MRI_ROI_match_gap_days",
                delta_time_unit=delta_time_unit, use_history_memory=use_image_history_memory,
                tau_months=mri_memory_tau_months, max_lookback_months=mri_memory_max_months,
            )
            fdg_eff = get_effective_image_modality(
                rows, i, current_time, fdg_cols,
                availability_col="FDG_ROI_available", match_gap_col="FDG_ROI_match_gap_days",
                delta_time_unit=delta_time_unit, use_history_memory=use_image_history_memory,
                tau_months=fdg_memory_tau_months, max_lookback_months=fdg_memory_max_months,
            )
            abeta_eff = get_effective_image_modality(
                rows, i, current_time, abeta_cols,
                availability_col="ABETA_ROI_available", match_gap_col="ABETA_ROI_match_gap_days",
                delta_time_unit=delta_time_unit, use_history_memory=use_image_history_memory,
                tau_months=abeta_memory_tau_months, max_lookback_months=abeta_memory_max_months,
            )

            has_mri = int(mri_eff['has_effective'])
            has_fdg = int(fdg_eff['has_effective'])
            has_abeta = int(abeta_eff['has_effective'])
            has_any_image = int(has_mri or has_fdg or has_abeta)
            has_any_extra = int(has_csf or has_any_image)

            anchor_key = f"{pid}__anchor_{i}"
            for future_step in range(1, n_future_used + 1):
                target_idx = i + future_step
                target = rows[target_idx]
                target_adas = safe_float(target.get("ADAS-13"), np.nan)
                if np.isnan(target_adas):
                    continue

                target_time = safe_float(target.get("delta_time"), current_time)
                horizon = max(0.0, target_time - current_time)  # months by default for this ADNI table
                horizon_years = horizon_months_to_years(horizon, delta_time_unit=delta_time_unit)
                horizon_bin, horizon_bin_id = assign_horizon_bin_months(horizon if delta_time_unit == "months" else horizon * 12.0 if delta_time_unit == "years" else horizon / 30.4375)
                true_delta_from_current = float(target_adas - current_adas)
                true_annualized_slope = safe_divide(true_delta_from_current, horizon_years, default=0.0)

                sample_key = f"{pid}__anchor_{i}__future_{future_step}"
                samples.append({
                    "sample_key": sample_key,
                    "anchor_key": anchor_key,
                    "patient_id": pid,
                    "x": seq_x[:hist_len].copy(),
                    "m": seq_m[:hist_len].copy(),
                    "d": seq_d[:hist_len].copy(),
                    "step_dt": seq_step_dt[:hist_len].copy(),
                    "length": hist_len,
                    "horizon": float(horizon),
                    "horizon_months": float(horizon if delta_time_unit == "months" else horizon * 12.0 if delta_time_unit == "years" else horizon / 30.4375),
                    "horizon_years": float(horizon_years),
                    "horizon_bin": horizon_bin,
                    "horizon_bin_id": int(horizon_bin_id),
                    "future_step": int(future_step),
                    "target_index": int(target_idx),
                    "n_future_available_from_anchor": int(n_future_available),
                    "n_future_used_from_anchor": int(n_future_used),
                    "y": float(target_adas),
                    "current_adas": float(current_adas),
                    "current_visit_time": current.get("visit_time", None),
                    "target_visit_time": target.get("visit_time", None),
                    "history_len": hist_len,
                    "history_adas_mean": hist_mean,
                    "history_adas_std": hist_std,
                    "history_adas_slope_last": adas_slope_last,
                    "history_adas_slope_last_annualized": adas_slope_last_annualized,
                    "current_delta_time": current_time,
                    "target_delta_time": target_time,
                    "true_delta_from_current": true_delta_from_current,
                    "true_annualized_slope": true_annualized_slope,
                    "csf_abeta42": csf_abeta42,
                    "csf_tau": csf_tau,
                    "csf_ptau": csf_ptau,
                    "age": age,
                    "gender": gender,
                    "education": education,
                    "has_csf": has_csf,
                    "has_mri": has_mri,
                    "has_fdg": has_fdg,
                    "has_abeta": has_abeta,
                    "has_any_image": has_any_image,
                    "has_any_extra": has_any_extra,
                    "has_csf_only": int(has_csf and not has_any_image),
                    "has_image_only": int(has_any_image and not has_csf),
                    "has_csf_and_image": int(has_csf and has_any_image),
                    "n_extra_modalities": int(has_csf + has_mri + has_fdg + has_abeta),
                    "has_mri_current": int(mri_eff['has_current']),
                    "has_fdg_current": int(fdg_eff['has_current']),
                    "has_abeta_current": int(abeta_eff['has_current']),
                    "has_mri_history": int(mri_eff['has_history']),
                    "has_fdg_history": int(fdg_eff['has_history']),
                    "has_abeta_history": int(abeta_eff['has_history']),
                    "mri_history_gap_months": float(mri_eff['history_gap_months']) if np.isfinite(mri_eff['history_gap_months']) else np.nan,
                    "fdg_history_gap_months": float(fdg_eff['history_gap_months']) if np.isfinite(fdg_eff['history_gap_months']) else np.nan,
                    "abeta_history_gap_months": float(abeta_eff['history_gap_months']) if np.isfinite(abeta_eff['history_gap_months']) else np.nan,
                    "mri_history_confidence": float(mri_eff['history_confidence']),
                    "fdg_history_confidence": float(fdg_eff['history_confidence']),
                    "abeta_history_confidence": float(abeta_eff['history_confidence']),
                    "mri_effective_confidence": float(mri_eff['effective_confidence']),
                    "fdg_effective_confidence": float(fdg_eff['effective_confidence']),
                    "abeta_effective_confidence": float(abeta_eff['effective_confidence']),
                    "mri_match_gap_days": float(mri_eff['effective_gap_days']) if np.isfinite(mri_eff['effective_gap_days']) else np.nan,
                    "fdg_match_gap_days": float(fdg_eff['effective_gap_days']) if np.isfinite(fdg_eff['effective_gap_days']) else np.nan,
                    "abeta_match_gap_days": float(abeta_eff['effective_gap_days']) if np.isfinite(abeta_eff['effective_gap_days']) else np.nan,
                    "mri_emb": np.asarray(mri_eff['vector'], dtype=np.float32),
                    "fdg_emb": np.asarray(fdg_eff['vector'], dtype=np.float32),
                    "abeta_emb": np.asarray(abeta_eff['vector'], dtype=np.float32),
                })
    return samples


# ============================================================
# v9.3 cohort filtering / modality usage audit
# ============================================================

V92_COHORT_FILTER_CHOICES = [
    'none',
    'csf_required',
    'csf_any_effective_image',
]

V92_COHORT_RULE_TEXT = {
    'none': 'no cohort filter; use all Task-C eligible samples',
    'csf_required': 'has_csf == 1',
    'csf_any_effective_image': 'has_csf == 1 and has_any_effective_image == 1',
}


def filter_samples_by_cohort(samples: List[Dict], cohort_filter: str = 'csf_required') -> List[Dict]:
    """Filter flattened Task-C samples without modifying the source table.

    In the sample dictionaries, has_mri/has_fdg/has_abeta already mean effective image
    availability after applying the current-or-history image evidence policy.
    Therefore has_any_image is equivalent to has_any_effective_image.
    """
    if cohort_filter == 'none':
        return list(samples)
    if cohort_filter == 'csf_required':
        return [s for s in samples if int(s.get('has_csf', 0)) == 1]
    if cohort_filter == 'csf_any_effective_image':
        return [
            s for s in samples
            if int(s.get('has_csf', 0)) == 1 and int(s.get('has_any_image', 0)) == 1
        ]
    raise ValueError(f'Unknown cohort_filter: {cohort_filter}. Choices: {V92_COHORT_FILTER_CHOICES}')


def _sample_flag_count(samples: List[Dict], key: str) -> int:
    return int(sum(int(s.get(key, 0)) for s in samples))


def _unique_count(samples: List[Dict], key: str) -> int:
    vals = [s.get(key, None) for s in samples if s.get(key, None) is not None]
    return int(len(set(vals)))


def summarize_modality_usage(samples: List[Dict], split_name: str, cohort_filter: str, before_filter_count: Optional[int] = None) -> Dict:
    n = int(len(samples))
    n_anchors = _unique_count(samples, 'anchor_key')
    n_patients = _unique_count(samples, 'patient_id')
    denom = max(n, 1)
    n_mri = _sample_flag_count(samples, 'has_mri')
    n_fdg = _sample_flag_count(samples, 'has_fdg')
    n_abeta = _sample_flag_count(samples, 'has_abeta')
    n_csf = _sample_flag_count(samples, 'has_csf')
    n_any_img = _sample_flag_count(samples, 'has_any_image')
    n_csf_img = _sample_flag_count(samples, 'has_csf_and_image')
    effective_image_counts = [
        int(s.get('has_mri', 0)) + int(s.get('has_fdg', 0)) + int(s.get('has_abeta', 0))
        for s in samples
    ]
    return {
        'split': split_name,
        'cohort_filter': cohort_filter,
        'cohort_rule': V92_COHORT_RULE_TEXT.get(cohort_filter, cohort_filter),
        'n_samples_before_filter': int(before_filter_count) if before_filter_count is not None else n,
        'n_samples': n,
        'n_anchors': n_anchors,
        'n_patients': n_patients,
        'samples_has_csf': n_csf,
        'samples_has_any_effective_image': n_any_img,
        'samples_has_csf_and_any_effective_image': n_csf_img,
        'samples_mri_effective': n_mri,
        'samples_fdg_effective': n_fdg,
        'samples_abeta_effective': n_abeta,
        'samples_mri_current': _sample_flag_count(samples, 'has_mri_current'),
        'samples_fdg_current': _sample_flag_count(samples, 'has_fdg_current'),
        'samples_abeta_current': _sample_flag_count(samples, 'has_abeta_current'),
        'samples_mri_history': _sample_flag_count(samples, 'has_mri_history'),
        'samples_fdg_history': _sample_flag_count(samples, 'has_fdg_history'),
        'samples_abeta_history': _sample_flag_count(samples, 'has_abeta_history'),
        'mri_effective_rate': float(n_mri / denom),
        'fdg_effective_rate': float(n_fdg / denom),
        'abeta_effective_rate': float(n_abeta / denom),
        'any_effective_image_rate': float(n_any_img / denom),
        'csf_rate': float(n_csf / denom),
        'mean_effective_image_count': float(np.mean(effective_image_counts)) if effective_image_counts else 0.0,
    }


def print_modality_usage_table(rows: List[Dict]) -> None:
    if not rows:
        return
    cols = [
        'split', 'n_samples_before_filter', 'n_samples', 'n_anchors', 'n_patients',
        'samples_has_csf', 'samples_has_any_effective_image',
        'samples_mri_effective', 'samples_fdg_effective', 'samples_abeta_effective',
        'samples_mri_current', 'samples_mri_history',
        'samples_fdg_current', 'samples_fdg_history',
        'samples_abeta_current', 'samples_abeta_history',
        'mean_effective_image_count',
    ]
    table = pd.DataFrame(rows)
    existing_cols = [c for c in cols if c in table.columns]
    print('[Info] v9.3 correction-cohort modality usage by split:')
    print(table[existing_cols].to_string(index=False))


# ============================================================
# Dataset / collate
# ============================================================

class LongitudinalSampleDataset(Dataset):
    def __init__(self, samples: List[Dict]):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]


def collate_longitudinal(batch: List[Dict]):
    lengths = [item["length"] for item in batch]
    max_len = max(lengths)
    feat_dim = batch[0]["x"].shape[1]

    x = np.zeros((len(batch), max_len, feat_dim), dtype=np.float32)
    m = np.zeros((len(batch), max_len, feat_dim), dtype=np.float32)
    d = np.zeros((len(batch), max_len, feat_dim), dtype=np.float32)
    step_dt = np.zeros((len(batch), max_len, 1), dtype=np.float32)
    padding_mask = np.zeros((len(batch), max_len), dtype=np.float32)
    horizon = np.zeros((len(batch), 1), dtype=np.float32)
    y = np.zeros((len(batch),), dtype=np.float32)

    meta = {
        "sample_key": [],
        "anchor_key": [],
        "patient_id": [],
        "current_visit_time": [],
        "target_visit_time": [],
        "history_length": [],
        "current_adas": [],
        "target_adas": [],
        "future_step": [],
        "horizon_months": [],
        "horizon_years": [],
        "horizon_bin": [],
        "horizon_bin_id": [],
        "n_future_available_from_anchor": [],
    }

    for i, item in enumerate(batch):
        L = item["length"]
        x[i, :L] = item["x"]
        m[i, :L] = item["m"]
        d[i, :L] = item["d"]
        step_dt[i, :L, 0] = item["step_dt"]
        padding_mask[i, :L] = 1.0
        horizon[i, 0] = item["horizon"]
        y[i] = item["y"]

        meta["sample_key"].append(item["sample_key"])
        meta["anchor_key"].append(item["anchor_key"])
        meta["patient_id"].append(item["patient_id"])
        meta["current_visit_time"].append(item["current_visit_time"])
        meta["target_visit_time"].append(item["target_visit_time"])
        meta["history_length"].append(item["length"])
        meta["current_adas"].append(item["current_adas"])
        meta["target_adas"].append(item["y"])
        meta["future_step"].append(item["future_step"])
        meta["horizon_months"].append(item["horizon_months"])
        meta["horizon_years"].append(item["horizon_years"])
        meta["horizon_bin"].append(item["horizon_bin"])
        meta["horizon_bin_id"].append(item["horizon_bin_id"])
        meta["n_future_available_from_anchor"].append(item["n_future_available_from_anchor"])

    return {
        "x": torch.from_numpy(x),
        "m": torch.from_numpy(m),
        "d": torch.from_numpy(d),
        "step_dt": torch.from_numpy(step_dt),
        "padding_mask": torch.from_numpy(padding_mask),
        "lengths": torch.tensor(lengths, dtype=torch.long),
        "horizon": torch.from_numpy(horizon),
        "y": torch.from_numpy(y),
        "meta": meta,
    }


# ============================================================
# GRU-D backbone
# ============================================================

class GRUDCell(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.gamma_x = nn.Linear(input_dim, input_dim)
        self.gamma_h = nn.Linear(input_dim, hidden_dim)
        self.gru_cell = nn.GRUCell(input_dim * 2, hidden_dim)

    def forward(self, x_t, m_t, d_t, x_last, x_mean, h):
        gamma_x = torch.exp(-torch.relu(self.gamma_x(d_t)))
        gamma_h = torch.exp(-torch.relu(self.gamma_h(d_t)))
        x_hat = m_t * x_t + (1.0 - m_t) * (gamma_x * x_last + (1.0 - gamma_x) * x_mean)
        h = gamma_h * h
        h = self.gru_cell(torch.cat([x_hat, m_t], dim=-1), h)
        x_last_new = m_t * x_t + (1.0 - m_t) * x_last
        return h, x_last_new


class GRUDRegressor(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float, use_horizon_head: bool = True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_horizon_head = use_horizon_head
        self.cell = GRUDCell(input_dim=input_dim, hidden_dim=hidden_dim)
        head_in = hidden_dim + (1 if use_horizon_head else 0)
        self.head = nn.Sequential(
            nn.Linear(head_in, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, m, d, step_dt, padding_mask, lengths, x_mean, horizon, return_hidden: bool = False):
        B, T, F = x.shape
        h = torch.zeros(B, self.hidden_dim, device=x.device, dtype=x.dtype)
        x_last = x_mean.unsqueeze(0).repeat(B, 1)

        for t in range(T):
            valid = padding_mask[:, t].unsqueeze(-1)
            h_new, x_last_new = self.cell(x[:, t, :], m[:, t, :], d[:, t, :], x_last, x_mean, h)
            h = valid * h_new + (1.0 - valid) * h
            x_last = valid * x_last_new + (1.0 - valid) * x_last

        head_in = torch.cat([h, horizon], dim=-1) if self.use_horizon_head else h
        pred = self.head(head_in).squeeze(-1)
        if return_hidden:
            return pred, h
        return pred


def run_epoch(model, loader, optimizer, criterion, device, x_mean, train: bool):
    model.train() if train else model.eval()
    total_loss, total_count = 0.0, 0
    all_true, all_pred = [], []

    with torch.set_grad_enabled(train):
        for batch in loader:
            x = batch["x"].to(device)
            m = batch["m"].to(device)
            d = batch["d"].to(device)
            step_dt = batch["step_dt"].to(device)
            padding_mask = batch["padding_mask"].to(device)
            lengths = batch["lengths"].to(device)
            horizon = batch["horizon"].to(device)
            y = batch["y"].to(device)

            pred = model(x=x, m=m, d=d, step_dt=step_dt, padding_mask=padding_mask, lengths=lengths, x_mean=x_mean, horizon=horizon)
            loss = criterion(pred, y)

            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            bs = y.shape[0]
            total_loss += float(loss.item()) * bs
            total_count += bs
            all_true.append(y.detach().cpu().numpy())
            all_pred.append(pred.detach().cpu().numpy())

    y_true = np.concatenate(all_true, axis=0) if all_true else np.array([])
    y_pred = np.concatenate(all_pred, axis=0) if all_pred else np.array([])
    return compute_metrics(y_true, y_pred, total_loss / max(total_count, 1)), y_true, y_pred


def predict_with_meta(model, loader, device, x_mean, return_hidden: bool = True):
    model.eval()
    all_true, all_pred, all_hidden, rows = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            m = batch["m"].to(device)
            d = batch["d"].to(device)
            step_dt = batch["step_dt"].to(device)
            padding_mask = batch["padding_mask"].to(device)
            lengths = batch["lengths"].to(device)
            horizon = batch["horizon"].to(device)
            y = batch["y"].to(device)

            if return_hidden:
                pred, hidden = model(x=x, m=m, d=d, step_dt=step_dt, padding_mask=padding_mask, lengths=lengths, x_mean=x_mean, horizon=horizon, return_hidden=True)
                hidden_np = hidden.detach().cpu().numpy()
            else:
                pred = model(x=x, m=m, d=d, step_dt=step_dt, padding_mask=padding_mask, lengths=lengths, x_mean=x_mean, horizon=horizon)
                hidden_np = None

            pred_np = pred.detach().cpu().numpy()
            y_np = y.detach().cpu().numpy()
            all_true.append(y_np)
            all_pred.append(pred_np)
            if hidden_np is not None:
                all_hidden.append(hidden_np)

            meta = batch["meta"]
            for i in range(len(y_np)):
                rows.append({
                    "sample_key": meta["sample_key"][i],
                    "anchor_key": meta["anchor_key"][i],
                    "patient_id": meta["patient_id"][i],
                    "current_visit_time": meta["current_visit_time"][i],
                    "target_visit_time": meta["target_visit_time"][i],
                    "history_length": meta["history_length"][i],
                    "current_adas": meta["current_adas"][i],
                    "future_step": int(meta["future_step"][i]),
                    "horizon_months": float(meta["horizon_months"][i]),
                    "horizon_years": float(meta["horizon_years"][i]),
                    "horizon_bin": meta["horizon_bin"][i],
                    "horizon_bin_id": int(meta["horizon_bin_id"][i]),
                    "n_future_available_from_anchor": int(meta["n_future_available_from_anchor"][i]),
                    "y_true": float(y_np[i]),
                    "y_pred": float(pred_np[i]),
                })
    y_true = np.concatenate(all_true, axis=0) if all_true else np.array([])
    y_pred = np.concatenate(all_pred, axis=0) if all_pred else np.array([])
    hidden_mat = np.concatenate(all_hidden, axis=0) if len(all_hidden) > 0 else np.zeros((len(y_true), 0), dtype=np.float32)
    return compute_metrics(y_true, y_pred), pd.DataFrame(rows), hidden_mat


def train_backbone_once(
    train_samples: List[Dict],
    val_samples: List[Dict],
    spec: FeatureSpec,
    device: torch.device,
    hidden_dim: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    batch_size: int,
    epochs: int,
    patience: int,
    seed: int,
    num_workers: int,
    ckpt_path: Optional[str] = None,
):
    set_seed(seed)
    train_loader = DataLoader(LongitudinalSampleDataset(train_samples), batch_size=batch_size, shuffle=True, collate_fn=collate_longitudinal, num_workers=num_workers)
    val_loader = DataLoader(LongitudinalSampleDataset(val_samples), batch_size=batch_size, shuffle=False, collate_fn=collate_longitudinal, num_workers=num_workers)

    model = GRUDRegressor(input_dim=len(spec.feature_names), hidden_dim=hidden_dim, dropout=dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()
    x_mean = torch.tensor(spec.empirical_mean, dtype=torch.float32, device=device)

    best_state = None
    best_epoch = -1
    best_val_mae = float("inf")
    wait = 0
    history_rows = []

    epoch_iter = tqdm(range(1, epochs + 1), desc='Backbone training', unit='epoch', leave=False)
    for epoch in epoch_iter:
        train_metrics, _, _ = run_epoch(model, train_loader, optimizer, criterion, device, x_mean, train=True)
        val_metrics, _, _ = run_epoch(model, val_loader, None, criterion, device, x_mean, train=False)
        if hasattr(epoch_iter, 'set_postfix'):
            epoch_iter.set_postfix(train_mae=f"{train_metrics['mae']:.3f}", val_mae=f"{val_metrics['mae']:.3f}", best=f"{best_val_mae:.3f}")
        history_rows.append({
            "epoch": epoch,
            "train_mae": train_metrics["mae"],
            "val_mae": val_metrics["mae"],
            "train_rmse": train_metrics["rmse"],
            "val_rmse": val_metrics["rmse"],
            "train_r2": train_metrics["r2"],
            "val_r2": val_metrics["r2"],
        })

        if val_metrics["mae"] < best_val_mae:
            best_val_mae = val_metrics["mae"]
            best_epoch = epoch
            wait = 0
            best_state = {
                "model_state": copy.deepcopy(model.state_dict()),
                "best_epoch": best_epoch,
                "best_val_mae": best_val_mae,
                "spec": {
                    "feature_names": spec.feature_names,
                    "empirical_mean": spec.empirical_mean,
                    "empirical_std": spec.empirical_std,
                    "adas_index": spec.adas_index,
                    "scalar_cols": spec.scalar_cols,
                },
                "hidden_dim": hidden_dim,
                "dropout": dropout,
            }
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is None:
        raise RuntimeError("Backbone training failed to produce a best checkpoint.")

    model.load_state_dict(best_state["model_state"])
    if ckpt_path is not None:
        torch.save(best_state, ckpt_path)

    return model, pd.DataFrame(history_rows), best_epoch, best_val_mae


# ============================================================
# PCA + residual frame
# ============================================================

@dataclass
class PCATransformerBundle:
    scaler: Optional[StandardScaler]
    pca: Optional[PCA]
    input_dim: int
    output_dim: int


def fit_modality_pca(train_arrays: np.ndarray, avail_mask: np.ndarray, target_dim: int) -> PCATransformerBundle:
    input_dim = int(train_arrays.shape[1]) if train_arrays.ndim == 2 else 0
    if input_dim == 0:
        return PCATransformerBundle(None, None, 0, 0)

    avail_rows = train_arrays[avail_mask.astype(bool)]
    if avail_rows.shape[0] < 2:
        return PCATransformerBundle(None, None, input_dim, 0)

    n_comp = min(target_dim, avail_rows.shape[0], avail_rows.shape[1])
    if n_comp < 1:
        return PCATransformerBundle(None, None, input_dim, 0)

    scaler = StandardScaler(with_mean=True, with_std=True)
    Xs = scaler.fit_transform(avail_rows)
    pca = PCA(n_components=n_comp, random_state=0)
    pca.fit(Xs)
    return PCATransformerBundle(scaler, pca, input_dim, n_comp)


def transform_modality_pca(arrays: np.ndarray, avail_mask: np.ndarray, bundle: PCATransformerBundle) -> np.ndarray:
    if bundle.output_dim == 0:
        return np.zeros((arrays.shape[0], 0), dtype=np.float32)

    out = np.zeros((arrays.shape[0], bundle.output_dim), dtype=np.float32)
    idx = np.where(avail_mask.astype(bool))[0]
    if len(idx) == 0:
        return out
    X = arrays[idx]
    Xs = bundle.scaler.transform(X)
    Xt = bundle.pca.transform(Xs)
    out[idx] = Xt.astype(np.float32)
    return out


def build_residual_frame(samples: List[Dict], y_base: np.ndarray, h_base: np.ndarray, split_name: str) -> pd.DataFrame:
    rows = []
    for s, pred, hidden in zip(samples, y_base, h_base):
        base_delta_from_current = float(pred - s["current_adas"])
        base_annualized_slope = safe_divide(base_delta_from_current, float(s.get("horizon_years", 0.0)), default=0.0)
        row = {
            "split": split_name,
            "sample_key": s["sample_key"],
            "anchor_key": s["anchor_key"],
            "patient_id": s["patient_id"],
            "y_true": float(s["y"]),
            "y_base": float(pred),
            "residual_true": float(s["y"] - pred),
            "history_len": int(s["history_len"]),
            "future_step": int(s["future_step"]),
            "target_index": int(s["target_index"]),
            "n_future_available_from_anchor": int(s["n_future_available_from_anchor"]),
            "n_future_used_from_anchor": int(s["n_future_used_from_anchor"]),
            "horizon": float(s["horizon"]),
            "horizon_months": float(s["horizon_months"]),
            "horizon_years": float(s["horizon_years"]),
            "horizon_bin": s["horizon_bin"],
            "horizon_bin_id": int(s["horizon_bin_id"]),
            "current_adas": float(s["current_adas"]),
            "base_delta_from_current": base_delta_from_current,
            "base_annualized_slope": base_annualized_slope,
            "true_delta_from_current": float(s["true_delta_from_current"]),
            "true_annualized_slope": float(s["true_annualized_slope"]),
            "history_adas_mean": float(s["history_adas_mean"]),
            "history_adas_std": float(s["history_adas_std"]),
            "history_adas_slope_last": float(s["history_adas_slope_last"]),
            "history_adas_slope_last_annualized": float(s["history_adas_slope_last_annualized"]),
            "current_delta_time": float(s["current_delta_time"]),
            "target_delta_time": float(s["target_delta_time"]),
            "csf_abeta42": float(s["csf_abeta42"]),
            "csf_tau": float(s["csf_tau"]),
            "csf_ptau": float(s["csf_ptau"]),
            "age": float(s["age"]),
            "gender": float(s["gender"]),
            "education": float(s["education"]),
            "has_csf": int(s["has_csf"]),
            "has_mri": int(s["has_mri"]),
            "has_fdg": int(s["has_fdg"]),
            "has_abeta": int(s["has_abeta"]),
            "has_mri_current": int(s.get("has_mri_current", s["has_mri"])),
            "has_fdg_current": int(s.get("has_fdg_current", s["has_fdg"])),
            "has_abeta_current": int(s.get("has_abeta_current", s["has_abeta"])),
            "has_mri_history": int(s.get("has_mri_history", 0)),
            "has_fdg_history": int(s.get("has_fdg_history", 0)),
            "has_abeta_history": int(s.get("has_abeta_history", 0)),
            "mri_history_gap_months": float(s.get("mri_history_gap_months", np.nan)),
            "fdg_history_gap_months": float(s.get("fdg_history_gap_months", np.nan)),
            "abeta_history_gap_months": float(s.get("abeta_history_gap_months", np.nan)),
            "mri_history_confidence": float(s.get("mri_history_confidence", 0.0)),
            "fdg_history_confidence": float(s.get("fdg_history_confidence", 0.0)),
            "abeta_history_confidence": float(s.get("abeta_history_confidence", 0.0)),
            "mri_effective_confidence": float(s.get("mri_effective_confidence", float(s["has_mri"]))),
            "fdg_effective_confidence": float(s.get("fdg_effective_confidence", float(s["has_fdg"]))),
            "abeta_effective_confidence": float(s.get("abeta_effective_confidence", float(s["has_abeta"]))),
            "has_any_image": int(s["has_any_image"]),
            "has_any_extra": int(s["has_any_extra"]),
            "has_csf_only": int(s["has_csf_only"]),
            "has_image_only": int(s["has_image_only"]),
            "has_csf_and_image": int(s["has_csf_and_image"]),
            "n_extra_modalities": int(s["n_extra_modalities"]),
            "mri_match_gap_days": float(s["mri_match_gap_days"]),
            "fdg_match_gap_days": float(s["fdg_match_gap_days"]),
            "abeta_match_gap_days": float(s["abeta_match_gap_days"]),
        }
        for j, v in enumerate(np.asarray(hidden, dtype=np.float32)):
            row[f"h_base_{j:03d}"] = float(v)
        rows.append(row)
    return pd.DataFrame(rows)



# ============================================================
# Raw image ROI preprocessing + quality features (Task C-v5.2)
# ============================================================

@dataclass
class ModalityRefBundle:
    mean: np.ndarray
    std: np.ndarray
    input_dim: int
    n_available: int


def stack_modality_arrays(samples: List[Dict], key: str) -> np.ndarray:
    arrays = [np.asarray(s[key], dtype=np.float32) for s in samples]
    if len(arrays) == 0:
        return np.zeros((0, 0), dtype=np.float32)
    if arrays[0].size == 0:
        return np.zeros((len(arrays), 0), dtype=np.float32)
    return np.stack(arrays, axis=0)


def fit_modality_ref(train_arrays: np.ndarray, avail_mask: np.ndarray) -> ModalityRefBundle:
    if train_arrays.ndim != 2:
        raise ValueError('train_arrays must be 2D')
    input_dim = train_arrays.shape[1]
    if input_dim == 0:
        return ModalityRefBundle(np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32), 0, 0)
    idx = np.where(avail_mask.astype(bool))[0]
    if len(idx) == 0:
        return ModalityRefBundle(np.zeros((input_dim,), dtype=np.float32), np.ones((input_dim,), dtype=np.float32), input_dim, 0)
    X = train_arrays[idx].astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[~np.isfinite(std)] = 1.0
    std[std < 1e-6] = 1.0
    mean[~np.isfinite(mean)] = 0.0
    return ModalityRefBundle(mean.astype(np.float32), std.astype(np.float32), input_dim, len(idx))


def transform_modality_standardized(arrays: np.ndarray, avail_mask: np.ndarray, bundle: ModalityRefBundle) -> np.ndarray:
    if bundle.input_dim == 0:
        return np.zeros((arrays.shape[0], 0), dtype=np.float32)
    out = np.zeros_like(arrays, dtype=np.float32)
    idx = np.where(avail_mask.astype(bool))[0]
    if len(idx) == 0:
        return out
    out[idx] = ((arrays[idx] - bundle.mean) / bundle.std).astype(np.float32)
    out[~np.isfinite(out)] = 0.0
    return out


def compute_modality_salience(std_arrays: np.ndarray, avail_mask: np.ndarray, clip_value: float) -> np.ndarray:
    if std_arrays.shape[1] == 0:
        return np.zeros((std_arrays.shape[0],), dtype=np.float32)
    sal = np.sqrt(np.mean(std_arrays ** 2, axis=1)).astype(np.float32)
    sal = np.clip(sal, 0.0, clip_value)
    sal[~avail_mask.astype(bool)] = 0.0
    return sal.astype(np.float32)


def compute_reliability_from_gap(gaps: np.ndarray, avail_mask: np.ndarray, tau_days: float, max_gap_days: float) -> Tuple[np.ndarray, np.ndarray]:
    g = np.asarray(gaps, dtype=np.float32).copy()
    if tau_days <= 1e-6:
        tau_days = 365.0
    if max_gap_days <= 1e-6:
        max_gap_days = tau_days * 6.0
    fill_val = tau_days * 2.0
    g[~np.isfinite(g)] = fill_val
    g = np.clip(g, 0.0, max_gap_days)
    rel = np.exp(-g / tau_days).astype(np.float32)
    rel[~avail_mask.astype(bool)] = 0.0
    gap_norm = (g / max_gap_days).astype(np.float32)
    gap_norm[~avail_mask.astype(bool)] = 0.0
    return rel, gap_norm


def add_raw_image_features_and_quality(
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    train_samples: List[Dict],
    val_samples: List[Dict],
    test_samples: List[Dict],
    tau_days: float,
    salience_clip: float,
    max_gap_days: float,
    image_history_memory_scale: float = 0.75,
    image_history_long_memory_scale: float = 1.10,
    image_history_horizon_start_months: float = 30.0,
    image_history_horizon_end_months: float = 48.0,
    image_history_token_scale_power: float = 0.50,
    scale_historical_token_content: bool = True,
):
    train_mri = stack_modality_arrays(train_samples, 'mri_emb')
    val_mri = stack_modality_arrays(val_samples, 'mri_emb')
    test_mri = stack_modality_arrays(test_samples, 'mri_emb')

    train_fdg = stack_modality_arrays(train_samples, 'fdg_emb')
    val_fdg = stack_modality_arrays(val_samples, 'fdg_emb')
    test_fdg = stack_modality_arrays(test_samples, 'fdg_emb')

    train_ab = stack_modality_arrays(train_samples, 'abeta_emb')
    val_ab = stack_modality_arrays(val_samples, 'abeta_emb')
    test_ab = stack_modality_arrays(test_samples, 'abeta_emb')

    train_has_mri = train_frame['has_mri'].values.astype(int)
    val_has_mri = val_frame['has_mri'].values.astype(int)
    test_has_mri = test_frame['has_mri'].values.astype(int)

    train_has_fdg = train_frame['has_fdg'].values.astype(int)
    val_has_fdg = val_frame['has_fdg'].values.astype(int)
    test_has_fdg = test_frame['has_fdg'].values.astype(int)

    train_has_ab = train_frame['has_abeta'].values.astype(int)
    val_has_ab = val_frame['has_abeta'].values.astype(int)
    test_has_ab = test_frame['has_abeta'].values.astype(int)

    bundles = {
        'mri': fit_modality_ref(train_mri, train_has_mri),
        'fdg': fit_modality_ref(train_fdg, train_has_fdg),
        'abeta': fit_modality_ref(train_ab, train_has_ab),
    }

    def make_pack(frame, mri_arr, fdg_arr, ab_arr, has_mri, has_fdg, has_ab):
        mri_std = transform_modality_standardized(mri_arr, has_mri, bundles['mri'])
        fdg_std = transform_modality_standardized(fdg_arr, has_fdg, bundles['fdg'])
        ab_std = transform_modality_standardized(ab_arr, has_ab, bundles['abeta'])

        # Task-C v5.2: historical image memory confidence calibration.
        # Historical weak-evidence tokens should not behave like current observations.
        # The calibrated confidence is horizon-aware: it is more conservative for
        # short/mid horizons and approaches `image_history_long_memory_scale` for
        # longer horizons. Optionally, the standardized historical ROI token content
        # is also attenuated by calibrated_confidence ** token_scale_power.
        def _calibrate_history(prefix: str, std_arr: np.ndarray):
            hist_col = f'has_{prefix}_history'
            conf_col = f'{prefix}_history_confidence'
            if hist_col not in frame.columns or conf_col not in frame.columns:
                frame[f'{prefix}_history_confidence_calibrated'] = 0.0
                frame[f'{prefix}_history_memory_scale'] = 0.0
                return np.zeros((len(frame),), dtype=np.float32), np.ones((len(frame),), dtype=np.float32)
            hist_mask = frame[hist_col].values.astype(int) == 1
            raw_conf = frame[conf_col].values.astype(np.float32)
            h = frame.get('horizon_months', pd.Series(np.zeros(len(frame)), index=frame.index)).values.astype(np.float32)
            denom = max(float(image_history_horizon_end_months) - float(image_history_horizon_start_months), 1e-6)
            frac = np.clip((h - float(image_history_horizon_start_months)) / denom, 0.0, 1.0).astype(np.float32)
            mem_scale = float(image_history_memory_scale) + (float(image_history_long_memory_scale) - float(image_history_memory_scale)) * frac
            mem_scale = np.clip(mem_scale, 0.0, 2.0).astype(np.float32)
            cal_conf = np.clip(raw_conf * mem_scale, 0.0, 1.0).astype(np.float32)
            cal_conf[~hist_mask] = 0.0
            mem_scale_out = np.zeros((len(frame),), dtype=np.float32)
            mem_scale_out[hist_mask] = mem_scale[hist_mask]
            frame[f'{prefix}_history_confidence_calibrated'] = cal_conf
            frame[f'{prefix}_history_memory_scale'] = mem_scale_out
            if bool(scale_historical_token_content) and std_arr.shape[1] > 0 and hist_mask.any():
                power = max(float(image_history_token_scale_power), 0.0)
                token_scale = np.power(np.clip(cal_conf, 0.0, 1.0), power).astype(np.float32)
                std_arr[hist_mask] = std_arr[hist_mask] * token_scale[hist_mask, None]
            return cal_conf, mem_scale_out

        mri_hist_conf_cal, mri_hist_mem_scale = _calibrate_history('mri', mri_std)
        fdg_hist_conf_cal, fdg_hist_mem_scale = _calibrate_history('fdg', fdg_std)
        abeta_hist_conf_cal, abeta_hist_mem_scale = _calibrate_history('abeta', ab_std)

        mri_rel, mri_gap_norm = compute_reliability_from_gap(frame['mri_match_gap_days'].values, has_mri, tau_days, max_gap_days)
        fdg_rel, fdg_gap_norm = compute_reliability_from_gap(frame['fdg_match_gap_days'].values, has_fdg, tau_days, max_gap_days)
        ab_rel, ab_gap_norm = compute_reliability_from_gap(frame['abeta_match_gap_days'].values, has_ab, tau_days, max_gap_days)

        # For historical-memory tokens, use modality-specific decay confidence and normalized lookback
        # instead of the generic current-match reliability. Current tokens retain match-gap reliability.
        for prefix, rel_arr, gap_arr in [('mri', mri_rel, mri_gap_norm), ('fdg', fdg_rel, fdg_gap_norm), ('abeta', ab_rel, ab_gap_norm)]:
            hist_col = f'has_{prefix}_history'
            conf_col = f'{prefix}_history_confidence_calibrated'
            gapm_col = f'{prefix}_history_gap_months'
            if hist_col in frame.columns and conf_col in frame.columns:
                hist_mask = frame[hist_col].values.astype(int) == 1
                conf_vals = frame[conf_col].values.astype(np.float32)
                rel_arr[hist_mask] = conf_vals[hist_mask]
            if hist_col in frame.columns and gapm_col in frame.columns:
                hist_mask = frame[hist_col].values.astype(int) == 1
                gap_month_vals = frame[gapm_col].values.astype(np.float32)
                max_month = max_gap_days / 30.4375 if max_gap_days > 1e-6 else 72.0
                gap_arr[hist_mask] = np.clip(gap_month_vals[hist_mask] / max(max_month, 1e-6), 0.0, 1.0)

        mri_sal = compute_modality_salience(mri_std, has_mri, salience_clip)
        fdg_sal = compute_modality_salience(fdg_std, has_fdg, salience_clip)
        ab_sal = compute_modality_salience(ab_std, has_ab, salience_clip)

        n_img = (has_mri.astype(np.float32) + has_fdg.astype(np.float32) + has_ab.astype(np.float32)) / 3.0
        has_mri_current = frame.get('has_mri_current', pd.Series(has_mri, index=frame.index)).values.astype(np.float32)
        has_fdg_current = frame.get('has_fdg_current', pd.Series(has_fdg, index=frame.index)).values.astype(np.float32)
        has_abeta_current = frame.get('has_abeta_current', pd.Series(has_ab, index=frame.index)).values.astype(np.float32)
        has_mri_history = frame.get('has_mri_history', pd.Series(np.zeros(len(frame)), index=frame.index)).values.astype(np.float32)
        has_fdg_history = frame.get('has_fdg_history', pd.Series(np.zeros(len(frame)), index=frame.index)).values.astype(np.float32)
        has_abeta_history = frame.get('has_abeta_history', pd.Series(np.zeros(len(frame)), index=frame.index)).values.astype(np.float32)
        mri_hist_conf = frame.get('mri_history_confidence_calibrated', frame.get('mri_history_confidence', pd.Series(np.zeros(len(frame)), index=frame.index))).values.astype(np.float32)
        fdg_hist_conf = frame.get('fdg_history_confidence_calibrated', frame.get('fdg_history_confidence', pd.Series(np.zeros(len(frame)), index=frame.index))).values.astype(np.float32)
        abeta_hist_conf = frame.get('abeta_history_confidence_calibrated', frame.get('abeta_history_confidence', pd.Series(np.zeros(len(frame)), index=frame.index))).values.astype(np.float32)
        quality = np.stack([
            has_mri.astype(np.float32), has_fdg.astype(np.float32), has_ab.astype(np.float32),
            mri_rel, fdg_rel, ab_rel,
            mri_sal, fdg_sal, ab_sal,
            mri_gap_norm, fdg_gap_norm, ab_gap_norm,
            n_img.astype(np.float32),
            has_mri_current, has_fdg_current, has_abeta_current,
            has_mri_history, has_fdg_history, has_abeta_history,
            mri_hist_conf, fdg_hist_conf, abeta_hist_conf,
        ], axis=1).astype(np.float32)

        frame['mri_reliability'] = mri_rel
        frame['fdg_reliability'] = fdg_rel
        frame['abeta_reliability'] = ab_rel
        frame['mri_salience'] = mri_sal
        frame['fdg_salience'] = fdg_sal
        frame['abeta_salience'] = ab_sal
        frame['mri_gap_norm'] = mri_gap_norm
        frame['fdg_gap_norm'] = fdg_gap_norm
        frame['abeta_gap_norm'] = ab_gap_norm
        frame['n_image_modalities_norm'] = n_img
        # Historical-memory diagnostics are already present in the residual frame; make sure they exist.
        for c in [
            'has_mri_current', 'has_fdg_current', 'has_abeta_current',
            'has_mri_history', 'has_fdg_history', 'has_abeta_history',
            'mri_history_confidence', 'fdg_history_confidence', 'abeta_history_confidence',
            'mri_history_confidence_calibrated', 'fdg_history_confidence_calibrated', 'abeta_history_confidence_calibrated',
            'mri_history_memory_scale', 'fdg_history_memory_scale', 'abeta_history_memory_scale',
            'mri_history_gap_months', 'fdg_history_gap_months', 'abeta_history_gap_months',
        ]:
            if c not in frame.columns:
                frame[c] = 0.0

        return frame, {
            'mri': mri_std,
            'fdg': fdg_std,
            'abeta': ab_std,
            'quality': quality,
        }

    train_frame, train_pack = make_pack(train_frame, train_mri, train_fdg, train_ab, train_has_mri, train_has_fdg, train_has_ab)
    val_frame, val_pack = make_pack(val_frame, val_mri, val_fdg, val_ab, val_has_mri, val_has_fdg, val_has_ab)
    test_frame, test_pack = make_pack(test_frame, test_mri, test_fdg, test_ab, test_has_mri, test_has_fdg, test_has_ab)

    summary = {
        'mri_roi_dim': int(train_mri.shape[1]) if train_mri.ndim == 2 else 0,
        'fdg_roi_dim': int(train_fdg.shape[1]) if train_fdg.ndim == 2 else 0,
        'abeta_roi_dim': int(train_ab.shape[1]) if train_ab.ndim == 2 else 0,
        'mri_available_train': int(train_has_mri.sum()),
        'fdg_available_train': int(train_has_fdg.sum()),
        'abeta_available_train': int(train_has_ab.sum()),
        'mri_history_train': int(train_frame.get('has_mri_history', pd.Series(np.zeros(len(train_frame)))).sum()),
        'fdg_history_train': int(train_frame.get('has_fdg_history', pd.Series(np.zeros(len(train_frame)))).sum()),
        'abeta_history_train': int(train_frame.get('has_abeta_history', pd.Series(np.zeros(len(train_frame)))).sum()),
        'mri_effective_train': int(train_frame['has_mri'].sum()),
        'fdg_effective_train': int(train_frame['has_fdg'].sum()),
        'abeta_effective_train': int(train_frame['has_abeta'].sum()),
        'image_history_memory_scale': float(image_history_memory_scale),
        'image_history_long_memory_scale': float(image_history_long_memory_scale),
        'image_history_horizon_start_months': float(image_history_horizon_start_months),
        'image_history_horizon_end_months': float(image_history_horizon_end_months),
        'image_history_token_scale_power': float(image_history_token_scale_power),
        'scale_historical_token_content': bool(scale_historical_token_content),
        'mri_history_confidence_calibrated_mean_train': float(train_frame.get('mri_history_confidence_calibrated', pd.Series(np.zeros(len(train_frame)))).mean()),
        'fdg_history_confidence_calibrated_mean_train': float(train_frame.get('fdg_history_confidence_calibrated', pd.Series(np.zeros(len(train_frame)))).mean()),
        'abeta_history_confidence_calibrated_mean_train': float(train_frame.get('abeta_history_confidence_calibrated', pd.Series(np.zeros(len(train_frame)))).mean()),
        'tau_days': float(tau_days),
        'salience_clip': float(salience_clip),
        'max_gap_days': float(max_gap_days),
    }
    return train_frame, val_frame, test_frame, train_pack, val_pack, test_pack, bundles, summary


# ============================================================
# Gated correction features (Task C-v5.2)
# ============================================================

@dataclass
class FeatureScalerBundle:
    columns: List[str]
    fill_values: Dict[str, float]
    scaler: Optional[StandardScaler]


def fit_fill_and_scale(df: pd.DataFrame, cols: List[str], do_scale: bool = True) -> FeatureScalerBundle:
    fill_values = {}
    for c in cols:
        vals = pd.to_numeric(df[c], errors='coerce')
        mean = float(vals.mean()) if vals.notna().any() else 0.0
        if not np.isfinite(mean):
            mean = 0.0
        fill_values[c] = mean
    if len(cols) == 0:
        return FeatureScalerBundle(cols, fill_values, None)
    X = df[cols].copy()
    for c in cols:
        X[c] = pd.to_numeric(X[c], errors='coerce').fillna(fill_values[c]).astype(float)
    scaler = StandardScaler(with_mean=True, with_std=True) if do_scale else None
    if scaler is not None:
        scaler.fit(X.values)
    return FeatureScalerBundle(cols, fill_values, scaler)


def transform_with_bundle(df: pd.DataFrame, bundle: FeatureScalerBundle) -> np.ndarray:
    if len(bundle.columns) == 0:
        return np.zeros((len(df), 0), dtype=np.float32)
    X = df[bundle.columns].copy()
    for c in bundle.columns:
        X[c] = pd.to_numeric(X[c], errors='coerce').fillna(bundle.fill_values[c]).astype(float)
    arr = X.values.astype(np.float32)
    if bundle.scaler is not None:
        arr = bundle.scaler.transform(arr).astype(np.float32)
    return arr


def get_correction_feature_groups(df: pd.DataFrame) -> Dict[str, List[str]]:
    hidden_cols = sorted([c for c in df.columns if c.startswith('h_base_')])
    context_cols = [
        'y_base', 'base_delta_from_current', 'base_annualized_slope',
        'current_adas', 'history_len', 'future_step',
        'horizon', 'horizon_months', 'horizon_years', 'horizon_bin_id',
        'history_adas_mean', 'history_adas_std',
        'history_adas_slope_last', 'history_adas_slope_last_annualized',
        'current_delta_time', 'target_delta_time',
    ] + hidden_cols
    csf_cols = [
        'csf_abeta42', 'csf_tau', 'csf_ptau',
        'age', 'gender', 'education', 'has_csf',
    ]
    quality_cols = [
        'has_mri', 'has_fdg', 'has_abeta',
        'mri_reliability', 'fdg_reliability', 'abeta_reliability',
        'mri_salience', 'fdg_salience', 'abeta_salience',
        'mri_gap_norm', 'fdg_gap_norm', 'abeta_gap_norm',
        'n_image_modalities_norm',
        'has_mri_current', 'has_fdg_current', 'has_abeta_current',
        'has_mri_history', 'has_fdg_history', 'has_abeta_history',
        'mri_history_confidence', 'fdg_history_confidence', 'abeta_history_confidence',
    ]
    return {'context': context_cols, 'csf': csf_cols, 'image_quality': quality_cols}


def make_sample_weights(df: pd.DataFrame, extra_weight: float) -> np.ndarray:
    w = np.ones((len(df),), dtype=np.float32)
    w[df['has_any_extra'].values.astype(int) == 1] = float(extra_weight)
    return w


class CorrectionDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        context_arr: np.ndarray,
        csf_arr: np.ndarray,
        mri_arr: np.ndarray,
        fdg_arr: np.ndarray,
        abeta_arr: np.ndarray,
        quality_arr: np.ndarray,
        sample_weight: np.ndarray,
    ):
        self.frame = frame.reset_index(drop=True)
        self.context_arr = context_arr.astype(np.float32)
        self.csf_arr = csf_arr.astype(np.float32)
        self.mri_arr = mri_arr.astype(np.float32)
        self.fdg_arr = fdg_arr.astype(np.float32)
        self.abeta_arr = abeta_arr.astype(np.float32)
        self.quality_arr = quality_arr.astype(np.float32)
        self.sample_weight = sample_weight.astype(np.float32)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx: int):
        row = self.frame.iloc[idx]
        return {
            'context': self.context_arr[idx],
            'csf': self.csf_arr[idx],
            'mri': self.mri_arr[idx],
            'fdg': self.fdg_arr[idx],
            'abeta': self.abeta_arr[idx],
            'quality': self.quality_arr[idx],
            'y_base': np.float32(row['y_base']),
            'y_true': np.float32(row['y_true']),
            'horizon_months': np.float32(row.get('horizon_months', 0.0)),
            'has_csf': np.float32(row['has_csf']),
            'has_image': np.float32(row['has_any_image']),
            'sample_weight': np.float32(self.sample_weight[idx]),
            'sample_key': row['sample_key'],
            'patient_id': row['patient_id'],
        }


def collate_correction(batch: List[Dict]):
    out = {
        'context': torch.tensor(np.stack([b['context'] for b in batch], axis=0), dtype=torch.float32),
        'csf': torch.tensor(np.stack([b['csf'] for b in batch], axis=0), dtype=torch.float32),
        'mri': torch.tensor(np.stack([b['mri'] for b in batch], axis=0), dtype=torch.float32),
        'fdg': torch.tensor(np.stack([b['fdg'] for b in batch], axis=0), dtype=torch.float32),
        'abeta': torch.tensor(np.stack([b['abeta'] for b in batch], axis=0), dtype=torch.float32),
        'quality': torch.tensor(np.stack([b['quality'] for b in batch], axis=0), dtype=torch.float32),
        'y_base': torch.tensor([b['y_base'] for b in batch], dtype=torch.float32),
        'y_true': torch.tensor([b['y_true'] for b in batch], dtype=torch.float32),
        'horizon_months': torch.tensor([b['horizon_months'] for b in batch], dtype=torch.float32).unsqueeze(-1),
        'has_csf': torch.tensor([b['has_csf'] for b in batch], dtype=torch.float32).unsqueeze(-1),
        'has_image': torch.tensor([b['has_image'] for b in batch], dtype=torch.float32).unsqueeze(-1),
        'sample_weight': torch.tensor([b['sample_weight'] for b in batch], dtype=torch.float32),
        'meta': {
            'sample_key': [b['sample_key'] for b in batch],
            'patient_id': [b['patient_id'] for b in batch],
        }
    }
    return out


# ============================================================
# Low-dimensional ROI conservative separated modality-aware gated residual correction v4.1
# ============================================================

class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float, activation: str = 'relu'):
        super().__init__()
        self.out_dim = out_dim
        if in_dim == 0:
            self.net = None
        else:
            act = nn.ReLU() if activation == 'relu' else nn.GELU()
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                act,
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, out_dim),
                act,
            )

    def forward(self, x):
        if self.net is None:
            return torch.zeros(x.shape[0], self.out_dim, device=x.device, dtype=x.dtype)
        return self.net(x)


class ScalarHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, dropout: float, bias_init: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, 1)
        nn.init.constant_(self.fc2.bias, bias_init)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        return self.fc2(x)


class ZeroInitScalarHead(ScalarHead):
    """Scalar head whose output layer starts at zero.

    Used by v8.0 shortcut adapters so training starts exactly from the v5.2
    correction function. The shortcut branch can only become active if it
    reduces the residual loss under the added safe/L2 constraints.
    """
    def __init__(self, in_dim: int, hidden_dim: int, dropout: float):
        super().__init__(in_dim, hidden_dim, dropout, bias_init=0.0)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)


class ContextGuidedFeatureAttention(nn.Module):
    def __init__(self, model_dim: int, aux_dim: int, dropout: float):
        super().__init__()
        self.alpha_net = nn.Sequential(
            nn.Linear(model_dim * 2 + aux_dim, model_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim, model_dim),
            nn.Sigmoid(),
        )
        self.mix = nn.Sequential(
            nn.Linear(model_dim * 2, model_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(model_dim)

    def forward(self, ctx: torch.Tensor, feat: torch.Tensor, aux: torch.Tensor, present: torch.Tensor):
        alpha = self.alpha_net(torch.cat([ctx, feat, aux], dim=-1))
        alpha = alpha * present
        attended = feat * alpha
        mixed = self.mix(torch.cat([attended, ctx], dim=-1))
        refined = self.norm(attended + mixed)
        attn_strength = alpha.mean(dim=-1, keepdim=True)
        refined = refined * present
        attn_strength = attn_strength * present
        return refined, alpha, attn_strength




class CrossModalTransformerBlock(nn.Module):
    """Small pre-norm Transformer block that exposes averaged attention weights."""
    def __init__(self, model_dim: int, num_heads: int, ffn_dim: int, dropout: float):
        super().__init__()
        if model_dim % max(1, num_heads) != 0:
            raise ValueError(f"model_dim={model_dim} must be divisible by num_heads={num_heads}.")
        self.norm1 = nn.LayerNorm(model_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=model_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(model_dim)
        self.ffn = nn.Sequential(
            nn.Linear(model_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, model_dim),
        )
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        x_norm = self.norm1(x)
        attn_out, attn_weights = self.attn(
            x_norm,
            x_norm,
            x_norm,
            need_weights=True,
            average_attn_weights=True,
        )
        x = x + self.drop1(attn_out)
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return x, attn_weights


class CrossModalTransformerAdapter(nn.Module):
    """Residual cross-modal token adapter inserted inside the v1.5 correction module.

    It is intentionally conservative: the final projection is zero-initialized, so the
    adapter starts as an exact no-op and can only gradually learn residual feature
    refinements under the existing safe/direction correction losses.
    """
    TOKEN_NAMES = ['ctx', 'csf', 'mri', 'fdg', 'abeta', 'quality', 'horizon']

    def __init__(
        self,
        model_dim: int,
        num_layers: int = 1,
        num_heads: int = 4,
        ffn_dim: int = 128,
        dropout: float = 0.2,
        adapter_scale: float = 0.25,
    ):
        super().__init__()
        self.model_dim = int(model_dim)
        self.num_tokens = len(self.TOKEN_NAMES)
        self.adapter_scale = float(adapter_scale)
        self.type_embedding = nn.Parameter(torch.zeros(1, self.num_tokens, model_dim))
        self.availability_embedding = nn.Embedding(2, model_dim)
        self.input_norm = nn.LayerNorm(model_dim)
        self.blocks = nn.ModuleList([
            CrossModalTransformerBlock(model_dim, num_heads, ffn_dim, dropout)
            for _ in range(max(1, int(num_layers)))
        ])
        self.output_norm = nn.LayerNorm(model_dim)
        self.delta_proj = nn.Linear(model_dim, model_dim)
        self.drop = nn.Dropout(dropout)
        nn.init.normal_(self.type_embedding, mean=0.0, std=0.02)
        nn.init.normal_(self.availability_embedding.weight, mean=0.0, std=0.02)
        # Critical safety choice: v5.2 starts from v1.5 behavior exactly.
        nn.init.zeros_(self.delta_proj.weight)
        nn.init.zeros_(self.delta_proj.bias)

    def forward(self, tokens: torch.Tensor, availability: torch.Tensor):
        # tokens: [B, 7, D]; availability: [B, 7] in {0, 1}
        avail_idx = torch.clamp(availability.long(), min=0, max=1)
        x = tokens + self.type_embedding + self.availability_embedding(avail_idx)
        x = self.input_norm(x)
        last_attn = None
        for block in self.blocks:
            x, last_attn = block(x)
        delta = self.delta_proj(self.drop(self.output_norm(x)))
        refined = tokens + self.adapter_scale * delta
        return refined, delta, last_attn


class ConfidenceAwareTransformerBlock(nn.Module):
    """Pre-norm Transformer block with continuous key confidence bias.

    Unlike the original seven-token adapter, v8.3 uses many image ROI tokens. Each
    ROI token has a confidence in [0, 1] derived from current-vs-historical image
    availability. The confidence enters the attention logits as a key bias, so
    missing/weak historical ROI tokens cannot dominate the cross-modal update.
    """
    def __init__(self, model_dim: int, num_heads: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.model_dim = int(model_dim)
        self.num_heads = max(1, int(num_heads))
        if self.model_dim % self.num_heads != 0:
            raise ValueError(f"model_dim={model_dim} must be divisible by num_heads={num_heads}.")
        self.head_dim = self.model_dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.norm1 = nn.LayerNorm(model_dim)
        self.qkv = nn.Linear(model_dim, model_dim * 3)
        self.attn_drop = nn.Dropout(dropout)
        self.out_proj = nn.Linear(model_dim, model_dim)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(model_dim)
        self.ffn = nn.Sequential(
            nn.Linear(model_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, model_dim),
        )
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, confidence: torch.Tensor):
        # x: [B, T, D], confidence: [B, T] in [0, 1].
        B, T, D = x.shape
        conf = torch.clamp(confidence.to(device=x.device, dtype=x.dtype), 0.0, 1.0)
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        q = q.transpose(1, 2)  # [B, H, T, Hd]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        # Key-side confidence bias. Context / quality / horizon have confidence 1;
        # missing ROI tokens have confidence 0 and therefore receive a large penalty.
        key_bias = torch.log(torch.clamp(conf, min=1e-4)).view(B, 1, 1, T)
        logits = logits + key_bias
        attn = torch.softmax(logits, dim=-1)
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.drop1(self.out_proj(out))
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return x, attn.mean(dim=1)


class ROITokenizedCrossModalTransformerAdapter(nn.Module):
    """ROI-level cross-modal Transformer adapter for v8.3.

    Input token layout is dynamic:
        [ctx, csf, quality, horizon, MRI_ROI_*, FDG_ROI_*, ABETA_ROI_*]
    The adapter keeps the same conservative zero-init residual behavior as v8.0:
    the final delta projection is zero-initialized, so the model starts as an exact
    no-op and only learns residual token refinements gradually.
    """
    BASE_TOKEN_NAMES = ['ctx', 'csf', 'quality', 'horizon']

    def __init__(
        self,
        model_dim: int,
        num_tokens: int,
        num_layers: int = 1,
        num_heads: int = 4,
        ffn_dim: int = 128,
        dropout: float = 0.2,
        adapter_scale: float = 0.25,
    ):
        super().__init__()
        self.model_dim = int(model_dim)
        self.num_tokens = int(num_tokens)
        self.adapter_scale = float(adapter_scale)
        self.type_embedding = nn.Parameter(torch.zeros(1, self.num_tokens, model_dim))
        self.confidence_embedding = nn.Linear(1, model_dim)
        self.input_norm = nn.LayerNorm(model_dim)
        self.blocks = nn.ModuleList([
            ConfidenceAwareTransformerBlock(model_dim, num_heads, ffn_dim, dropout)
            for _ in range(max(1, int(num_layers)))
        ])
        self.output_norm = nn.LayerNorm(model_dim)
        self.delta_proj = nn.Linear(model_dim, model_dim)
        self.drop = nn.Dropout(dropout)
        nn.init.normal_(self.type_embedding, mean=0.0, std=0.02)
        nn.init.zeros_(self.delta_proj.weight)
        nn.init.zeros_(self.delta_proj.bias)

    def forward(self, tokens: torch.Tensor, confidence: torch.Tensor):
        # tokens: [B, T, D]; confidence: [B, T] in [0, 1].
        conf = torch.clamp(confidence.to(device=tokens.device, dtype=tokens.dtype), 0.0, 1.0)
        x = tokens + self.type_embedding[:, :tokens.shape[1], :] + self.confidence_embedding(conf.unsqueeze(-1))
        x = self.input_norm(x)
        last_attn = None
        for block in self.blocks:
            x, last_attn = block(x, conf)
        delta = self.delta_proj(self.drop(self.output_norm(x)))
        refined = tokens + self.adapter_scale * delta
        return refined, delta, last_attn

class TaskBv41_LowDimROIConservativeCorrection(nn.Module):
    def __init__(
        self,
        context_dim: int,
        csf_dim: int,
        mri_dim: int,
        fdg_dim: int,
        abeta_dim: int,
        quality_dim: int,
        model_dim: int = 64,
        dropout: float = 0.2,
        csf_gate_bias_init: float = 0.0,
        image_gate_bias_init: float = -2.5,
        max_abs_delta_csf: float = 3.0,
        max_abs_delta_img: float = 1.0,
        csf_image_tradeoff: float = 0.50,
        joint_img_tradeoff: float = 0.25,
        min_image_scale_when_csf: float = 0.35,
        use_horizon_gate: bool = True,
        horizon_gate_min_scale: float = 0.25,
        horizon_gate_max_scale: float = 1.00,
        horizon_gate_start_months: float = 12.0,
        horizon_gate_end_months: float = 36.0,
        short_horizon_cap_months: float = 18.0,
        mid_horizon_cap_months: float = 30.0,
        short_horizon_final_cap: float = 0.75,
        mid_horizon_final_cap: float = 1.50,
        long_horizon_final_cap: float = 3.00,
        use_transformer_adapter: bool = True,
        transformer_layers: int = 1,
        transformer_heads: int = 4,
        transformer_ffn_dim: int = 128,
        transformer_dropout: Optional[float] = None,
        transformer_adapter_scale: float = 0.25,
        use_modality_shortcut: bool = True,
        shortcut_scale_csf: float = 1.0,
        shortcut_scale_mri: float = 0.8,
        shortcut_scale_fdg: float = 0.6,
        shortcut_scale_abeta: float = 0.4,
        historical_shortcut_scale: float = 0.50,
        shortcut_gate_bias_init: float = -1.0,
    ):
        super().__init__()
        self.model_dim = model_dim
        self.max_abs_delta_csf = float(max_abs_delta_csf)
        self.max_abs_delta_img = float(max_abs_delta_img)
        self.max_abs_delta_img_per_mod = float(max_abs_delta_img) / 3.0
        self.csf_image_tradeoff = float(csf_image_tradeoff)
        self.joint_img_tradeoff = float(joint_img_tradeoff)
        self.min_image_scale_when_csf = float(min_image_scale_when_csf)
        self.use_horizon_gate = bool(use_horizon_gate)
        self.horizon_gate_min_scale = float(horizon_gate_min_scale)
        self.horizon_gate_max_scale = float(horizon_gate_max_scale)
        self.horizon_gate_start_months = float(horizon_gate_start_months)
        self.horizon_gate_end_months = float(horizon_gate_end_months)
        self.short_horizon_cap_months = float(short_horizon_cap_months)
        self.mid_horizon_cap_months = float(mid_horizon_cap_months)
        self.short_horizon_final_cap = float(short_horizon_final_cap)
        self.mid_horizon_final_cap = float(mid_horizon_final_cap)
        self.long_horizon_final_cap = float(long_horizon_final_cap)
        self.use_transformer_adapter = bool(use_transformer_adapter)
        self.transformer_adapter_scale = float(transformer_adapter_scale)
        self.use_modality_shortcut = bool(use_modality_shortcut)
        self.shortcut_scale_csf = float(shortcut_scale_csf)
        self.shortcut_scale_mri = float(shortcut_scale_mri)
        self.shortcut_scale_fdg = float(shortcut_scale_fdg)
        self.shortcut_scale_abeta = float(shortcut_scale_abeta)
        self.historical_shortcut_scale = float(historical_shortcut_scale)
        self.shortcut_gate_bias_init = float(shortcut_gate_bias_init)
        if self.horizon_gate_max_scale < self.horizon_gate_min_scale:
            self.horizon_gate_max_scale = self.horizon_gate_min_scale
        if self.horizon_gate_end_months <= self.horizon_gate_start_months:
            self.horizon_gate_end_months = self.horizon_gate_start_months + 1.0
        if self.mid_horizon_cap_months <= self.short_horizon_cap_months:
            self.mid_horizon_cap_months = self.short_horizon_cap_months + 1.0
        self.short_horizon_final_cap = max(float(self.short_horizon_final_cap), 1e-6)
        self.mid_horizon_final_cap = max(float(self.mid_horizon_final_cap), self.short_horizon_final_cap)
        self.long_horizon_final_cap = max(float(self.long_horizon_final_cap), self.mid_horizon_final_cap)

        self.context_encoder = MLP(context_dim, model_dim, model_dim, dropout, activation='gelu')
        self.csf_encoder = MLP(csf_dim, model_dim, model_dim, dropout, activation='gelu')
        # Keep the original modality-level encoders for the gated residual heads
        # and v8.0 shortcut path; v8.3 adds ROI-token encoders only inside the
        # cross-modal adapter.
        self.mri_dim = int(mri_dim)
        self.fdg_dim = int(fdg_dim)
        self.abeta_dim = int(abeta_dim)
        self.mri_encoder = MLP(mri_dim, model_dim, model_dim, dropout, activation='gelu')
        self.fdg_encoder = MLP(fdg_dim, model_dim, model_dim, dropout, activation='gelu')
        self.abeta_encoder = MLP(abeta_dim, model_dim, model_dim, dropout, activation='gelu')
        self.quality_encoder = MLP(quality_dim, model_dim, model_dim, dropout, activation='gelu')
        self.horizon_encoder = MLP(3, model_dim, model_dim, dropout, activation='gelu')

        # v8.3 ROI-token image encoders. Each scalar ROI value becomes a token and
        # receives both ROI-index and modality embeddings before entering the
        # confidence-aware Transformer.
        self.mri_roi_encoder = MLP(1, model_dim, model_dim, dropout, activation='gelu')
        self.fdg_roi_encoder = MLP(1, model_dim, model_dim, dropout, activation='gelu')
        self.abeta_roi_encoder = MLP(1, model_dim, model_dim, dropout, activation='gelu')
        self.mri_roi_embedding = nn.Parameter(torch.zeros(1, self.mri_dim, model_dim))
        self.fdg_roi_embedding = nn.Parameter(torch.zeros(1, self.fdg_dim, model_dim))
        self.abeta_roi_embedding = nn.Parameter(torch.zeros(1, self.abeta_dim, model_dim))
        self.mri_modality_embedding = nn.Parameter(torch.zeros(1, 1, model_dim))
        self.fdg_modality_embedding = nn.Parameter(torch.zeros(1, 1, model_dim))
        self.abeta_modality_embedding = nn.Parameter(torch.zeros(1, 1, model_dim))
        self.mri_roi_pool_score = nn.Linear(model_dim, 1)
        self.fdg_roi_pool_score = nn.Linear(model_dim, 1)
        self.abeta_roi_pool_score = nn.Linear(model_dim, 1)
        for emb in [self.mri_roi_embedding, self.fdg_roi_embedding, self.abeta_roi_embedding,
                    self.mri_modality_embedding, self.fdg_modality_embedding, self.abeta_modality_embedding]:
            if emb.numel() > 0:
                nn.init.normal_(emb, mean=0.0, std=0.02)

        adapter_dropout = dropout if transformer_dropout is None else float(transformer_dropout)
        roi_num_tokens = 4 + self.mri_dim + self.fdg_dim + self.abeta_dim
        self.transformer_adapter = ROITokenizedCrossModalTransformerAdapter(
            model_dim=model_dim,
            num_tokens=roi_num_tokens,
            num_layers=transformer_layers,
            num_heads=transformer_heads,
            ffn_dim=transformer_ffn_dim,
            dropout=adapter_dropout,
            adapter_scale=transformer_adapter_scale,
        ) if self.use_transformer_adapter else None

        aux_dim = 5
        self.mri_attention = ContextGuidedFeatureAttention(model_dim, aux_dim=aux_dim, dropout=dropout)
        self.fdg_attention = ContextGuidedFeatureAttention(model_dim, aux_dim=aux_dim, dropout=dropout)
        self.abeta_attention = ContextGuidedFeatureAttention(model_dim, aux_dim=aux_dim, dropout=dropout)

        self.csf_gate_head = ScalarHead(model_dim * 2 + 1, model_dim, dropout, bias_init=csf_gate_bias_init)
        self.mri_gate_head = ScalarHead(model_dim * 2 + aux_dim, model_dim, dropout, bias_init=image_gate_bias_init)
        self.fdg_gate_head = ScalarHead(model_dim * 2 + aux_dim, model_dim, dropout, bias_init=image_gate_bias_init)
        self.abeta_gate_head = ScalarHead(model_dim * 2 + aux_dim, model_dim, dropout, bias_init=image_gate_bias_init)

        self.csf_delta_head = ScalarHead(model_dim * 2, model_dim, dropout, bias_init=0.0)
        self.mri_delta_head = ScalarHead(model_dim * 2 + 4, model_dim, dropout, bias_init=0.0)
        self.fdg_delta_head = ScalarHead(model_dim * 2 + 4, model_dim, dropout, bias_init=0.0)
        self.abeta_delta_head = ScalarHead(model_dim * 2 + 4, model_dim, dropout, bias_init=0.0)

        # v8.0 modality-preserving shortcut adapters.
        # These adapters receive the modality-specific encoder outputs before the
        # cross-modal Transformer. The shortcut deltas are zero-initialized and
        # are added only as gated, small supplemental residuals after the original
        # v5.2 gate/delta heads. Therefore epoch 0 starts from the v5.2 behavior.
        self.csf_shortcut_gate_head = ScalarHead(model_dim * 2 + 1, model_dim, dropout, bias_init=shortcut_gate_bias_init)
        self.mri_shortcut_gate_head = ScalarHead(model_dim * 2 + aux_dim, model_dim, dropout, bias_init=shortcut_gate_bias_init)
        self.fdg_shortcut_gate_head = ScalarHead(model_dim * 2 + aux_dim, model_dim, dropout, bias_init=shortcut_gate_bias_init)
        self.abeta_shortcut_gate_head = ScalarHead(model_dim * 2 + aux_dim, model_dim, dropout, bias_init=shortcut_gate_bias_init)

        self.csf_shortcut_head = ZeroInitScalarHead(model_dim * 2, model_dim, dropout)
        self.mri_shortcut_head = ZeroInitScalarHead(model_dim * 2 + 4, model_dim, dropout)
        self.fdg_shortcut_head = ZeroInitScalarHead(model_dim * 2 + 4, model_dim, dropout)
        self.abeta_shortcut_head = ZeroInitScalarHead(model_dim * 2 + 4, model_dim, dropout)

    def _build_modality_aux(self, has_mod, rel, sal, gapn, n_img_norm):
        return torch.cat([has_mod, rel, sal, gapn, n_img_norm], dim=-1)

    def _aggregate_quality(self, has_mod, rel, sal, gapn):
        denom = torch.clamp(has_mod.sum(dim=1, keepdim=True), min=1.0)
        img_rel = torch.sum(rel * has_mod, dim=1, keepdim=True) / denom
        img_sal = torch.sum(sal * has_mod, dim=1, keepdim=True) / denom
        img_gap = torch.sum(gapn * has_mod, dim=1, keepdim=True) / denom
        return img_rel, img_sal, img_gap

    def _image_shortcut_source_scale(self, quality: torch.Tensor, rel: torch.Tensor, has_mod: torch.Tensor) -> torch.Tensor:
        """Current-vs-historical source scale for v8.0 image shortcuts.

        quality columns follow v5.2: [has_mri/fdg/abeta, reliability, salience, gap,
        n_img_norm, has_current(3), has_history(3), history_conf(3)]. If an older
        feature table lacks these columns, fall back to reliability only.
        Historical-only image evidence is intentionally weaker than current imaging.
        """
        if quality.shape[1] >= 22:
            has_current = quality[:, 13:16]
            has_history = quality[:, 16:19]
            hist_conf = quality[:, 19:22]
            current_scale = torch.clamp(has_current, 0.0, 1.0)
            hist_only = torch.clamp(has_history * (1.0 - has_current), 0.0, 1.0)
            hist_scale = self.historical_shortcut_scale * torch.clamp(hist_conf, 0.0, 1.0) * hist_only
            source_scale = torch.clamp(current_scale + hist_scale, 0.0, 1.0)
            return source_scale * torch.clamp(has_mod, 0.0, 1.0)
        return torch.clamp(rel, 0.0, 1.0) * torch.clamp(has_mod, 0.0, 1.0)

    def _compute_horizon_scale(self, horizon_months: Optional[torch.Tensor], reference: torch.Tensor) -> torch.Tensor:
        """
        Deterministic horizon-aware correction gate.

        The residual correction is intentionally damped for short horizons, where the
        ADAS-only backbone is usually strongest, and is gradually released for longer
        horizons where multimodal pathology/atrophy signals are more useful.
        """
        B = reference.shape[0]
        if (not self.use_horizon_gate) or horizon_months is None:
            return torch.ones(B, 1, device=reference.device, dtype=reference.dtype)

        h = horizon_months.to(device=reference.device, dtype=reference.dtype)
        if h.dim() == 1:
            h = h.unsqueeze(-1)
        if h.shape[-1] != 1:
            h = h.reshape(B, 1)

        denom = max(self.horizon_gate_end_months - self.horizon_gate_start_months, 1e-6)
        frac = torch.clamp((h - self.horizon_gate_start_months) / denom, 0.0, 1.0)
        scale = self.horizon_gate_min_scale + (self.horizon_gate_max_scale - self.horizon_gate_min_scale) * frac
        return torch.clamp(scale, min=self.horizon_gate_min_scale, max=self.horizon_gate_max_scale)

    def _compute_horizon_final_cap(self, horizon_months: Optional[torch.Tensor], reference: torch.Tensor) -> torch.Tensor:
        """Horizon-specific absolute cap for the final residual correction.

        v9.3 keeps the v5.2-style short-horizon conservative behavior: 12m/18m
        corrections are allowed only as small residual refinements, while mid/long
        horizons keep larger correction capacity for endpoint and slope gains.
        """
        B = reference.shape[0]
        if horizon_months is None:
            return torch.full((B, 1), float(self.long_horizon_final_cap), device=reference.device, dtype=reference.dtype)
        h = horizon_months.to(device=reference.device, dtype=reference.dtype)
        if h.dim() == 1:
            h = h.unsqueeze(-1)
        if h.shape[-1] != 1:
            h = h.reshape(B, 1)
        short_cap = torch.full_like(h, float(self.short_horizon_final_cap))
        mid_cap = torch.full_like(h, float(self.mid_horizon_final_cap))
        long_cap = torch.full_like(h, float(self.long_horizon_final_cap))
        return torch.where(h <= float(self.short_horizon_cap_months), short_cap, torch.where(h <= float(self.mid_horizon_cap_months), mid_cap, long_cap))

    def _build_horizon_features(self, horizon_months: Optional[torch.Tensor], reference: torch.Tensor) -> torch.Tensor:
        B = reference.shape[0]
        if horizon_months is None:
            h = torch.zeros(B, 1, device=reference.device, dtype=reference.dtype)
        else:
            h = horizon_months.to(device=reference.device, dtype=reference.dtype)
            if h.dim() == 1:
                h = h.unsqueeze(-1)
            if h.shape[-1] != 1:
                h = h.reshape(B, 1)
        h_years = h / 12.0
        h_log = torch.log1p(torch.clamp(h, min=0.0)) / math.log(61.0)
        return torch.cat([h / 60.0, h_years / 5.0, h_log], dim=-1)

    def _image_roi_confidence(self, quality: torch.Tensor, rel: torch.Tensor, has_mod: torch.Tensor) -> torch.Tensor:
        """Return modality-level confidence for ROI tokens: current=1, historical=history_conf, missing=0."""
        if quality.shape[1] >= 22:
            has_current = torch.clamp(quality[:, 13:16], 0.0, 1.0)
            has_history = torch.clamp(quality[:, 16:19], 0.0, 1.0)
            hist_conf = torch.clamp(quality[:, 19:22], 0.0, 1.0)
            hist_only = has_history * (1.0 - has_current)
            conf = torch.clamp(has_current + hist_only * hist_conf, 0.0, 1.0)
        else:
            conf = torch.clamp(rel, 0.0, 1.0)
        return conf * torch.clamp(has_mod, 0.0, 1.0)

    def _build_roi_tokens(
        self,
        values: torch.Tensor,
        confidence: torch.Tensor,
        encoder: nn.Module,
        roi_embedding: torch.Tensor,
        modality_embedding: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = values.shape[0]
        R = values.shape[1] if values.dim() > 1 else 0
        if R == 0:
            empty_tok = values.new_zeros(B, 0, self.model_dim)
            empty_conf = values.new_zeros(B, 0)
            return empty_tok, empty_conf
        conf = torch.clamp(confidence, 0.0, 1.0).reshape(B, 1).expand(B, R)
        flat_values = values.reshape(B * R, 1)
        tok = encoder(flat_values).reshape(B, R, self.model_dim)
        # Missing ROI tokens keep only learned identity embeddings, but they have
        # confidence 0 so they are suppressed as keys/values and excluded from pooling.
        tok = tok * conf.unsqueeze(-1) + roi_embedding[:, :R, :] + modality_embedding
        return tok, conf

    def _masked_roi_pool(
        self,
        roi_tokens: torch.Tensor,
        roi_conf: torch.Tensor,
        score_head: nn.Module,
        present: torch.Tensor,
    ) -> torch.Tensor:
        B = roi_tokens.shape[0]
        R = roi_tokens.shape[1]
        if R == 0:
            return roi_tokens.new_zeros(B, self.model_dim)
        conf = torch.clamp(roi_conf, 0.0, 1.0)
        scores = score_head(roi_tokens).squeeze(-1)
        scores = scores - scores.max(dim=1, keepdim=True).values
        raw_w = torch.exp(scores) * conf
        denom = raw_w.sum(dim=1, keepdim=True)
        weights = raw_w / torch.clamp(denom, min=1e-6)
        pooled = torch.sum(roi_tokens * weights.unsqueeze(-1), dim=1)
        valid = (denom > 1e-6).to(dtype=roi_tokens.dtype)
        return pooled * valid * present

    def _group_delta_norm(self, delta_norm: torch.Tensor, sl: slice, conf: torch.Tensor) -> torch.Tensor:
        if sl.start == sl.stop:
            return delta_norm.new_zeros(delta_norm.shape[0])
        g = delta_norm[:, sl]
        c = torch.clamp(conf, 0.0, 1.0)
        denom = c.sum(dim=1)
        return (g * c).sum(dim=1) / torch.clamp(denom, min=1e-6)

    def _apply_transformer_adapter(self, ctx, csf_feat, mri_feat, fdg_feat, abeta_feat, quality, horizon_months, has_csf, has_mri, has_fdg, has_abeta, y_base, mri_raw=None, fdg_raw=None, abeta_raw=None):
        if self.transformer_adapter is None:
            B = ctx.shape[0]
            z = torch.zeros(B, device=ctx.device, dtype=ctx.dtype)
            return ctx, csf_feat, mri_feat, fdg_feat, abeta_feat, {
                'adapter_context_to_ctx': z, 'adapter_context_to_csf': z, 'adapter_context_to_mri': z,
                'adapter_context_to_fdg': z, 'adapter_context_to_abeta': z, 'adapter_context_to_quality': z,
                'adapter_context_to_horizon': z, 'adapter_delta_ctx_norm': z, 'adapter_delta_csf_norm': z,
                'adapter_delta_mri_norm': z, 'adapter_delta_fdg_norm': z, 'adapter_delta_abeta_norm': z,
                'adapter_delta_quality_norm': z, 'adapter_delta_horizon_norm': z,
            }

        quality_feat = self.quality_encoder(quality)
        horizon_feat = self.horizon_encoder(self._build_horizon_features(horizon_months, y_base))
        if mri_raw is None:
            mri_raw = torch.zeros(ctx.shape[0], self.mri_dim, device=ctx.device, dtype=ctx.dtype)
        if fdg_raw is None:
            fdg_raw = torch.zeros(ctx.shape[0], self.fdg_dim, device=ctx.device, dtype=ctx.dtype)
        if abeta_raw is None:
            abeta_raw = torch.zeros(ctx.shape[0], self.abeta_dim, device=ctx.device, dtype=ctx.dtype)

        has_mod = quality[:, 0:3]
        rel = quality[:, 3:6]
        roi_conf_mod = self._image_roi_confidence(quality, rel, has_mod)
        mri_roi_tok, mri_roi_conf = self._build_roi_tokens(
            mri_raw, roi_conf_mod[:, 0:1], self.mri_roi_encoder, self.mri_roi_embedding, self.mri_modality_embedding
        )
        fdg_roi_tok, fdg_roi_conf = self._build_roi_tokens(
            fdg_raw, roi_conf_mod[:, 1:2], self.fdg_roi_encoder, self.fdg_roi_embedding, self.fdg_modality_embedding
        )
        abeta_roi_tok, abeta_roi_conf = self._build_roi_tokens(
            abeta_raw, roi_conf_mod[:, 2:3], self.abeta_roi_encoder, self.abeta_roi_embedding, self.abeta_modality_embedding
        )

        csf_tok = csf_feat * has_csf
        base_tokens = torch.stack([ctx, csf_tok, quality_feat, horizon_feat], dim=1)
        tokens = torch.cat([base_tokens, mri_roi_tok, fdg_roi_tok, abeta_roi_tok], dim=1)
        ones = torch.ones_like(has_csf)
        confidence = torch.cat([ones, has_csf, ones, ones, mri_roi_conf, fdg_roi_conf, abeta_roi_conf], dim=1)
        refined, delta, attn = self.transformer_adapter(tokens, confidence)

        idx_ctx = 0
        idx_csf = 1
        idx_quality = 2
        idx_horizon = 3
        mri_start = 4
        mri_end = mri_start + self.mri_dim
        fdg_start = mri_end
        fdg_end = fdg_start + self.fdg_dim
        abeta_start = fdg_end
        abeta_end = abeta_start + self.abeta_dim

        ctx_new = refined[:, idx_ctx, :]
        csf_new = refined[:, idx_csf, :] * has_csf
        # Pool ROI-level Transformer updates back to the original modality-level
        # features. This keeps the downstream gate residual heads unchanged and
        # preserves the zero-init no-op behavior: at initialization, refined ROI
        # tokens equal input ROI tokens, so the pooled update is exactly zero.
        mri_update = self._masked_roi_pool(refined[:, mri_start:mri_end, :] - mri_roi_tok, mri_roi_conf, self.mri_roi_pool_score, has_mri)
        fdg_update = self._masked_roi_pool(refined[:, fdg_start:fdg_end, :] - fdg_roi_tok, fdg_roi_conf, self.fdg_roi_pool_score, has_fdg)
        abeta_update = self._masked_roi_pool(refined[:, abeta_start:abeta_end, :] - abeta_roi_tok, abeta_roi_conf, self.abeta_roi_pool_score, has_abeta)
        mri_new = mri_feat * has_mri + mri_update
        fdg_new = fdg_feat * has_fdg + fdg_update
        abeta_new = abeta_feat * has_abeta + abeta_update

        B = ctx.shape[0]
        T = tokens.shape[1]
        if attn is None:
            context_attn = torch.zeros(B, T, device=ctx.device, dtype=ctx.dtype)
        else:
            context_attn = attn[:, idx_ctx, :]
        delta_norm = torch.sqrt(torch.mean(delta.pow(2), dim=-1) + 1e-8)
        mri_sl = slice(mri_start, mri_end)
        fdg_sl = slice(fdg_start, fdg_end)
        abeta_sl = slice(abeta_start, abeta_end)
        diag = {
            'adapter_context_to_ctx': context_attn[:, idx_ctx],
            'adapter_context_to_csf': context_attn[:, idx_csf],
            'adapter_context_to_mri': context_attn[:, mri_sl].sum(dim=1) if self.mri_dim > 0 else torch.zeros(B, device=ctx.device, dtype=ctx.dtype),
            'adapter_context_to_fdg': context_attn[:, fdg_sl].sum(dim=1) if self.fdg_dim > 0 else torch.zeros(B, device=ctx.device, dtype=ctx.dtype),
            'adapter_context_to_abeta': context_attn[:, abeta_sl].sum(dim=1) if self.abeta_dim > 0 else torch.zeros(B, device=ctx.device, dtype=ctx.dtype),
            'adapter_context_to_quality': context_attn[:, idx_quality],
            'adapter_context_to_horizon': context_attn[:, idx_horizon],
            'adapter_delta_ctx_norm': delta_norm[:, idx_ctx],
            'adapter_delta_csf_norm': delta_norm[:, idx_csf],
            'adapter_delta_mri_norm': self._group_delta_norm(delta_norm, mri_sl, mri_roi_conf),
            'adapter_delta_fdg_norm': self._group_delta_norm(delta_norm, fdg_sl, fdg_roi_conf),
            'adapter_delta_abeta_norm': self._group_delta_norm(delta_norm, abeta_sl, abeta_roi_conf),
            'adapter_delta_quality_norm': delta_norm[:, idx_quality],
            'adapter_delta_horizon_norm': delta_norm[:, idx_horizon],
        }
        return ctx_new, csf_new, mri_new, fdg_new, abeta_new, diag

    def forward(self, context, csf, mri, fdg, abeta, quality, y_base, has_csf, has_image, horizon_months=None):
        has_mod = quality[:, 0:3]
        rel = quality[:, 3:6]
        sal = quality[:, 6:9]
        gapn = quality[:, 9:12]
        n_img_norm = quality[:, 12:13]

        has_mri = has_mod[:, 0:1]
        has_fdg = has_mod[:, 1:2]
        has_abeta = has_mod[:, 2:3]

        rel_mri = rel[:, 0:1]
        rel_fdg = rel[:, 1:2]
        rel_abeta = rel[:, 2:3]

        sal_mri = sal[:, 0:1]
        sal_fdg = sal[:, 1:2]
        sal_abeta = sal[:, 2:3]

        gap_mri = gapn[:, 0:1]
        gap_fdg = gapn[:, 1:2]
        gap_abeta = gapn[:, 2:3]

        ctx = self.context_encoder(context)
        csf_feat = self.csf_encoder(csf)
        mri_feat = self.mri_encoder(mri)
        fdg_feat = self.fdg_encoder(fdg)
        abeta_feat = self.abeta_encoder(abeta)

        # v8.0 shortcut taps: preserve pre-Transformer modality-specific evidence.
        # These tensors are not directly added to output; they only feed zero-init,
        # gated supplemental shortcut heads after the original residual heads.
        ctx_pre = ctx
        csf_feat_pre = csf_feat * has_csf
        mri_feat_pre = mri_feat * has_mri
        fdg_feat_pre = fdg_feat * has_fdg
        abeta_feat_pre = abeta_feat * has_abeta

        ctx, csf_feat, mri_feat, fdg_feat, abeta_feat, adapter_diag = self._apply_transformer_adapter(
            ctx=ctx,
            csf_feat=csf_feat,
            mri_feat=mri_feat,
            fdg_feat=fdg_feat,
            abeta_feat=abeta_feat,
            quality=quality,
            horizon_months=horizon_months,
            has_csf=has_csf,
            has_mri=has_mri,
            has_fdg=has_fdg,
            has_abeta=has_abeta,
            y_base=y_base,
            mri_raw=mri,
            fdg_raw=fdg,
            abeta_raw=abeta,
        )

        aux_mri = self._build_modality_aux(has_mri, rel_mri, sal_mri, gap_mri, n_img_norm)
        aux_fdg = self._build_modality_aux(has_fdg, rel_fdg, sal_fdg, gap_fdg, n_img_norm)
        aux_abeta = self._build_modality_aux(has_abeta, rel_abeta, sal_abeta, gap_abeta, n_img_norm)

        mri_refined, _, attn_mri = self.mri_attention(ctx, mri_feat, aux_mri, has_mri)
        fdg_refined, _, attn_fdg = self.fdg_attention(ctx, fdg_feat, aux_fdg, has_fdg)
        abeta_refined, _, attn_abeta = self.abeta_attention(ctx, abeta_feat, aux_abeta, has_abeta)

        gate_csf = torch.sigmoid(self.csf_gate_head(torch.cat([ctx, csf_feat, has_csf], dim=-1))) * has_csf
        gate_mri = torch.sigmoid(self.mri_gate_head(torch.cat([ctx, mri_refined, aux_mri], dim=-1))) * has_mri * torch.clamp(rel_mri, 0.0, 1.0)
        gate_fdg = torch.sigmoid(self.fdg_gate_head(torch.cat([ctx, fdg_refined, aux_fdg], dim=-1))) * has_fdg * torch.clamp(rel_fdg, 0.0, 1.0)
        gate_abeta = torch.sigmoid(self.abeta_gate_head(torch.cat([ctx, abeta_refined, aux_abeta], dim=-1))) * has_abeta * torch.clamp(rel_abeta, 0.0, 1.0)

        delta_csf = self.max_abs_delta_csf * torch.tanh(self.csf_delta_head(torch.cat([ctx, csf_feat], dim=-1)))
        delta_mri = self.max_abs_delta_img_per_mod * torch.tanh(self.mri_delta_head(torch.cat([ctx, mri_refined, rel_mri, sal_mri, gap_mri, n_img_norm], dim=-1)))
        delta_fdg = self.max_abs_delta_img_per_mod * torch.tanh(self.fdg_delta_head(torch.cat([ctx, fdg_refined, rel_fdg, sal_fdg, gap_fdg, n_img_norm], dim=-1)))
        delta_abeta = self.max_abs_delta_img_per_mod * torch.tanh(self.abeta_delta_head(torch.cat([ctx, abeta_refined, rel_abeta, sal_abeta, gap_abeta, n_img_norm], dim=-1)))

        image_shortcut_source_scale = self._image_shortcut_source_scale(quality, rel, has_mod)
        mri_shortcut_source_scale = image_shortcut_source_scale[:, 0:1]
        fdg_shortcut_source_scale = image_shortcut_source_scale[:, 1:2]
        abeta_shortcut_source_scale = image_shortcut_source_scale[:, 2:3]

        if self.use_modality_shortcut:
            shortcut_gate_csf = torch.sigmoid(self.csf_shortcut_gate_head(torch.cat([ctx, csf_feat_pre, has_csf], dim=-1))) * has_csf
            shortcut_gate_mri = torch.sigmoid(self.mri_shortcut_gate_head(torch.cat([ctx, mri_feat_pre, aux_mri], dim=-1))) * has_mri * mri_shortcut_source_scale
            shortcut_gate_fdg = torch.sigmoid(self.fdg_shortcut_gate_head(torch.cat([ctx, fdg_feat_pre, aux_fdg], dim=-1))) * has_fdg * fdg_shortcut_source_scale
            shortcut_gate_abeta = torch.sigmoid(self.abeta_shortcut_gate_head(torch.cat([ctx, abeta_feat_pre, aux_abeta], dim=-1))) * has_abeta * abeta_shortcut_source_scale

            delta_shortcut_csf = self.shortcut_scale_csf * torch.tanh(self.csf_shortcut_head(torch.cat([ctx_pre, csf_feat_pre], dim=-1)))
            delta_shortcut_mri = self.shortcut_scale_mri * torch.tanh(self.mri_shortcut_head(torch.cat([ctx_pre, mri_feat_pre, rel_mri, sal_mri, gap_mri, n_img_norm], dim=-1)))
            delta_shortcut_fdg = self.shortcut_scale_fdg * torch.tanh(self.fdg_shortcut_head(torch.cat([ctx_pre, fdg_feat_pre, rel_fdg, sal_fdg, gap_fdg, n_img_norm], dim=-1)))
            delta_shortcut_abeta = self.shortcut_scale_abeta * torch.tanh(self.abeta_shortcut_head(torch.cat([ctx_pre, abeta_feat_pre, rel_abeta, sal_abeta, gap_abeta, n_img_norm], dim=-1)))
        else:
            z = torch.zeros_like(gate_csf)
            shortcut_gate_csf = z
            shortcut_gate_mri = z
            shortcut_gate_fdg = z
            shortcut_gate_abeta = z
            delta_shortcut_csf = z
            delta_shortcut_mri = z
            delta_shortcut_fdg = z
            delta_shortcut_abeta = z

        csf_strength = torch.clamp(gate_csf * (torch.abs(delta_csf) / max(self.max_abs_delta_csf, 1e-6)), 0.0, 1.0)
        joint_present = has_csf * has_image
        image_budget_from_csf = 1.0 - joint_present * self.csf_image_tradeoff * csf_strength
        image_budget_from_csf = torch.clamp(image_budget_from_csf, min=self.min_image_scale_when_csf, max=1.0)

        gate_mri = gate_mri * image_budget_from_csf
        gate_fdg = gate_fdg * image_budget_from_csf
        gate_abeta = gate_abeta * image_budget_from_csf

        corr_csf_main = gate_csf * delta_csf
        corr_mri_main = gate_mri * delta_mri
        corr_fdg_main = gate_fdg * delta_fdg
        corr_abeta_main = gate_abeta * delta_abeta

        shortcut_csf = gate_csf * shortcut_gate_csf * delta_shortcut_csf
        shortcut_mri = gate_mri * shortcut_gate_mri * delta_shortcut_mri
        shortcut_fdg = gate_fdg * shortcut_gate_fdg * delta_shortcut_fdg
        shortcut_abeta = gate_abeta * shortcut_gate_abeta * delta_shortcut_abeta

        corr_csf = corr_csf_main + shortcut_csf
        corr_mri = corr_mri_main + shortcut_mri
        corr_fdg = corr_fdg_main + shortcut_fdg
        corr_abeta = corr_abeta_main + shortcut_abeta

        joint_img_scale = 1.0 - joint_present * self.joint_img_tradeoff * torch.clamp(gate_csf, 0.0, 1.0)
        joint_img_scale = torch.clamp(joint_img_scale, min=self.min_image_scale_when_csf, max=1.0)
        corr_img_raw_main = corr_mri_main + corr_fdg_main + corr_abeta_main
        corr_img_raw_shortcut = shortcut_mri + shortcut_fdg + shortcut_abeta
        corr_img_raw = corr_img_raw_main + corr_img_raw_shortcut
        corr_img_main = corr_img_raw_main * joint_img_scale
        corr_img_shortcut = corr_img_raw_shortcut * joint_img_scale
        corr_img = corr_img_raw * joint_img_scale
        correction_raw_no_shortcut = corr_csf_main + corr_img_main
        correction_raw = corr_csf + corr_img
        shortcut_correction_raw = correction_raw - correction_raw_no_shortcut
        horizon_scale = self._compute_horizon_scale(horizon_months, y_base)
        final_correction_cap = self._compute_horizon_final_cap(horizon_months, y_base)
        correction_no_shortcut_uncapped = horizon_scale * correction_raw_no_shortcut
        correction_uncapped = horizon_scale * correction_raw
        correction_no_shortcut = torch.clamp(correction_no_shortcut_uncapped, min=-final_correction_cap, max=final_correction_cap)
        correction = torch.clamp(correction_uncapped, min=-final_correction_cap, max=final_correction_cap)
        shortcut_correction = correction - correction_no_shortcut
        corr_csf_scaled = horizon_scale * corr_csf
        corr_img_scaled = horizon_scale * corr_img
        correction_cap_abs_clip_amount = torch.abs(correction_uncapped - correction)
        y_pred_no_shortcut = y_base.unsqueeze(-1) + correction_no_shortcut
        y_pred = y_base.unsqueeze(-1) + correction

        img_rel, img_sal, img_gap = self._aggregate_quality(has_mod, rel, sal, gapn)
        gate_img = (gate_mri + gate_fdg + gate_abeta) / 3.0
        joint_overlap = joint_present * gate_csf * (gate_mri + gate_fdg + gate_abeta)

        return {
            'y_pred': y_pred.squeeze(-1),
            'y_pred_no_shortcut': y_pred_no_shortcut.squeeze(-1),
            'shortcut_correction': shortcut_correction.squeeze(-1),
            'shortcut_correction_raw': shortcut_correction_raw.squeeze(-1),
            'correction_raw_no_shortcut': correction_raw_no_shortcut.squeeze(-1),
            'gate_csf': gate_csf.squeeze(-1),
            'gate_img': gate_img.squeeze(-1),
            'gate_mri': gate_mri.squeeze(-1),
            'gate_fdg': gate_fdg.squeeze(-1),
            'gate_abeta': gate_abeta.squeeze(-1),
            'delta_csf': delta_csf.squeeze(-1),
            'delta_img': corr_img.squeeze(-1),
            'delta_mri': delta_mri.squeeze(-1),
            'delta_fdg': delta_fdg.squeeze(-1),
            'delta_abeta': delta_abeta.squeeze(-1),
            'shortcut_gate_csf': shortcut_gate_csf.squeeze(-1),
            'shortcut_gate_mri': shortcut_gate_mri.squeeze(-1),
            'shortcut_gate_fdg': shortcut_gate_fdg.squeeze(-1),
            'shortcut_gate_abeta': shortcut_gate_abeta.squeeze(-1),
            'delta_shortcut_csf': delta_shortcut_csf.squeeze(-1),
            'delta_shortcut_mri': delta_shortcut_mri.squeeze(-1),
            'delta_shortcut_fdg': delta_shortcut_fdg.squeeze(-1),
            'delta_shortcut_abeta': delta_shortcut_abeta.squeeze(-1),
            'shortcut_csf': shortcut_csf.squeeze(-1),
            'shortcut_mri': shortcut_mri.squeeze(-1),
            'shortcut_fdg': shortcut_fdg.squeeze(-1),
            'shortcut_abeta': shortcut_abeta.squeeze(-1),
            'corr_csf_main': corr_csf_main.squeeze(-1),
            'corr_img_main': corr_img_main.squeeze(-1),
            'corr_img_shortcut': corr_img_shortcut.squeeze(-1),
            'corr_csf': corr_csf.squeeze(-1),
            'corr_img': corr_img.squeeze(-1),
            'corr_img_raw': corr_img_raw.squeeze(-1),
            'corr_csf_scaled': corr_csf_scaled.squeeze(-1),
            'corr_img_scaled': corr_img_scaled.squeeze(-1),
            'correction_raw': correction_raw.squeeze(-1),
            'horizon_scale': horizon_scale.squeeze(-1),
            'final_correction_cap': final_correction_cap.squeeze(-1),
            'correction_uncapped': correction_uncapped.squeeze(-1),
            'correction_no_shortcut_uncapped': correction_no_shortcut_uncapped.squeeze(-1),
            'correction_cap_abs_clip_amount': correction_cap_abs_clip_amount.squeeze(-1),
            'corr_mri': corr_mri.squeeze(-1),
            'corr_fdg': corr_fdg.squeeze(-1),
            'corr_abeta': corr_abeta.squeeze(-1),
            'correction': correction.squeeze(-1),
            'attn_mri': attn_mri.squeeze(-1),
            'attn_fdg': attn_fdg.squeeze(-1),
            'attn_abeta': attn_abeta.squeeze(-1),
            'img_rel': img_rel.squeeze(-1),
            'img_sal': img_sal.squeeze(-1),
            'img_gap': img_gap.squeeze(-1),
            'mri_rel': rel_mri.squeeze(-1),
            'fdg_rel': rel_fdg.squeeze(-1),
            'abeta_rel': rel_abeta.squeeze(-1),
            'mri_sal': sal_mri.squeeze(-1),
            'fdg_sal': sal_fdg.squeeze(-1),
            'abeta_sal': sal_abeta.squeeze(-1),
            'mri_gap': gap_mri.squeeze(-1),
            'fdg_gap': gap_fdg.squeeze(-1),
            'abeta_gap': gap_abeta.squeeze(-1),
            'n_img_norm': n_img_norm.squeeze(-1),
            'csf_strength': csf_strength.squeeze(-1),
            'image_budget_from_csf': image_budget_from_csf.squeeze(-1),
            'joint_img_scale': joint_img_scale.squeeze(-1),
            'joint_overlap': joint_overlap.squeeze(-1),
            'mri_shortcut_source_scale': mri_shortcut_source_scale.squeeze(-1),
            'fdg_shortcut_source_scale': fdg_shortcut_source_scale.squeeze(-1),
            'abeta_shortcut_source_scale': abeta_shortcut_source_scale.squeeze(-1),
            'shortcut_l2_value': (shortcut_csf.pow(2) + shortcut_mri.pow(2) + shortcut_fdg.pow(2) + shortcut_abeta.pow(2)).squeeze(-1),
            **adapter_diag,
        }


def weighted_mse(y_pred, y_true, sample_weight):
    se = (y_pred - y_true) ** 2
    return torch.sum(sample_weight * se) / torch.clamp(sample_weight.sum(), min=1.0)


def weighted_mean(values: torch.Tensor, sample_weight: torch.Tensor) -> torch.Tensor:
    return torch.sum(sample_weight * values) / torch.clamp(sample_weight.sum(), min=1.0)


def safe_correction_loss(y_pred, y_base, y_true, sample_weight, margin: float = 0.0):
    """Penalize corrected predictions that are worse than the backbone.

    For each sample, the penalty is active only when:
        |y_corrected - y_true| > |y_base - y_true| - margin

    With margin=0, any harmful correction is penalized. A small positive margin
    makes the penalty slightly stricter; a negative margin allows a tolerance band.
    """
    base_abs_error = torch.abs(y_base - y_true)
    corr_abs_error = torch.abs(y_pred - y_true)
    per_sample = torch.relu(corr_abs_error - base_abs_error + float(margin))
    return weighted_mean(per_sample, sample_weight), base_abs_error, corr_abs_error, per_sample


def residual_direction_loss(y_pred, y_base, y_true, sample_weight, residual_threshold: float = 1.0):
    """Penalize corrections that move opposite to the true backbone residual direction.

    True residual is y_true - y_base. Final correction is y_pred - y_base.
    A correction is directionally wrong when residual_true * correction < 0.
    The loss is only active when |residual_true| exceeds residual_threshold,
    because direction is noisy when the backbone residual is very small.
    """
    residual_true = y_true - y_base
    correction = y_pred - y_base
    eligible = (torch.abs(residual_true) > float(residual_threshold)).float()
    per_sample = torch.relu(-residual_true * correction) * eligible
    effective_weight = sample_weight * eligible
    denom = torch.clamp(effective_weight.sum(), min=1.0)
    loss = torch.sum(effective_weight * per_sample) / denom
    sign_agree = ((residual_true * correction) > 0.0).float() * eligible
    sign_wrong = ((residual_true * correction) < 0.0).float() * eligible
    return loss, residual_true, correction, eligible, per_sample, sign_agree, sign_wrong


def run_correction_epoch(model, loader, optimizer, device, gate_l1: float, image_gate_penalty: float, delta_l2: float, csf_image_overlap_penalty: float, csf_image_corr_penalty: float, safe_correction_loss_weight: float, safe_correction_margin: float, short_horizon_safe_loss_weight: float, short_horizon_safe_months: float, direction_loss_weight: float, direction_residual_threshold: float, shortcut_l2_weight: float, shortcut_safe_loss_weight: float, shortcut_safe_margin: float, train: bool):
    model.train() if train else model.eval()
    total_loss, total_count = 0.0, 0
    all_true, all_pred = [], []
    stats_rows = []

    stat_keys = [
        'y_pred_no_shortcut',
        'gate_csf', 'gate_img', 'gate_mri', 'gate_fdg', 'gate_abeta',
        'shortcut_gate_csf', 'shortcut_gate_mri', 'shortcut_gate_fdg', 'shortcut_gate_abeta',
        'delta_shortcut_csf', 'delta_shortcut_mri', 'delta_shortcut_fdg', 'delta_shortcut_abeta',
        'shortcut_csf', 'shortcut_mri', 'shortcut_fdg', 'shortcut_abeta',
        'shortcut_correction', 'shortcut_correction_raw', 'correction_raw_no_shortcut', 'shortcut_l2_value',
        'corr_csf_main', 'corr_img_main', 'corr_img_shortcut',
        'corr_csf', 'corr_img', 'corr_csf_scaled', 'corr_img_scaled', 'correction_raw', 'horizon_scale',
        'final_correction_cap', 'correction_uncapped', 'correction_no_shortcut_uncapped', 'correction_cap_abs_clip_amount',
        'corr_mri', 'corr_fdg', 'corr_abeta', 'correction',
        'attn_mri', 'attn_fdg', 'attn_abeta',
        'img_rel', 'img_sal', 'img_gap',
        'mri_rel', 'fdg_rel', 'abeta_rel',
        'mri_sal', 'fdg_sal', 'abeta_sal',
        'mri_gap', 'fdg_gap', 'abeta_gap',
        'csf_strength', 'image_budget_from_csf', 'joint_img_scale', 'joint_overlap',
        'mri_shortcut_source_scale', 'fdg_shortcut_source_scale', 'abeta_shortcut_source_scale',
        'adapter_context_to_ctx', 'adapter_context_to_csf', 'adapter_context_to_mri',
        'adapter_context_to_fdg', 'adapter_context_to_abeta', 'adapter_context_to_quality',
        'adapter_context_to_horizon',
        'adapter_delta_ctx_norm', 'adapter_delta_csf_norm', 'adapter_delta_mri_norm',
        'adapter_delta_fdg_norm', 'adapter_delta_abeta_norm', 'adapter_delta_quality_norm',
        'adapter_delta_horizon_norm',
    ]

    with torch.set_grad_enabled(train):
        for batch in loader:
            context = batch['context'].to(device)
            csf = batch['csf'].to(device)
            mri = batch['mri'].to(device)
            fdg = batch['fdg'].to(device)
            abeta = batch['abeta'].to(device)
            quality = batch['quality'].to(device)
            y_base = batch['y_base'].to(device)
            y_true = batch['y_true'].to(device)
            horizon_months = batch['horizon_months'].to(device)
            has_csf = batch['has_csf'].to(device)
            has_image = batch['has_image'].to(device)
            sample_weight = batch['sample_weight'].to(device)

            out = model(context=context, csf=csf, mri=mri, fdg=fdg, abeta=abeta, quality=quality, y_base=y_base, has_csf=has_csf, has_image=has_image, horizon_months=horizon_months)
            pred_loss = weighted_mse(out['y_pred'], y_true, sample_weight)
            safe_loss, base_abs_error, corr_abs_error, safe_penalty_per_sample = safe_correction_loss(
                out['y_pred'], y_base, y_true, sample_weight, margin=safe_correction_margin
            )
            short_horizon_mask = (horizon_months.reshape(-1) <= float(short_horizon_safe_months)).to(dtype=sample_weight.dtype)
            short_horizon_weight = sample_weight * short_horizon_mask
            short_safe_loss, _, _, short_safe_penalty_per_sample = safe_correction_loss(
                out['y_pred'], y_base, y_true, short_horizon_weight, margin=safe_correction_margin
            )
            direction_loss, residual_true, correction_final, direction_eligible, direction_penalty_per_sample, direction_sign_agree, direction_sign_wrong = residual_direction_loss(
                out['y_pred'], y_base, y_true, sample_weight, residual_threshold=direction_residual_threshold
            )
            shortcut_safe_loss, no_shortcut_abs_error, shortcut_abs_error, shortcut_safe_penalty_per_sample = safe_correction_loss(
                out['y_pred'], out['y_pred_no_shortcut'], y_true, sample_weight, margin=shortcut_safe_margin
            )
            shortcut_l2_loss = torch.mean(out['shortcut_l2_value'])
            reg_gate = gate_l1 * (
                out['gate_csf'].mean()
                + image_gate_penalty * (out['gate_mri'].mean() + out['gate_fdg'].mean() + out['gate_abeta'].mean())
            )
            reg_delta = delta_l2 * (
                out['corr_csf'].pow(2).mean()
                + out['corr_mri'].pow(2).mean()
                + out['corr_fdg'].pow(2).mean()
                + out['corr_abeta'].pow(2).mean()
            )
            joint_present = (has_csf * has_image).squeeze(-1)
            reg_conservative = (
                csf_image_overlap_penalty * torch.mean(joint_present * out['joint_overlap'])
                + csf_image_corr_penalty * torch.mean(joint_present * torch.abs(out['corr_img']))
            )
            reg_safe = float(safe_correction_loss_weight) * safe_loss
            reg_short_safe = float(short_horizon_safe_loss_weight) * short_safe_loss
            reg_direction = float(direction_loss_weight) * direction_loss
            reg_shortcut_l2 = float(shortcut_l2_weight) * shortcut_l2_loss
            reg_shortcut_safe = float(shortcut_safe_loss_weight) * shortcut_safe_loss
            loss = pred_loss + reg_gate + reg_delta + reg_conservative + reg_safe + reg_short_safe + reg_direction + reg_shortcut_l2 + reg_shortcut_safe

            corr_gain = base_abs_error - corr_abs_error
            helpful = (corr_gain > 0.0).float()
            harmful = (corr_gain < 0.0).float()

            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            bs = y_true.shape[0]
            total_loss += float(loss.item()) * bs
            total_count += bs
            all_true.append(y_true.detach().cpu().numpy())
            all_pred.append(out['y_pred'].detach().cpu().numpy())
            stat_row = {k: out[k].detach().cpu().numpy() for k in stat_keys}
            stat_row.update({
                'pred_loss': np.asarray([float(pred_loss.detach().cpu().item())], dtype=np.float32),
                'safe_loss': np.asarray([float(safe_loss.detach().cpu().item())], dtype=np.float32),
                'safe_reg_loss': np.asarray([float(reg_safe.detach().cpu().item())], dtype=np.float32),
                'short_safe_loss': np.asarray([float(short_safe_loss.detach().cpu().item())], dtype=np.float32),
                'short_safe_reg_loss': np.asarray([float(reg_short_safe.detach().cpu().item())], dtype=np.float32),
                'short_horizon_rate': np.asarray([float(short_horizon_mask.mean().detach().cpu().item())], dtype=np.float32),
                'direction_loss': np.asarray([float(direction_loss.detach().cpu().item())], dtype=np.float32),
                'direction_reg_loss': np.asarray([float(reg_direction.detach().cpu().item())], dtype=np.float32),
                'shortcut_l2_loss': np.asarray([float(shortcut_l2_loss.detach().cpu().item())], dtype=np.float32),
                'shortcut_l2_reg_loss': np.asarray([float(reg_shortcut_l2.detach().cpu().item())], dtype=np.float32),
                'shortcut_safe_loss': np.asarray([float(shortcut_safe_loss.detach().cpu().item())], dtype=np.float32),
                'shortcut_safe_reg_loss': np.asarray([float(reg_shortcut_safe.detach().cpu().item())], dtype=np.float32),
                'base_abs_error': base_abs_error.detach().cpu().numpy(),
                'corr_abs_error': corr_abs_error.detach().cpu().numpy(),
                'corr_gain': corr_gain.detach().cpu().numpy(),
                'safe_penalty': safe_penalty_per_sample.detach().cpu().numpy(),
                'short_safe_penalty': short_safe_penalty_per_sample.detach().cpu().numpy(),
                'short_horizon_mask': short_horizon_mask.detach().cpu().numpy(),
                'no_shortcut_abs_error': no_shortcut_abs_error.detach().cpu().numpy(),
                'shortcut_abs_error': shortcut_abs_error.detach().cpu().numpy(),
                'shortcut_gain': (no_shortcut_abs_error - shortcut_abs_error).detach().cpu().numpy(),
                'shortcut_safe_penalty': shortcut_safe_penalty_per_sample.detach().cpu().numpy(),
                'residual_true': residual_true.detach().cpu().numpy(),
                'correction_final_for_direction': correction_final.detach().cpu().numpy(),
                'direction_eligible': direction_eligible.detach().cpu().numpy(),
                'direction_penalty': direction_penalty_per_sample.detach().cpu().numpy(),
                'direction_sign_agree': direction_sign_agree.detach().cpu().numpy(),
                'direction_sign_wrong': direction_sign_wrong.detach().cpu().numpy(),
                'helpful': helpful.detach().cpu().numpy(),
                'harmful': harmful.detach().cpu().numpy(),
            })
            stats_rows.append(stat_row)

    y_true = np.concatenate(all_true, axis=0) if all_true else np.array([])
    y_pred = np.concatenate(all_pred, axis=0) if all_pred else np.array([])
    agg = {}
    if stats_rows:
        for k in stats_rows[0].keys():
            agg[k] = np.concatenate([g[k] for g in stats_rows], axis=0)
    return compute_metrics(y_true, y_pred, total_loss / max(total_count, 1)), y_true, y_pred, agg


def predict_correction_with_meta(model, loader, device):
    model.eval()
    all_true, all_pred, rows = [], [], []
    row_keys = [
        # v8.3 no-shortcut prediction is needed downstream for CSV export
        # and shortcut diagnostics. It was present in the model output but was
        # previously omitted from this prediction dataframe, which caused a
        # KeyError during the merge step.
        'y_pred_no_shortcut',
        'gate_csf', 'gate_img', 'gate_mri', 'gate_fdg', 'gate_abeta',
        'shortcut_gate_csf', 'shortcut_gate_mri', 'shortcut_gate_fdg', 'shortcut_gate_abeta',
        'delta_shortcut_csf', 'delta_shortcut_mri', 'delta_shortcut_fdg', 'delta_shortcut_abeta',
        'shortcut_csf', 'shortcut_mri', 'shortcut_fdg', 'shortcut_abeta',
        'shortcut_correction', 'shortcut_correction_raw', 'correction_raw_no_shortcut', 'shortcut_l2_value',
        'corr_csf_main', 'corr_img_main', 'corr_img_shortcut',
        'corr_csf', 'corr_img', 'corr_csf_scaled', 'corr_img_scaled', 'correction_raw', 'horizon_scale',
        'final_correction_cap', 'correction_uncapped', 'correction_no_shortcut_uncapped', 'correction_cap_abs_clip_amount',
        'corr_mri', 'corr_fdg', 'corr_abeta', 'correction',
        'attn_mri', 'attn_fdg', 'attn_abeta',
        'img_rel', 'img_sal', 'img_gap',
        'mri_rel', 'fdg_rel', 'abeta_rel',
        'mri_sal', 'fdg_sal', 'abeta_sal',
        'mri_gap', 'fdg_gap', 'abeta_gap',
        'csf_strength', 'image_budget_from_csf', 'joint_img_scale', 'joint_overlap',
        'mri_shortcut_source_scale', 'fdg_shortcut_source_scale', 'abeta_shortcut_source_scale',
        'adapter_context_to_ctx', 'adapter_context_to_csf', 'adapter_context_to_mri',
        'adapter_context_to_fdg', 'adapter_context_to_abeta', 'adapter_context_to_quality',
        'adapter_context_to_horizon',
        'adapter_delta_ctx_norm', 'adapter_delta_csf_norm', 'adapter_delta_mri_norm',
        'adapter_delta_fdg_norm', 'adapter_delta_abeta_norm', 'adapter_delta_quality_norm',
        'adapter_delta_horizon_norm',
    ]
    with torch.no_grad():
        for batch in loader:
            context = batch['context'].to(device)
            csf = batch['csf'].to(device)
            mri = batch['mri'].to(device)
            fdg = batch['fdg'].to(device)
            abeta = batch['abeta'].to(device)
            quality = batch['quality'].to(device)
            y_base = batch['y_base'].to(device)
            y_true = batch['y_true'].to(device)
            horizon_months = batch['horizon_months'].to(device)
            has_csf = batch['has_csf'].to(device)
            has_image = batch['has_image'].to(device)

            out = model(context=context, csf=csf, mri=mri, fdg=fdg, abeta=abeta, quality=quality, y_base=y_base, has_csf=has_csf, has_image=has_image, horizon_months=horizon_months)
            pred_np = out['y_pred'].detach().cpu().numpy()
            y_np = y_true.detach().cpu().numpy()
            meta = batch['meta']
            y_base_np = batch['y_base'].numpy()
            has_csf_np = batch['has_csf'].numpy().reshape(-1)
            has_img_np = batch['has_image'].numpy().reshape(-1)
            out_np = {k: out[k].detach().cpu().numpy() for k in row_keys}

            all_true.append(y_np)
            all_pred.append(pred_np)
            for i in range(len(y_np)):
                row = {
                    'sample_key': meta['sample_key'][i],
                    'patient_id': meta['patient_id'][i],
                    'y_true': float(y_np[i]),
                    'y_base': float(y_base_np[i]),
                    'y_corrected': float(pred_np[i]),
                    'has_csf': int(has_csf_np[i]),
                    'has_any_image': int(has_img_np[i]),
                }
                for k in row_keys:
                    row[k] = float(out_np[k][i])
                rows.append(row)
    y_true = np.concatenate(all_true, axis=0) if all_true else np.array([])
    y_pred = np.concatenate(all_pred, axis=0) if all_pred else np.array([])
    return compute_metrics(y_true, y_pred), pd.DataFrame(rows)



def _safe_ratio_for_selection(numer: float, denom: float, default: float = 1.0) -> float:
    """Ratio helper for validation model selection. Lower is better."""
    if not np.isfinite(numer) or not np.isfinite(denom) or abs(float(denom)) < 1e-8:
        return float(default)
    return float(numer) / float(denom)


def _mae_from_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    if ok.sum() == 0:
        return np.nan
    return float(np.mean(np.abs(y_true[ok] - y_pred[ok])))


def _slope_mae_for_selection(frame: pd.DataFrame, pred_col: str, min_future_targets: int) -> float:
    """Anchor-level slope MAE used only for correction-model selection."""
    errs = []
    if 'anchor_key' not in frame.columns or 'horizon_years' not in frame.columns:
        return np.nan
    for _, sub in frame.groupby('anchor_key'):
        sub = sub.sort_values(['future_step', 'horizon_months'])
        if len(sub) < min_future_targets:
            continue
        x = pd.to_numeric(sub['horizon_years'], errors='coerce').values.astype(float)
        y_true = pd.to_numeric(sub['y_true'], errors='coerce').values.astype(float)
        y_pred = pd.to_numeric(sub[pred_col], errors='coerce').values.astype(float)
        ok = np.isfinite(x) & np.isfinite(y_true) & np.isfinite(y_pred)
        x = x[ok]
        y_true = y_true[ok]
        y_pred = y_pred[ok]
        if len(x) < min_future_targets or len(np.unique(np.round(x, 6))) < 2:
            continue
        true_slope = float(np.polyfit(x, y_true, deg=1)[0])
        pred_slope = float(np.polyfit(x, y_pred, deg=1)[0])
        if np.isfinite(true_slope) and np.isfinite(pred_slope):
            errs.append(abs(pred_slope - true_slope))
    return float(np.mean(errs)) if len(errs) > 0 else np.nan


def _endpoint_mae_for_selection(frame: pd.DataFrame, pred_col: str, min_future_targets: int) -> float:
    """MAE on each anchor's farthest available future target."""
    rows = []
    if 'anchor_key' not in frame.columns:
        return np.nan
    for _, sub in frame.groupby('anchor_key'):
        sub = sub.sort_values(['future_step', 'horizon_months'])
        if len(sub) < min_future_targets:
            continue
        rows.append(sub.iloc[-1])
    if len(rows) == 0:
        return np.nan
    ep = pd.DataFrame(rows)
    return _mae_from_arrays(ep['y_true'].values, ep[pred_col].values)


def compute_correction_selection_score(
    val_frame: pd.DataFrame,
    y_corrected: np.ndarray,
    metric: str = 'composite_4321_ratio',
    long_horizon_min_months: float = 30.0,
    min_slope_targets: int = 2,
    w_overall: float = 0.4,
    w_long: float = 0.3,
    w_endpoint: float = 0.2,
    w_slope: float = 0.1,
    short_horizon_months: float = 18.0,
    short_selection_penalty_weight: float = 0.10,
    short_selection_margin: float = 0.03,
) -> Dict[str, float]:
    """
    Compute validation score for selecting the best correction epoch.

    Supported metrics:
    - val_mae: original v1 behavior; lower overall validation MAE is better.
    - composite_4321: raw weighted score = 0.4 overall MAE + 0.3 long-horizon MAE + 0.2 endpoint MAE + 0.1 slope MAE.
    - composite_4321_ratio: same 4:3:2:1 weighting, but each corrected term is normalized by the
      corresponding backbone term. This is usually more comparable because slope MAE has a different unit.
    """
    if len(val_frame) != len(y_corrected):
        raise ValueError(f'val_frame length ({len(val_frame)}) and y_corrected length ({len(y_corrected)}) do not match.')

    tmp = val_frame.copy()
    tmp['__y_corrected_selection__'] = np.asarray(y_corrected, dtype=np.float32)

    corr_overall_mae = _mae_from_arrays(tmp['y_true'].values, tmp['__y_corrected_selection__'].values)
    base_overall_mae = _mae_from_arrays(tmp['y_true'].values, tmp['y_base'].values)

    long_mask = pd.to_numeric(tmp.get('horizon_months', pd.Series(np.nan, index=tmp.index)), errors='coerce').values.astype(float) > float(long_horizon_min_months)
    if int(long_mask.sum()) > 0:
        corr_long_mae = _mae_from_arrays(tmp.loc[long_mask, 'y_true'].values, tmp.loc[long_mask, '__y_corrected_selection__'].values)
        base_long_mae = _mae_from_arrays(tmp.loc[long_mask, 'y_true'].values, tmp.loc[long_mask, 'y_base'].values)
    else:
        corr_long_mae = corr_overall_mae
        base_long_mae = base_overall_mae

    corr_endpoint_mae = _endpoint_mae_for_selection(tmp, '__y_corrected_selection__', min_future_targets=min_slope_targets)
    base_endpoint_mae = _endpoint_mae_for_selection(tmp, 'y_base', min_future_targets=min_slope_targets)
    if not np.isfinite(corr_endpoint_mae):
        corr_endpoint_mae = corr_long_mae
    if not np.isfinite(base_endpoint_mae):
        base_endpoint_mae = base_long_mae

    corr_slope_mae = _slope_mae_for_selection(tmp, '__y_corrected_selection__', min_future_targets=min_slope_targets)
    base_slope_mae = _slope_mae_for_selection(tmp, 'y_base', min_future_targets=min_slope_targets)
    if not np.isfinite(corr_slope_mae):
        corr_slope_mae = corr_endpoint_mae
    if not np.isfinite(base_slope_mae):
        base_slope_mae = base_endpoint_mae

    short_mask = pd.to_numeric(tmp.get('horizon_months', pd.Series(np.nan, index=tmp.index)), errors='coerce').values.astype(float) <= float(short_horizon_months)
    if int(np.isfinite(short_mask).sum()) > 0 and int(short_mask.sum()) > 0:
        corr_short_mae = _mae_from_arrays(tmp.loc[short_mask, 'y_true'].values, tmp.loc[short_mask, '__y_corrected_selection__'].values)
        base_short_mae = _mae_from_arrays(tmp.loc[short_mask, 'y_true'].values, tmp.loc[short_mask, 'y_base'].values)
    else:
        corr_short_mae = corr_overall_mae
        base_short_mae = base_overall_mae
    short_violation_mae = max(0.0, float(corr_short_mae) - float(base_short_mae) - float(short_selection_margin))
    short_violation_ratio = short_violation_mae / max(float(base_short_mae), 1e-8)
    short_selection_penalty = float(short_selection_penalty_weight) * short_violation_ratio

    raw_score = (
        float(w_overall) * corr_overall_mae
        + float(w_long) * corr_long_mae
        + float(w_endpoint) * corr_endpoint_mae
        + float(w_slope) * corr_slope_mae
    )
    ratio_score = (
        float(w_overall) * _safe_ratio_for_selection(corr_overall_mae, base_overall_mae)
        + float(w_long) * _safe_ratio_for_selection(corr_long_mae, base_long_mae)
        + float(w_endpoint) * _safe_ratio_for_selection(corr_endpoint_mae, base_endpoint_mae)
        + float(w_slope) * _safe_ratio_for_selection(corr_slope_mae, base_slope_mae)
    )

    if metric == 'val_mae':
        selected_score = corr_overall_mae
    elif metric == 'composite_4321':
        selected_score = raw_score
    elif metric == 'composite_4321_ratio':
        selected_score = ratio_score
    else:
        raise ValueError(f'Unknown correction selection metric: {metric}')

    selected_score = float(selected_score) + float(short_selection_penalty)

    return {
        'selection_score': float(selected_score),
        'selection_score_raw_4321': float(raw_score),
        'selection_score_ratio_4321': float(ratio_score),
        'selection_metric': metric,
        'selection_long_horizon_min_months': float(long_horizon_min_months),
        'selection_min_slope_targets': int(min_slope_targets),
        'selection_weight_overall': float(w_overall),
        'selection_weight_long': float(w_long),
        'selection_weight_endpoint': float(w_endpoint),
        'selection_weight_slope': float(w_slope),
        'val_overall_mae_corrected': float(corr_overall_mae),
        'val_overall_mae_backbone': float(base_overall_mae),
        'val_long_horizon_mae_corrected': float(corr_long_mae),
        'val_long_horizon_mae_backbone': float(base_long_mae),
        'val_endpoint_mae_corrected': float(corr_endpoint_mae),
        'val_endpoint_mae_backbone': float(base_endpoint_mae),
        'val_slope_mae_corrected': float(corr_slope_mae),
        'val_slope_mae_backbone': float(base_slope_mae),
        'ratio_overall_mae': _safe_ratio_for_selection(corr_overall_mae, base_overall_mae),
        'ratio_long_horizon_mae': _safe_ratio_for_selection(corr_long_mae, base_long_mae),
        'ratio_endpoint_mae': _safe_ratio_for_selection(corr_endpoint_mae, base_endpoint_mae),
        'ratio_slope_mae': _safe_ratio_for_selection(corr_slope_mae, base_slope_mae),
        'val_short_horizon_months': float(short_horizon_months),
        'val_short_horizon_mae_corrected': float(corr_short_mae),
        'val_short_horizon_mae_backbone': float(base_short_mae),
        'short_selection_margin': float(short_selection_margin),
        'short_selection_penalty_weight': float(short_selection_penalty_weight),
        'short_selection_violation_mae': float(short_violation_mae),
        'short_selection_violation_ratio': float(short_violation_ratio),
        'short_selection_penalty': float(short_selection_penalty),
    }

def train_gated_correction(
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    context_train: np.ndarray,
    context_val: np.ndarray,
    csf_train: np.ndarray,
    csf_val: np.ndarray,
    train_pack: Dict[str, np.ndarray],
    val_pack: Dict[str, np.ndarray],
    sample_weight_train: np.ndarray,
    sample_weight_val: np.ndarray,
    device: torch.device,
    correction_hidden_dim: int,
    correction_dropout: float,
    correction_lr: float,
    correction_weight_decay: float,
    correction_batch_size: int,
    correction_epochs: int,
    correction_patience: int,
    gate_l1: float,
    image_gate_penalty: float,
    delta_l2: float,
    csf_image_overlap_penalty: float,
    csf_image_corr_penalty: float,
    safe_correction_loss_weight: float,
    safe_correction_margin: float,
    direction_loss_weight: float,
    direction_residual_threshold: float,
    num_workers: int,
    seed: int,
    ckpt_path: Optional[str] = None,
    csf_gate_bias_init: float = 0.0,
    image_gate_bias_init: float = -2.5,
    max_abs_delta_csf: float = 3.0,
    max_abs_delta_img: float = 1.0,
    csf_image_tradeoff: float = 0.50,
    joint_img_tradeoff: float = 0.25,
    min_image_scale_when_csf: float = 0.35,
    use_horizon_gate: bool = True,
    horizon_gate_min_scale: float = 0.25,
    horizon_gate_max_scale: float = 1.00,
    horizon_gate_start_months: float = 12.0,
    horizon_gate_end_months: float = 36.0,
    short_horizon_safe_loss_weight: float = 0.25,
    short_horizon_safe_months: float = 18.0,
    short_horizon_cap_months: float = 18.0,
    mid_horizon_cap_months: float = 30.0,
    short_horizon_final_cap: float = 0.75,
    mid_horizon_final_cap: float = 1.50,
    long_horizon_final_cap: float = 3.00,
    use_transformer_adapter: bool = True,
    transformer_layers: int = 1,
    transformer_heads: int = 4,
    transformer_ffn_dim: int = 128,
    transformer_dropout: Optional[float] = None,
    transformer_adapter_scale: float = 0.25,
    use_modality_shortcut: bool = True,
    shortcut_scale_csf: float = 1.0,
    shortcut_scale_mri: float = 0.8,
    shortcut_scale_fdg: float = 0.6,
    shortcut_scale_abeta: float = 0.4,
    historical_shortcut_scale: float = 0.50,
    shortcut_gate_bias_init: float = -1.0,
    shortcut_l2_weight: float = 0.01,
    shortcut_safe_loss_weight: float = 0.05,
    shortcut_safe_margin: float = 0.0,
    correction_selection_metric: str = 'composite_4321_ratio',
    selection_long_horizon_min_months: float = 30.0,
    selection_weight_overall: float = 0.4,
    selection_weight_long: float = 0.3,
    selection_weight_endpoint: float = 0.2,
    selection_weight_slope: float = 0.1,
    selection_min_slope_targets: int = 2,
    short_selection_penalty_weight: float = 0.10,
    short_selection_margin: float = 0.03,
):
    set_seed(seed)
    train_ds = CorrectionDataset(train_frame, context_train, csf_train, train_pack['mri'], train_pack['fdg'], train_pack['abeta'], train_pack['quality'], sample_weight_train)
    val_ds = CorrectionDataset(val_frame, context_val, csf_val, val_pack['mri'], val_pack['fdg'], val_pack['abeta'], val_pack['quality'], sample_weight_val)
    train_loader = DataLoader(train_ds, batch_size=correction_batch_size, shuffle=True, collate_fn=collate_correction, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=correction_batch_size, shuffle=False, collate_fn=collate_correction, num_workers=num_workers)

    model = TaskBv41_LowDimROIConservativeCorrection(
        context_dim=context_train.shape[1],
        csf_dim=csf_train.shape[1],
        mri_dim=train_pack['mri'].shape[1],
        fdg_dim=train_pack['fdg'].shape[1],
        abeta_dim=train_pack['abeta'].shape[1],
        quality_dim=train_pack['quality'].shape[1],
        model_dim=correction_hidden_dim,
        dropout=correction_dropout,
        csf_gate_bias_init=csf_gate_bias_init,
        image_gate_bias_init=image_gate_bias_init,
        max_abs_delta_csf=max_abs_delta_csf,
        max_abs_delta_img=max_abs_delta_img,
        csf_image_tradeoff=csf_image_tradeoff,
        joint_img_tradeoff=joint_img_tradeoff,
        min_image_scale_when_csf=min_image_scale_when_csf,
        use_horizon_gate=use_horizon_gate,
        horizon_gate_min_scale=horizon_gate_min_scale,
        horizon_gate_max_scale=horizon_gate_max_scale,
        horizon_gate_start_months=horizon_gate_start_months,
        horizon_gate_end_months=horizon_gate_end_months,
        short_horizon_cap_months=short_horizon_cap_months,
        mid_horizon_cap_months=mid_horizon_cap_months,
        short_horizon_final_cap=short_horizon_final_cap,
        mid_horizon_final_cap=mid_horizon_final_cap,
        long_horizon_final_cap=long_horizon_final_cap,
        use_transformer_adapter=use_transformer_adapter,
        transformer_layers=transformer_layers,
        transformer_heads=transformer_heads,
        transformer_ffn_dim=transformer_ffn_dim,
        transformer_dropout=transformer_dropout,
        transformer_adapter_scale=transformer_adapter_scale,
        use_modality_shortcut=use_modality_shortcut,
        shortcut_scale_csf=shortcut_scale_csf,
        shortcut_scale_mri=shortcut_scale_mri,
        shortcut_scale_fdg=shortcut_scale_fdg,
        shortcut_scale_abeta=shortcut_scale_abeta,
        historical_shortcut_scale=historical_shortcut_scale,
        shortcut_gate_bias_init=shortcut_gate_bias_init,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=correction_lr, weight_decay=correction_weight_decay)

    best_state = None
    best_epoch = -1
    best_val_mae = float('inf')
    best_selection_score = float('inf')
    best_selection_breakdown = {}
    wait = 0
    history_rows = []

    epoch_iter = tqdm(range(1, correction_epochs + 1), desc='Correction training', unit='epoch', leave=False)
    for epoch in epoch_iter:
        train_metrics, _, _, train_stats = run_correction_epoch(model, train_loader, optimizer, device, gate_l1, image_gate_penalty, delta_l2, csf_image_overlap_penalty, csf_image_corr_penalty, safe_correction_loss_weight, safe_correction_margin, short_horizon_safe_loss_weight, short_horizon_safe_months, direction_loss_weight, direction_residual_threshold, shortcut_l2_weight, shortcut_safe_loss_weight, shortcut_safe_margin, train=True)
        val_metrics, val_true_epoch, val_pred_epoch, val_stats = run_correction_epoch(model, val_loader, None, device, gate_l1, image_gate_penalty, delta_l2, csf_image_overlap_penalty, csf_image_corr_penalty, safe_correction_loss_weight, safe_correction_margin, short_horizon_safe_loss_weight, short_horizon_safe_months, direction_loss_weight, direction_residual_threshold, shortcut_l2_weight, shortcut_safe_loss_weight, shortcut_safe_margin, train=False)
        if hasattr(epoch_iter, 'set_postfix'):
            epoch_iter.set_postfix(train_mae=f"{train_metrics['mae']:.3f}", val_mae=f"{val_metrics['mae']:.3f}", best=f"{best_val_mae:.3f}")
        selection_info = compute_correction_selection_score(
            val_frame=val_frame,
            y_corrected=val_pred_epoch,
            metric=correction_selection_metric,
            long_horizon_min_months=selection_long_horizon_min_months,
            min_slope_targets=selection_min_slope_targets,
            w_overall=selection_weight_overall,
            w_long=selection_weight_long,
            w_endpoint=selection_weight_endpoint,
            w_slope=selection_weight_slope,
            short_horizon_months=short_horizon_safe_months,
            short_selection_penalty_weight=short_selection_penalty_weight,
            short_selection_margin=short_selection_margin,
        )
        history_row = {
            'epoch': epoch,
            'train_mae': train_metrics['mae'],
            'val_mae': val_metrics['mae'],
            'train_rmse': train_metrics['rmse'],
            'val_rmse': val_metrics['rmse'],
            'train_r2': train_metrics['r2'],
            'val_r2': val_metrics['r2'],
            'train_gate_csf_mean': float(np.mean(train_stats['gate_csf'])) if 'gate_csf' in train_stats else np.nan,
            'train_gate_img_mean': float(np.mean(train_stats['gate_img'])) if 'gate_img' in train_stats else np.nan,
            'train_gate_mri_mean': float(np.mean(train_stats['gate_mri'])) if 'gate_mri' in train_stats else np.nan,
            'train_gate_fdg_mean': float(np.mean(train_stats['gate_fdg'])) if 'gate_fdg' in train_stats else np.nan,
            'train_gate_abeta_mean': float(np.mean(train_stats['gate_abeta'])) if 'gate_abeta' in train_stats else np.nan,
            'val_gate_csf_mean': float(np.mean(val_stats['gate_csf'])) if 'gate_csf' in val_stats else np.nan,
            'val_gate_img_mean': float(np.mean(val_stats['gate_img'])) if 'gate_img' in val_stats else np.nan,
            'val_gate_mri_mean': float(np.mean(val_stats['gate_mri'])) if 'gate_mri' in val_stats else np.nan,
            'val_gate_fdg_mean': float(np.mean(val_stats['gate_fdg'])) if 'gate_fdg' in val_stats else np.nan,
            'val_gate_abeta_mean': float(np.mean(val_stats['gate_abeta'])) if 'gate_abeta' in val_stats else np.nan,
            'train_abs_shortcut_correction_mean': float(np.mean(np.abs(train_stats['shortcut_correction']))) if 'shortcut_correction' in train_stats else np.nan,
            'val_abs_shortcut_correction_mean': float(np.mean(np.abs(val_stats['shortcut_correction']))) if 'shortcut_correction' in val_stats else np.nan,
            'val_shortcut_safe_loss': float(np.mean(val_stats['shortcut_safe_loss'])) if 'shortcut_safe_loss' in val_stats else np.nan,
            'val_shortcut_l2_loss': float(np.mean(val_stats['shortcut_l2_loss'])) if 'shortcut_l2_loss' in val_stats else np.nan,
            'val_shortcut_gain_mean': float(np.mean(val_stats['shortcut_gain'])) if 'shortcut_gain' in val_stats else np.nan,
            'val_attn_mri_mean': float(np.mean(val_stats['attn_mri'])) if 'attn_mri' in val_stats else np.nan,
            'val_attn_fdg_mean': float(np.mean(val_stats['attn_fdg'])) if 'attn_fdg' in val_stats else np.nan,
            'val_attn_abeta_mean': float(np.mean(val_stats['attn_abeta'])) if 'attn_abeta' in val_stats else np.nan,
            'val_img_rel_mean': float(np.mean(val_stats['img_rel'])) if 'img_rel' in val_stats else np.nan,
            'val_img_sal_mean': float(np.mean(val_stats['img_sal'])) if 'img_sal' in val_stats else np.nan,
            'val_csf_strength_mean': float(np.mean(val_stats['csf_strength'])) if 'csf_strength' in val_stats else np.nan,
            'val_image_budget_from_csf_mean': float(np.mean(val_stats['image_budget_from_csf'])) if 'image_budget_from_csf' in val_stats else np.nan,
            'val_joint_img_scale_mean': float(np.mean(val_stats['joint_img_scale'])) if 'joint_img_scale' in val_stats else np.nan,
            'train_horizon_scale_mean': float(np.mean(train_stats['horizon_scale'])) if 'horizon_scale' in train_stats else np.nan,
            'val_horizon_scale_mean': float(np.mean(val_stats['horizon_scale'])) if 'horizon_scale' in val_stats else np.nan,
            'val_abs_correction_raw_mean': float(np.mean(np.abs(val_stats['correction_raw']))) if 'correction_raw' in val_stats else np.nan,
            'val_abs_correction_final_mean': float(np.mean(np.abs(val_stats['correction']))) if 'correction' in val_stats else np.nan,
            'train_safe_loss_mean': float(np.mean(train_stats['safe_loss'])) if 'safe_loss' in train_stats else np.nan,
            'val_safe_loss_mean': float(np.mean(val_stats['safe_loss'])) if 'safe_loss' in val_stats else np.nan,
            'train_safe_reg_loss_mean': float(np.mean(train_stats['safe_reg_loss'])) if 'safe_reg_loss' in train_stats else np.nan,
            'val_safe_reg_loss_mean': float(np.mean(val_stats['safe_reg_loss'])) if 'safe_reg_loss' in val_stats else np.nan,
            'train_short_safe_loss_mean': float(np.mean(train_stats['short_safe_loss'])) if 'short_safe_loss' in train_stats else np.nan,
            'val_short_safe_loss_mean': float(np.mean(val_stats['short_safe_loss'])) if 'short_safe_loss' in val_stats else np.nan,
            'train_short_safe_reg_loss_mean': float(np.mean(train_stats['short_safe_reg_loss'])) if 'short_safe_reg_loss' in train_stats else np.nan,
            'val_short_safe_reg_loss_mean': float(np.mean(val_stats['short_safe_reg_loss'])) if 'short_safe_reg_loss' in val_stats else np.nan,
            'train_short_horizon_rate': float(np.mean(train_stats['short_horizon_rate'])) if 'short_horizon_rate' in train_stats else np.nan,
            'val_short_horizon_rate': float(np.mean(val_stats['short_horizon_rate'])) if 'short_horizon_rate' in val_stats else np.nan,
            'val_correction_cap_clip_mean': float(np.mean(val_stats['correction_cap_abs_clip_amount'])) if 'correction_cap_abs_clip_amount' in val_stats else np.nan,
            'train_corr_gain_mean': float(np.mean(train_stats['corr_gain'])) if 'corr_gain' in train_stats else np.nan,
            'val_corr_gain_mean': float(np.mean(val_stats['corr_gain'])) if 'corr_gain' in val_stats else np.nan,
            'train_helpful_rate': float(np.mean(train_stats['helpful'])) if 'helpful' in train_stats else np.nan,
            'val_helpful_rate': float(np.mean(val_stats['helpful'])) if 'helpful' in val_stats else np.nan,
            'train_harmful_rate': float(np.mean(train_stats['harmful'])) if 'harmful' in train_stats else np.nan,
            'val_harmful_rate': float(np.mean(val_stats['harmful'])) if 'harmful' in val_stats else np.nan,
            'train_direction_loss_mean': float(np.mean(train_stats['direction_loss'])) if 'direction_loss' in train_stats else np.nan,
            'val_direction_loss_mean': float(np.mean(val_stats['direction_loss'])) if 'direction_loss' in val_stats else np.nan,
            'train_direction_reg_loss_mean': float(np.mean(train_stats['direction_reg_loss'])) if 'direction_reg_loss' in train_stats else np.nan,
            'val_direction_reg_loss_mean': float(np.mean(val_stats['direction_reg_loss'])) if 'direction_reg_loss' in val_stats else np.nan,
            'train_direction_eligible_rate': float(np.mean(train_stats['direction_eligible'])) if 'direction_eligible' in train_stats else np.nan,
            'val_direction_eligible_rate': float(np.mean(val_stats['direction_eligible'])) if 'direction_eligible' in val_stats else np.nan,
            'train_direction_sign_agree_rate': safe_divide(float(np.sum(train_stats['direction_sign_agree'])), float(np.sum(train_stats['direction_eligible'])), default=np.nan) if 'direction_sign_agree' in train_stats else np.nan,
            'val_direction_sign_agree_rate': safe_divide(float(np.sum(val_stats['direction_sign_agree'])), float(np.sum(val_stats['direction_eligible'])), default=np.nan) if 'direction_sign_agree' in val_stats else np.nan,
            'train_direction_sign_wrong_rate': safe_divide(float(np.sum(train_stats['direction_sign_wrong'])), float(np.sum(train_stats['direction_eligible'])), default=np.nan) if 'direction_sign_wrong' in train_stats else np.nan,
            'val_direction_sign_wrong_rate': safe_divide(float(np.sum(val_stats['direction_sign_wrong'])), float(np.sum(val_stats['direction_eligible'])), default=np.nan) if 'direction_sign_wrong' in val_stats else np.nan,
        }
        history_row.update(selection_info)
        history_rows.append(history_row)

        current_selection_score = float(selection_info['selection_score'])
        if current_selection_score < best_selection_score:
            best_selection_score = current_selection_score
            best_val_mae = val_metrics['mae']
            best_epoch = epoch
            best_selection_breakdown = dict(selection_info)
            wait = 0
            best_state = {
                'model_state': copy.deepcopy(model.state_dict()),
                'best_epoch': best_epoch,
                'best_val_mae': best_val_mae,
                'best_selection_score': best_selection_score,
                'best_selection_breakdown': best_selection_breakdown,
                'correction_selection_metric': correction_selection_metric,
                'selection_long_horizon_min_months': selection_long_horizon_min_months,
                'selection_weight_overall': selection_weight_overall,
                'selection_weight_long': selection_weight_long,
                'selection_weight_endpoint': selection_weight_endpoint,
                'selection_weight_slope': selection_weight_slope,
                'selection_min_slope_targets': selection_min_slope_targets,
                'context_dim': context_train.shape[1],
                'csf_dim': csf_train.shape[1],
                'mri_dim': train_pack['mri'].shape[1],
                'fdg_dim': train_pack['fdg'].shape[1],
                'abeta_dim': train_pack['abeta'].shape[1],
                'quality_dim': train_pack['quality'].shape[1],
                'model_dim': correction_hidden_dim,
                'dropout': correction_dropout,
                'csf_gate_bias_init': csf_gate_bias_init,
                'image_gate_bias_init': image_gate_bias_init,
                'max_abs_delta_csf': max_abs_delta_csf,
                'max_abs_delta_img': max_abs_delta_img,
                'csf_image_tradeoff': csf_image_tradeoff,
                'joint_img_tradeoff': joint_img_tradeoff,
                'min_image_scale_when_csf': min_image_scale_when_csf,
                'use_horizon_gate': use_horizon_gate,
                'horizon_gate_min_scale': horizon_gate_min_scale,
                'horizon_gate_max_scale': horizon_gate_max_scale,
                'horizon_gate_start_months': horizon_gate_start_months,
                'horizon_gate_end_months': horizon_gate_end_months,
                'short_horizon_safe_loss_weight': short_horizon_safe_loss_weight,
                'short_horizon_safe_months': short_horizon_safe_months,
                'short_horizon_cap_months': short_horizon_cap_months,
                'mid_horizon_cap_months': mid_horizon_cap_months,
                'short_horizon_final_cap': short_horizon_final_cap,
                'mid_horizon_final_cap': mid_horizon_final_cap,
                'long_horizon_final_cap': long_horizon_final_cap,
                'short_selection_penalty_weight': short_selection_penalty_weight,
                'short_selection_margin': short_selection_margin,
                'use_transformer_adapter': use_transformer_adapter,
                'transformer_layers': transformer_layers,
                'transformer_heads': transformer_heads,
                'transformer_ffn_dim': transformer_ffn_dim,
                'transformer_dropout': transformer_dropout,
                'transformer_adapter_scale': transformer_adapter_scale,
                'use_modality_shortcut': use_modality_shortcut,
                'shortcut_scale_csf': shortcut_scale_csf,
                'shortcut_scale_mri': shortcut_scale_mri,
                'shortcut_scale_fdg': shortcut_scale_fdg,
                'shortcut_scale_abeta': shortcut_scale_abeta,
                'historical_shortcut_scale': historical_shortcut_scale,
                'shortcut_gate_bias_init': shortcut_gate_bias_init,
                'shortcut_l2_weight': shortcut_l2_weight,
                'shortcut_safe_loss_weight': shortcut_safe_loss_weight,
                'shortcut_safe_margin': shortcut_safe_margin,
                'safe_correction_loss_weight': safe_correction_loss_weight,
                'safe_correction_margin': safe_correction_margin,
                'direction_loss_weight': direction_loss_weight,
                'direction_residual_threshold': direction_residual_threshold,
            }
        else:
            wait += 1
            if wait >= correction_patience:
                break

    if best_state is None:
        raise RuntimeError('Correction training failed to produce a best checkpoint.')

    model.load_state_dict(best_state['model_state'])
    if ckpt_path is not None:
        torch.save(best_state, ckpt_path)
    return model, pd.DataFrame(history_rows), best_epoch, best_val_mae, best_selection_score, best_selection_breakdown


# ============================================================
# subset helpers
# ============================================================

def build_subset_masks(frame: pd.DataFrame) -> Dict[str, np.ndarray]:
    has_csf = frame['has_csf'].values.astype(int) == 1
    has_img = frame['has_any_image'].values.astype(int) == 1
    return {
        'all': np.ones((len(frame),), dtype=bool),
        'has_csf': has_csf,
        'has_any_image': has_img,
        'has_any_extra': has_csf | has_img,
        'has_csf_only': has_csf & (~has_img),
        'has_image_only': has_img & (~has_csf),
        'has_csf_and_image': has_csf & has_img,
    }


def subset_metrics(df: pd.DataFrame, pred_col: str, subset_mask: np.ndarray) -> Dict[str, float]:
    sub = df.loc[subset_mask].copy()
    if len(sub) == 0:
        return {'n': 0, 'mae': np.nan, 'rmse': np.nan, 'r2': np.nan}
    metrics = compute_metrics(sub['y_true'].values, sub[pred_col].values)
    return {'n': int(len(sub)), **metrics}


def subset_gate_stats(df: pd.DataFrame, subset_mask: np.ndarray) -> Dict[str, float]:
    sub = df.loc[subset_mask].copy()
    if len(sub) == 0:
        return {
            'n': 0,
            'gate_csf_mean': np.nan,
            'gate_img_mean': np.nan,
            'gate_mri_mean': np.nan,
            'gate_fdg_mean': np.nan,
            'gate_abeta_mean': np.nan,
            'abs_corr_csf_mean': np.nan,
            'abs_corr_img_mean': np.nan,
            'abs_corr_mri_mean': np.nan,
            'abs_corr_fdg_mean': np.nan,
            'abs_corr_abeta_mean': np.nan,
            'img_rel_mean': np.nan,
            'img_sal_mean': np.nan,
            'img_gap_mean': np.nan,
            'mri_rel_mean': np.nan,
            'fdg_rel_mean': np.nan,
            'abeta_rel_mean': np.nan,
            'attn_mri_mean': np.nan,
            'attn_fdg_mean': np.nan,
            'attn_abeta_mean': np.nan,
            'csf_strength_mean': np.nan,
            'image_budget_from_csf_mean': np.nan,
            'joint_img_scale_mean': np.nan,
            'joint_overlap_mean': np.nan,
            'horizon_scale_mean': np.nan,
            'abs_correction_raw_mean': np.nan,
            'abs_correction_final_mean': np.nan,
            'abs_corr_csf_scaled_mean': np.nan,
            'abs_corr_img_scaled_mean': np.nan,
            'abs_shortcut_correction_mean': np.nan,
            'abs_shortcut_csf_mean': np.nan,
            'abs_shortcut_mri_mean': np.nan,
            'abs_shortcut_fdg_mean': np.nan,
            'abs_shortcut_abeta_mean': np.nan,
        }
    return {
        'n': int(len(sub)),
        'gate_csf_mean': float(sub['gate_csf'].mean()),
        'gate_img_mean': float(sub['gate_img'].mean()),
        'gate_mri_mean': float(sub['gate_mri'].mean()),
        'gate_fdg_mean': float(sub['gate_fdg'].mean()),
        'gate_abeta_mean': float(sub['gate_abeta'].mean()),
        'abs_corr_csf_mean': float(np.mean(np.abs(sub['corr_csf'].values))),
        'abs_corr_img_mean': float(np.mean(np.abs(sub['corr_img'].values))),
        'abs_corr_mri_mean': float(np.mean(np.abs(sub['corr_mri'].values))),
        'abs_corr_fdg_mean': float(np.mean(np.abs(sub['corr_fdg'].values))),
        'abs_corr_abeta_mean': float(np.mean(np.abs(sub['corr_abeta'].values))),
        'img_rel_mean': float(sub['img_rel'].mean()),
        'img_sal_mean': float(sub['img_sal'].mean()),
        'img_gap_mean': float(sub['img_gap'].mean()),
        'mri_rel_mean': float(sub['mri_rel'].mean()),
        'fdg_rel_mean': float(sub['fdg_rel'].mean()),
        'abeta_rel_mean': float(sub['abeta_rel'].mean()),
        'attn_mri_mean': float(sub['attn_mri'].mean()),
        'attn_fdg_mean': float(sub['attn_fdg'].mean()),
        'attn_abeta_mean': float(sub['attn_abeta'].mean()),
        'csf_strength_mean': float(sub['csf_strength'].mean()),
        'image_budget_from_csf_mean': float(sub['image_budget_from_csf'].mean()),
        'joint_img_scale_mean': float(sub['joint_img_scale'].mean()),
        'joint_overlap_mean': float(sub['joint_overlap'].mean()),
        'horizon_scale_mean': float(sub['horizon_scale'].mean()) if 'horizon_scale' in sub.columns else np.nan,
        'abs_correction_raw_mean': float(np.mean(np.abs(sub['correction_raw'].values))) if 'correction_raw' in sub.columns else np.nan,
        'abs_correction_final_mean': float(np.mean(np.abs(sub['correction'].values))) if 'correction' in sub.columns else np.nan,
        'abs_corr_csf_scaled_mean': float(np.mean(np.abs(sub['corr_csf_scaled'].values))) if 'corr_csf_scaled' in sub.columns else np.nan,
        'abs_corr_img_scaled_mean': float(np.mean(np.abs(sub['corr_img_scaled'].values))) if 'corr_img_scaled' in sub.columns else np.nan,
        'abs_shortcut_correction_mean': float(np.mean(np.abs(sub['shortcut_correction'].values))) if 'shortcut_correction' in sub.columns else np.nan,
        'abs_shortcut_csf_mean': float(np.mean(np.abs(sub['shortcut_csf'].values))) if 'shortcut_csf' in sub.columns else np.nan,
        'abs_shortcut_mri_mean': float(np.mean(np.abs(sub['shortcut_mri'].values))) if 'shortcut_mri' in sub.columns else np.nan,
        'abs_shortcut_fdg_mean': float(np.mean(np.abs(sub['shortcut_fdg'].values))) if 'shortcut_fdg' in sub.columns else np.nan,
        'abs_shortcut_abeta_mean': float(np.mean(np.abs(sub['shortcut_abeta'].values))) if 'shortcut_abeta' in sub.columns else np.nan,
    }


# ============================================================
# Trend evaluation helpers (Task C-v5.2)
# ============================================================

def _ordered_group_values(values, group_col: str) -> List:
    vals = [v for v in pd.Series(values).dropna().unique().tolist()]
    if group_col == 'future_step':
        return sorted(vals, key=lambda x: int(x))
    if group_col == 'horizon_bin':
        order = {k: i for i, k in enumerate(HORIZON_BIN_LABELS)}
        return sorted(vals, key=lambda x: order.get(str(x), 999))
    return sorted(vals)


def grouped_metric_comparison(frame: pd.DataFrame, group_col: str, corrected_col: str = 'y_corrected') -> List[Dict]:
    rows = []
    if group_col not in frame.columns or corrected_col not in frame.columns:
        return rows
    for value in _ordered_group_values(frame[group_col].values, group_col):
        sub = frame[frame[group_col] == value].copy()
        if len(sub) == 0:
            continue
        base_m = compute_metrics(sub['y_true'].values, sub['y_base'].values)
        corr_m = compute_metrics(sub['y_true'].values, sub[corrected_col].values)
        rows.append({
            'group_col': group_col,
            'group': str(value),
            'n': int(len(sub)),
            'backbone': base_m,
            'corrected': corr_m,
            'delta_corrected_vs_backbone': {
                'mae': corr_m['mae'] - base_m['mae'],
                'rmse': corr_m['rmse'] - base_m['rmse'],
                'r2': corr_m['r2'] - base_m['r2'],
            }
        })
    return rows


def patient_macro_metric_comparison(frame: pd.DataFrame, corrected_col: str = 'y_corrected') -> Dict[str, Dict]:
    def macro_for(pred_col):
        patient_rows = []
        for pid, sub in frame.groupby('patient_id'):
            if len(sub) == 0:
                continue
            m = compute_metrics(sub['y_true'].values, sub[pred_col].values)
            patient_rows.append({'patient_id': pid, **m, 'n': int(len(sub))})
        if not patient_rows:
            return {'n_patients': 0, 'mae': np.nan, 'rmse': np.nan, 'r2': np.nan}
        pdf = pd.DataFrame(patient_rows)
        return {
            'n_patients': int(len(pdf)),
            'mae': float(pdf['mae'].mean()),
            'rmse': float(pdf['rmse'].mean()),
            'r2': float(pdf['r2'].dropna().mean()) if pdf['r2'].notna().any() else np.nan,
        }
    base = macro_for('y_base')
    corr = macro_for(corrected_col)
    return {
        'backbone': base,
        'corrected': corr,
        'delta_corrected_vs_backbone': {
            'mae': corr['mae'] - base['mae'],
            'rmse': corr['rmse'] - base['rmse'],
            'r2': corr['r2'] - base['r2'] if np.isfinite(base.get('r2', np.nan)) and np.isfinite(corr.get('r2', np.nan)) else np.nan,
        }
    }


def endpoint_metric_comparison(frame: pd.DataFrame, corrected_col: str = 'y_corrected', min_future_targets: int = 2) -> Dict:
    endpoint_rows = []
    for anchor_key, sub in frame.groupby('anchor_key'):
        sub = sub.sort_values(['future_step', 'horizon_months'])
        if len(sub) < min_future_targets:
            continue
        endpoint_rows.append(sub.iloc[-1])
    if not endpoint_rows:
        return {'n_anchors': 0}
    ep = pd.DataFrame(endpoint_rows)
    base = compute_metrics(ep['y_true'].values, ep['y_base'].values)
    corr = compute_metrics(ep['y_true'].values, ep[corrected_col].values)
    return {
        'n_anchors': int(len(ep)),
        'min_future_targets': int(min_future_targets),
        'mean_endpoint_future_step': float(ep['future_step'].mean()),
        'mean_endpoint_horizon_months': float(ep['horizon_months'].mean()),
        'backbone': base,
        'corrected': corr,
        'delta_corrected_vs_backbone': {
            'mae': corr['mae'] - base['mae'],
            'rmse': corr['rmse'] - base['rmse'],
            'r2': corr['r2'] - base['r2'],
        }
    }


def _fit_anchor_slope(sub: pd.DataFrame, pred_col: str) -> Tuple[float, float]:
    x = sub['horizon_years'].values.astype(float)
    y_true = sub['y_true'].values.astype(float)
    y_pred = sub[pred_col].values.astype(float)
    ok = np.isfinite(x) & np.isfinite(y_true) & np.isfinite(y_pred)
    x = x[ok]
    y_true = y_true[ok]
    y_pred = y_pred[ok]
    if len(x) < 2 or len(np.unique(np.round(x, 6))) < 2:
        return np.nan, np.nan
    true_slope = float(np.polyfit(x, y_true, deg=1)[0])
    pred_slope = float(np.polyfit(x, y_pred, deg=1)[0])
    return true_slope, pred_slope


def slope_metric_comparison(frame: pd.DataFrame, corrected_col: str = 'y_corrected', min_future_targets: int = 2) -> Dict:
    rows = []
    for anchor_key, sub in frame.groupby('anchor_key'):
        sub = sub.sort_values(['future_step', 'horizon_months'])
        if len(sub) < min_future_targets:
            continue
        true_base, pred_base = _fit_anchor_slope(sub, 'y_base')
        true_corr, pred_corr = _fit_anchor_slope(sub, corrected_col)
        if not np.isfinite(true_base) or not np.isfinite(pred_base) or not np.isfinite(pred_corr):
            continue
        rows.append({
            'anchor_key': anchor_key,
            'patient_id': sub['patient_id'].iloc[0],
            'n_targets': int(len(sub)),
            'true_slope': true_base,
            'base_slope': pred_base,
            'corrected_slope': pred_corr,
            'base_abs_error': abs(pred_base - true_base),
            'corrected_abs_error': abs(pred_corr - true_base),
            'base_sq_error': (pred_base - true_base) ** 2,
            'corrected_sq_error': (pred_corr - true_base) ** 2,
            'base_direction_correct': int(np.sign(pred_base) == np.sign(true_base)),
            'corrected_direction_correct': int(np.sign(pred_corr) == np.sign(true_base)),
        })
    if not rows:
        return {'n_anchors': 0}
    sdf = pd.DataFrame(rows)
    base_mae = float(sdf['base_abs_error'].mean())
    corr_mae = float(sdf['corrected_abs_error'].mean())
    base_rmse = float(np.sqrt(sdf['base_sq_error'].mean()))
    corr_rmse = float(np.sqrt(sdf['corrected_sq_error'].mean()))
    return {
        'n_anchors': int(len(sdf)),
        'min_future_targets': int(min_future_targets),
        'slope_unit': 'ADAS points per year',
        'backbone': {
            'slope_mae': base_mae,
            'slope_rmse': base_rmse,
            'direction_accuracy': float(sdf['base_direction_correct'].mean()),
        },
        'corrected': {
            'slope_mae': corr_mae,
            'slope_rmse': corr_rmse,
            'direction_accuracy': float(sdf['corrected_direction_correct'].mean()),
        },
        'delta_corrected_vs_backbone': {
            'slope_mae': corr_mae - base_mae,
            'slope_rmse': corr_rmse - base_rmse,
            'direction_accuracy': float(sdf['corrected_direction_correct'].mean() - sdf['base_direction_correct'].mean()),
        }
    }


def _trajectory_smoothness(y: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    if len(y) < 3:
        return np.nan
    return float(np.mean(np.abs(y[2:] - 2.0 * y[1:-1] + y[:-2])))


def smoothness_metric_comparison(frame: pd.DataFrame, corrected_col: str = 'y_corrected', min_future_targets: int = 3) -> Dict:
    rows = []
    for anchor_key, sub in frame.groupby('anchor_key'):
        sub = sub.sort_values(['future_step', 'horizon_months'])
        if len(sub) < min_future_targets:
            continue
        true_s = _trajectory_smoothness(sub['y_true'].values)
        base_s = _trajectory_smoothness(sub['y_base'].values)
        corr_s = _trajectory_smoothness(sub[corrected_col].values)
        if np.isfinite(base_s) and np.isfinite(corr_s):
            rows.append({
                'anchor_key': anchor_key,
                'patient_id': sub['patient_id'].iloc[0],
                'n_targets': int(len(sub)),
                'true_smoothness': true_s,
                'base_smoothness': base_s,
                'corrected_smoothness': corr_s,
                'base_smoothness_gap_to_true': abs(base_s - true_s) if np.isfinite(true_s) else np.nan,
                'corrected_smoothness_gap_to_true': abs(corr_s - true_s) if np.isfinite(true_s) else np.nan,
            })
    if not rows:
        return {'n_anchors': 0}
    sdf = pd.DataFrame(rows)
    out = {
        'n_anchors': int(len(sdf)),
        'min_future_targets': int(min_future_targets),
        'backbone': {
            'mean_pred_smoothness': float(sdf['base_smoothness'].mean()),
            'mean_gap_to_true': float(sdf['base_smoothness_gap_to_true'].mean()) if sdf['base_smoothness_gap_to_true'].notna().any() else np.nan,
        },
        'corrected': {
            'mean_pred_smoothness': float(sdf['corrected_smoothness'].mean()),
            'mean_gap_to_true': float(sdf['corrected_smoothness_gap_to_true'].mean()) if sdf['corrected_smoothness_gap_to_true'].notna().any() else np.nan,
        },
    }
    out['delta_corrected_vs_backbone'] = {
        'mean_pred_smoothness': out['corrected']['mean_pred_smoothness'] - out['backbone']['mean_pred_smoothness'],
        'mean_gap_to_true': out['corrected']['mean_gap_to_true'] - out['backbone']['mean_gap_to_true'] if np.isfinite(out['corrected']['mean_gap_to_true']) and np.isfinite(out['backbone']['mean_gap_to_true']) else np.nan,
    }
    return out


def build_trend_evaluation(frame: pd.DataFrame, corrected_col: str = 'y_corrected', min_slope_targets: int = 2, min_smooth_targets: int = 3) -> Dict:
    return {
        'overall_sample_level': {
            'backbone': compute_metrics(frame['y_true'].values, frame['y_base'].values),
            'corrected': compute_metrics(frame['y_true'].values, frame[corrected_col].values),
        },
        'future_step_comparison': grouped_metric_comparison(frame, 'future_step', corrected_col=corrected_col),
        'horizon_bin_comparison': grouped_metric_comparison(frame, 'horizon_bin', corrected_col=corrected_col),
        'patient_macro_comparison': patient_macro_metric_comparison(frame, corrected_col=corrected_col),
        'endpoint_comparison': endpoint_metric_comparison(frame, corrected_col=corrected_col, min_future_targets=min_slope_targets),
        'slope_comparison': slope_metric_comparison(frame, corrected_col=corrected_col, min_future_targets=min_slope_targets),
        'smoothness_comparison': smoothness_metric_comparison(frame, corrected_col=corrected_col, min_future_targets=min_smooth_targets),
    }


def save_grouped_metric_rows(rows: List[Dict], path: str) -> None:
    flat = []
    for row in rows:
        out = {'group_col': row.get('group_col'), 'group': row.get('group'), 'n': row.get('n')}
        for prefix in ['backbone', 'corrected']:
            for k, v in row.get(prefix, {}).items():
                out[f'{prefix}_{k}'] = v
        for k, v in row.get('delta_corrected_vs_backbone', {}).items():
            out[f'delta_{k}'] = v
        flat.append(out)
    pd.DataFrame(flat).to_csv(path, index=False)


def correction_diagnostics(frame: pd.DataFrame, pred_col: str = 'y_corrected') -> Dict[str, float]:
    if len(frame) == 0:
        return {
            'n': 0,
            'mean_base_abs_error': np.nan,
            'mean_corrected_abs_error': np.nan,
            'mean_gain': np.nan,
            'median_gain': np.nan,
            'helpful_rate': np.nan,
            'harmful_rate': np.nan,
            'neutral_rate': np.nan,
            'mean_abs_correction': np.nan,
        }
    y_true = frame['y_true'].values.astype(float)
    y_base = frame['y_base'].values.astype(float)
    y_corr = frame[pred_col].values.astype(float)
    base_abs = np.abs(y_base - y_true)
    corr_abs = np.abs(y_corr - y_true)
    gain = base_abs - corr_abs
    correction = y_corr - y_base
    eps = 1e-8
    return {
        'n': int(len(frame)),
        'mean_base_abs_error': float(np.mean(base_abs)),
        'mean_corrected_abs_error': float(np.mean(corr_abs)),
        'mean_gain': float(np.mean(gain)),
        'median_gain': float(np.median(gain)),
        'helpful_rate': float(np.mean(gain > eps)),
        'harmful_rate': float(np.mean(gain < -eps)),
        'neutral_rate': float(np.mean(np.abs(gain) <= eps)),
        'mean_abs_correction': float(np.mean(np.abs(correction))),
    }


def build_correction_diagnostics(frame: pd.DataFrame, pred_col: str = 'y_corrected') -> Dict:
    out = {'overall': correction_diagnostics(frame, pred_col)}

    future_step_rows = []
    if 'future_step' in frame.columns:
        for g, sub in frame.groupby('future_step', dropna=False):
            row = {'group_col': 'future_step', 'group': str(g)}
            row.update(correction_diagnostics(sub, pred_col))
            future_step_rows.append(row)
    out['by_future_step'] = future_step_rows

    horizon_rows = []
    if 'horizon_bin' in frame.columns:
        for g, sub in frame.groupby('horizon_bin', dropna=False):
            row = {'group_col': 'horizon_bin', 'group': str(g)}
            row.update(correction_diagnostics(sub, pred_col))
            horizon_rows.append(row)
    out['by_horizon_bin'] = horizon_rows

    subset_rows = []
    masks = build_subset_masks(frame)
    for name, mask in masks.items():
        row = {'group_col': 'subset', 'group': name}
        row.update(correction_diagnostics(frame.loc[mask].copy(), pred_col))
        subset_rows.append(row)
    out['by_subset'] = subset_rows
    return out


def save_correction_diagnostic_rows(rows: List[Dict], path: str) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


# ============================================================
# Main pipeline
# ============================================================


# ============================================================
# HARC_ADAS v9.3 interpretability export helpers
# ============================================================

def _horizon_bin_label_from_months(months: float) -> str:
    try:
        m = float(months)
    except Exception:
        return 'unknown'
    if not np.isfinite(m):
        return 'unknown'
    if m <= 18.0:
        return '12m'
    if m <= 30.0:
        return '24m'
    if m <= 42.0:
        return '36m'
    if m <= 54.0:
        return '48m'
    return '>54m'


def build_interpretability_sample_frame(frame: pd.DataFrame, split_name: str, mri_cols: List[str], fdg_cols: List[str], abeta_cols: List[str]) -> pd.DataFrame:
    """Create sample-level interpretability data for downstream analysis.

    The frame is expected to be the corrected prediction frame after merging
    model diagnostics from ``predict_correction_with_meta``. This function does
    not alter model predictions; it adds standardized, analysis-ready columns.
    """
    out = frame.copy()
    out['split'] = split_name
    if 'y_backbone' not in out.columns and 'y_base' in out.columns:
        out['y_backbone'] = out['y_base']
    if 'y_corrected' in out.columns and 'y_backbone' in out.columns:
        out['correction_final_from_prediction'] = out['y_corrected'] - out['y_backbone']
    if 'y_true' in out.columns and 'y_backbone' in out.columns:
        out['error_backbone'] = out['y_backbone'] - out['y_true']
        out['abs_error_backbone'] = np.abs(out['error_backbone'])
        out['true_backbone_residual'] = out['y_true'] - out['y_backbone']
    if 'y_true' in out.columns and 'y_corrected' in out.columns:
        out['error_corrected'] = out['y_corrected'] - out['y_true']
        out['abs_error_corrected'] = np.abs(out['error_corrected'])
    if 'abs_error_backbone' in out.columns and 'abs_error_corrected' in out.columns:
        out['delta_abs_error_corrected_minus_backbone'] = out['abs_error_corrected'] - out['abs_error_backbone']
        out['helpful_flag'] = (out['delta_abs_error_corrected_minus_backbone'] < 0).astype(int)
        out['harmful_flag'] = (out['delta_abs_error_corrected_minus_backbone'] > 0).astype(int)
    if 'horizon_months' in out.columns:
        out['horizon_bin_interpretability'] = out['horizon_months'].apply(_horizon_bin_label_from_months)
        out['short_horizon_flag'] = (pd.to_numeric(out['horizon_months'], errors='coerce') <= 18.0).astype(int)
        out['long_horizon_flag'] = (pd.to_numeric(out['horizon_months'], errors='coerce') > 36.0).astype(int)

    # Harmonize availability columns.
    for c in ['has_csf', 'has_mri', 'has_fdg', 'has_abeta', 'has_any_image']:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors='coerce').fillna(0).astype(float)
    if 'has_any_effective_image' not in out.columns:
        if 'has_any_image' in out.columns:
            out['has_any_effective_image'] = out['has_any_image']
        else:
            cols = [c for c in ['has_mri', 'has_fdg', 'has_abeta'] if c in out.columns]
            if cols:
                out['has_any_effective_image'] = (out[cols].sum(axis=1) > 0).astype(float)
            else:
                out['has_any_effective_image'] = 0.0
    out['subgroup_interpretability'] = np.where(
        (out.get('has_csf', 0).astype(float) >= 0.5) & (out['has_any_effective_image'].astype(float) >= 0.5),
        'CSF+image',
        np.where((out.get('has_csf', 0).astype(float) >= 0.5), 'CSF-only', 'other')
    )

    # Absolute correction terms and contribution ratios.
    for src, dst in [
        ('corr_csf', 'abs_corr_csf'),
        ('corr_mri', 'abs_corr_mri'),
        ('corr_fdg', 'abs_corr_fdg'),
        ('corr_abeta', 'abs_corr_abeta'),
        ('corr_img', 'abs_corr_img'),
        ('correction', 'abs_corr_total'),
        ('correction_final_from_prediction', 'abs_corr_total_from_prediction'),
    ]:
        if src in out.columns:
            out[dst] = np.abs(pd.to_numeric(out[src], errors='coerce'))
    component_abs_cols = [c for c in ['abs_corr_csf', 'abs_corr_mri', 'abs_corr_fdg', 'abs_corr_abeta'] if c in out.columns]
    if component_abs_cols:
        denom = out[component_abs_cols].sum(axis=1).replace(0, np.nan)
        for c in component_abs_cols:
            out[c.replace('abs_corr_', 'relative_contribution_')] = out[c] / denom
        out['relative_contribution_image'] = out[[c for c in ['abs_corr_mri', 'abs_corr_fdg', 'abs_corr_abeta'] if c in out.columns]].sum(axis=1) / denom

    out['roi_feature_list_mri'] = ';'.join(mri_cols)
    out['roi_feature_list_fdg'] = ';'.join(fdg_cols)
    out['roi_feature_list_abeta'] = ';'.join(abeta_cols)
    return out


def _mean_abs_err(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    ok = mask & np.isfinite(y_true) & np.isfinite(y_pred)
    if ok.sum() == 0:
        return np.nan
    return float(np.mean(np.abs(y_pred[ok] - y_true[ok])))


def run_roi_zero_perturbation_importance(
    model,
    frame: pd.DataFrame,
    context_arr: np.ndarray,
    csf_arr: np.ndarray,
    mri_arr: np.ndarray,
    fdg_arr: np.ndarray,
    abeta_arr: np.ndarray,
    quality_arr: np.ndarray,
    sample_weight: np.ndarray,
    device,
    correction_batch_size: int,
    num_workers: int,
    mri_cols: List[str],
    fdg_cols: List[str],
    abeta_cols: List[str],
) -> pd.DataFrame:
    """Estimate ROI importance by setting one standardized ROI input to zero.

    Importance is evaluated on all test samples and on samples where the
    corresponding modality is effectively available. Since the correction model
    uses standardized ROI arrays, zero corresponds to removing the subject-level
    deviation for that ROI.
    """
    if 'y_corrected' not in frame.columns:
        raise KeyError('frame must already contain y_corrected before ROI perturbation.')
    rows = []
    y_true = pd.to_numeric(frame['y_true'], errors='coerce').values.astype(float)
    y_orig = pd.to_numeric(frame['y_corrected'], errors='coerce').values.astype(float)
    all_mask = np.ones(len(frame), dtype=bool)
    horizon_months = pd.to_numeric(frame.get('horizon_months', pd.Series(np.nan, index=frame.index)), errors='coerce').values.astype(float)
    long_mask = horizon_months > 36.0

    modality_specs = [
        ('MRI', 'mri', mri_cols, mri_arr, 'has_mri'),
        ('FDG', 'fdg', fdg_cols, fdg_arr, 'has_fdg'),
        ('ABETA', 'abeta', abeta_cols, abeta_arr, 'has_abeta'),
    ]
    for modality_label, arr_name, roi_cols, base_arr, has_col in modality_specs:
        if base_arr is None or len(roi_cols) == 0:
            continue
        if base_arr.shape[1] < len(roi_cols):
            print(f'[Warn] {modality_label}: array dimension {base_arr.shape[1]} is smaller than ROI list length {len(roi_cols)}; truncating ROI list.')
        n_roi = min(base_arr.shape[1], len(roi_cols))
        if has_col in frame.columns:
            effective_mask = pd.to_numeric(frame[has_col], errors='coerce').fillna(0).values.astype(float) >= 0.5
        else:
            effective_mask = np.ones(len(frame), dtype=bool)
        for j in range(n_roi):
            mri_p = np.array(mri_arr, copy=True)
            fdg_p = np.array(fdg_arr, copy=True)
            abeta_p = np.array(abeta_arr, copy=True)
            if arr_name == 'mri':
                mri_p[:, j] = 0.0
            elif arr_name == 'fdg':
                fdg_p[:, j] = 0.0
            elif arr_name == 'abeta':
                abeta_p[:, j] = 0.0
            loader = DataLoader(
                CorrectionDataset(frame, context_arr, csf_arr, mri_p, fdg_p, abeta_p, quality_arr, sample_weight),
                batch_size=correction_batch_size,
                shuffle=False,
                collate_fn=collate_correction,
                num_workers=num_workers,
            )
            _, pred_df = predict_correction_with_meta(model, loader, device)
            y_pert = pd.to_numeric(pred_df['y_corrected'], errors='coerce').values.astype(float)
            rows.append({
                'Modality': modality_label,
                'ROI_Index': j,
                'ROI': roi_cols[j],
                'N_All': int(all_mask.sum()),
                'N_Effective': int(effective_mask.sum()),
                'N_Long_Effective': int((effective_mask & long_mask).sum()),
                'Original_MAE_All': _mean_abs_err(y_true, y_orig, all_mask),
                'Perturbed_MAE_All': _mean_abs_err(y_true, y_pert, all_mask),
                'Delta_MAE_All': _mean_abs_err(y_true, y_pert, all_mask) - _mean_abs_err(y_true, y_orig, all_mask),
                'Original_MAE_Effective': _mean_abs_err(y_true, y_orig, effective_mask),
                'Perturbed_MAE_Effective': _mean_abs_err(y_true, y_pert, effective_mask),
                'Delta_MAE_Effective': _mean_abs_err(y_true, y_pert, effective_mask) - _mean_abs_err(y_true, y_orig, effective_mask),
                'Original_MAE_Long_Effective': _mean_abs_err(y_true, y_orig, effective_mask & long_mask),
                'Perturbed_MAE_Long_Effective': _mean_abs_err(y_true, y_pert, effective_mask & long_mask),
                'Delta_MAE_Long_Effective': _mean_abs_err(y_true, y_pert, effective_mask & long_mask) - _mean_abs_err(y_true, y_orig, effective_mask & long_mask),
                'Prediction_Sensitivity_All': float(np.nanmean(np.abs(y_pert - y_orig))),
                'Prediction_Sensitivity_Effective': float(np.nanmean(np.abs(y_pert[effective_mask] - y_orig[effective_mask]))) if effective_mask.sum() > 0 else np.nan,
                'Prediction_Sensitivity_Long_Effective': float(np.nanmean(np.abs(y_pert[effective_mask & long_mask] - y_orig[effective_mask & long_mask]))) if (effective_mask & long_mask).sum() > 0 else np.nan,
            })
    out = pd.DataFrame(rows)
    if len(out) > 0:
        out['Rank_By_Delta_MAE_Effective'] = out['Delta_MAE_Effective'].rank(ascending=False, method='min')
        out['Rank_By_Sensitivity_Effective'] = out['Prediction_Sensitivity_Effective'].rank(ascending=False, method='min')
        out['Rank_Within_Modality_By_Delta_MAE'] = out.groupby('Modality')['Delta_MAE_Effective'].rank(ascending=False, method='min')
        out['Rank_Within_Modality_By_Sensitivity'] = out.groupby('Modality')['Prediction_Sensitivity_Effective'].rank(ascending=False, method='min')
    return out

def main(args):
    # v9.3 fixed-split multi-seed protocol:
    #   split_seed controls only patient-level train/val/test split.
    #   train_seed controls model initialization, DataLoader shuffle, dropout, CUDA randomness,
    #   and the training randomness of final / OOF backbone and correction models.
    if getattr(args, 'train_seed', None) is None:
        args.train_seed = int(args.seed) if getattr(args, 'seed', None) is not None else 42
    if getattr(args, 'oof_seed', None) is None:
        args.oof_seed = int(args.split_seed)
    args.train_seed = int(args.train_seed)
    args.split_seed = int(args.split_seed)
    args.oof_seed = int(args.oof_seed)

    if not getattr(args, 'no_seed_output_subdir', False):
        args.output_dir = os.path.join(args.output_dir, f'split{args.split_seed}_train{args.train_seed}')

    set_seed(args.train_seed)
    ensure_dir(args.output_dir)
    device = torch.device('cuda' if torch.cuda.is_available() and not args.force_cpu else 'cpu')
    print(f'[Info] Device: {device}')
    print(f'[Info] Fixed-split multi-seed mode: split_seed={args.split_seed}, train_seed={args.train_seed}, oof_seed={args.oof_seed}')
    print(f'[Info] Output directory: {args.output_dir}')
    print(f'[Info] HARC-ADAS A2/v9.3 final mode: ROI-token Transformer adapter enabled = {not args.no_transformer_adapter}')
    if args.no_transformer_adapter:
        print('[Info] ROI-token Transformer adapter is DISABLED by default; ROI-derived image features are still retained via gated residual and shortcut branches.')

    df = load_main_table(args.data_path, args.sheet_name)
    print(f'[Info] Loaded dataframe: {df.shape}')

    if 'patient_id' not in df.columns:
        raise KeyError('`patient_id` column is required.')
    if 'delta_time' not in df.columns:
        raise KeyError('`delta_time` column is required.')
    if 'PTGENDER' in df.columns:
        df['PTGENDER'] = normalize_gender_column(df['PTGENDER'])

    df['patient_id'] = df['patient_id'].astype(str)

    feature_cols = get_backbone_feature_columns(df)
    mri_requested = parse_optional_col_list(args.mri_roi_cols) or LOWDIM_MRI_DEFAULT_COLS
    fdg_requested = parse_optional_col_list(args.fdg_roi_cols) or LOWDIM_FDG_DEFAULT_COLS
    abeta_requested = parse_optional_col_list(args.abeta_roi_cols) or LOWDIM_ABETA_DEFAULT_COLS
    mri_cols = resolve_lowdim_roi_feature_cols(df, mri_requested, 'MRI')
    fdg_cols = resolve_lowdim_roi_feature_cols(df, fdg_requested, 'FDG')
    abeta_cols = resolve_lowdim_roi_feature_cols(df, abeta_requested, 'ABETA')
    print(f'[Info] Low-dim MRI ROI cols ({len(mri_cols)}): {mri_cols}')
    print(f'[Info] Low-dim FDG ROI cols ({len(fdg_cols)}): {fdg_cols}')
    print(f'[Info] Low-dim ABETA ROI cols ({len(abeta_cols)}): {abeta_cols}')

    patient_ids = sorted(df['patient_id'].dropna().astype(str).unique().tolist())
    if str(getattr(args, 'split_json_path', '')).strip():
        train_ids, val_ids, test_ids, split_payload = load_patient_split_json(args.split_json_path, patient_ids)
        print(f'[Info] Loaded fixed patient split from: {args.split_json_path}')
        print(f'[Info] Saved split metadata: split_seed={split_payload.get("split_seed", "NA")}, train_ratio={split_payload.get("train_ratio", "NA")}, val_ratio={split_payload.get("val_ratio", "NA")}')
    else:
        train_ids, val_ids, test_ids = split_patients_by_id(patient_ids, args.train_ratio, args.val_ratio, args.split_seed)
    print(f'[Info] Patient split sizes: train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}')

    split_save_path = str(getattr(args, 'save_split_json', '')).strip()
    if not split_save_path:
        split_save_path = os.path.join(args.output_dir, f'fixed_patient_split_seed{args.split_seed}.json')
    save_patient_split_json(split_save_path, train_ids, val_ids, test_ids, args.split_seed, args.train_ratio, args.val_ratio)
    print(f'[Info] Fixed patient split saved to: {split_save_path}')

    spec = fit_normalization_stats(df, train_ids, feature_cols)

    print(f'[Info] v9.3 correction cohort filter: {args.cohort_filter} -> {V92_COHORT_RULE_TEXT.get(args.cohort_filter, args.cohort_filter)}')
    built_samples = {}
    split_patient_sets = [('train', train_ids), ('val', val_ids), ('test', test_ids)]
    for split_name, split_ids in tqdm(split_patient_sets, desc='Building Task-C samples', unit='split'):
        built_samples[split_name] = make_samples(
            df, split_ids, spec, mri_cols, fdg_cols, abeta_cols,
            min_history=args.min_history, max_future_visits=args.max_future_visits,
            min_future_targets=args.min_future_targets, delta_time_unit=args.delta_time_unit,
            use_image_history_memory=not args.no_image_history_memory,
            mri_memory_tau_months=args.mri_memory_tau_months,
            fdg_memory_tau_months=args.fdg_memory_tau_months,
            abeta_memory_tau_months=args.abeta_memory_tau_months,
            mri_memory_max_months=args.mri_memory_max_months,
            fdg_memory_max_months=args.fdg_memory_max_months,
            abeta_memory_max_months=args.abeta_memory_max_months,
        )

    pre_filter_counts = {k: len(v) for k, v in built_samples.items()}

    # v9.3 strategy:
    #   - Backbone is trained on the full Task-C train split to avoid the v9.0 small-cohort collapse.
    #   - Residual correction is trained/selected/evaluated only on the requested cohort.
    all_train_samples = built_samples['train']
    all_val_samples = built_samples['val']
    all_test_samples = built_samples['test']

    train_samples = filter_samples_by_cohort(all_train_samples, args.cohort_filter)
    val_samples = filter_samples_by_cohort(all_val_samples, args.cohort_filter)
    test_samples = filter_samples_by_cohort(all_test_samples, args.cohort_filter)

    modality_usage_rows = [
        summarize_modality_usage(train_samples, 'train_correction', args.cohort_filter, pre_filter_counts.get('train')),
        summarize_modality_usage(val_samples, 'val_correction', args.cohort_filter, pre_filter_counts.get('val')),
        summarize_modality_usage(test_samples, 'test_correction', args.cohort_filter, pre_filter_counts.get('test')),
    ]
    modality_usage_df = pd.DataFrame(modality_usage_rows)
    modality_usage_df.to_csv(os.path.join(args.output_dir, 'v9_3_modality_usage_by_split.csv'), index=False)
    print_modality_usage_table(modality_usage_rows)

    if len(train_samples) == 0 or len(val_samples) == 0 or len(test_samples) == 0:
        raise RuntimeError(
            'The v9.3 correction cohort filter produced an empty split. ' 
            f'Counts after filter: train={len(train_samples)}, val={len(val_samples)}, test={len(test_samples)}. ' 
            'Try a different seed, split ratio, or cohort_filter.'
        )
    print(f'[Info] Full backbone sample counts: train={len(all_train_samples)}, val={len(all_val_samples)}, test={len(all_test_samples)}')
    print(f'[Info] Correction cohort sample counts: train={len(train_samples)}, val={len(val_samples)}, test={len(test_samples)}')

    # Final backbone training
    backbone_ckpt_path = os.path.join(args.output_dir, 'backbone_best.pt')
    backbone_model, backbone_hist_df, best_epoch, best_val_mae = train_backbone_once(
        train_samples=all_train_samples,
        val_samples=all_val_samples,
        spec=spec,
        device=device,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        epochs=args.backbone_epochs,
        patience=args.backbone_patience,
        seed=args.train_seed,
        num_workers=args.num_workers,
        ckpt_path=backbone_ckpt_path,
    )
    backbone_hist_df.to_csv(os.path.join(args.output_dir, 'backbone_training_history.csv'), index=False)
    x_mean = torch.tensor(spec.empirical_mean, dtype=torch.float32, device=device)

    # Predict the full-data-trained backbone only on the correction cohort for residual training/evaluation.
    train_loader_backbone = DataLoader(LongitudinalSampleDataset(train_samples), batch_size=args.batch_size, shuffle=False, collate_fn=collate_longitudinal, num_workers=args.num_workers)
    val_loader_backbone = DataLoader(LongitudinalSampleDataset(val_samples), batch_size=args.batch_size, shuffle=False, collate_fn=collate_longitudinal, num_workers=args.num_workers)
    test_loader_backbone = DataLoader(LongitudinalSampleDataset(test_samples), batch_size=args.batch_size, shuffle=False, collate_fn=collate_longitudinal, num_workers=args.num_workers)

    train_backbone_metrics, train_pred_df, train_hidden_mat = predict_with_meta(backbone_model, train_loader_backbone, device, x_mean, return_hidden=True)
    val_backbone_metrics, val_pred_df, val_hidden_mat = predict_with_meta(backbone_model, val_loader_backbone, device, x_mean, return_hidden=True)
    test_backbone_metrics, test_pred_df, test_hidden_mat = predict_with_meta(backbone_model, test_loader_backbone, device, x_mean, return_hidden=True)

    train_pred_df.to_csv(os.path.join(args.output_dir, 'backbone_train_predictions.csv'), index=False)
    val_pred_df.to_csv(os.path.join(args.output_dir, 'backbone_val_predictions.csv'), index=False)
    test_pred_df.to_csv(os.path.join(args.output_dir, 'backbone_test_predictions.csv'), index=False)

    val_base_persist = compute_metrics(val_pred_df['y_true'].values.astype(np.float32), np.array([s['current_adas'] for s in val_samples], dtype=np.float32))
    test_base_persist = compute_metrics(test_pred_df['y_true'].values.astype(np.float32), np.array([s['current_adas'] for s in test_samples], dtype=np.float32))

    # OOF predictions for train correction targets.
    # Each OOF backbone is trained on all full Task-C training patients except the held-out
    # correction-cohort patients. Predictions/hidden states are collected only for the
    # correction-cohort samples, preventing patient leakage while preserving a strong ADAS backbone.
    eligible_train_ids_sorted = sorted({str(s['patient_id']) for s in train_samples})
    n_oof_splits = min(int(args.oof_folds), len(eligible_train_ids_sorted))
    if n_oof_splits < 2:
        raise RuntimeError(f'Not enough v9.3 eligible correction-training patients for OOF: {len(eligible_train_ids_sorted)}')
    print(f'[Info] Starting OOF backbone predictions for correction train cohort with {n_oof_splits} folds over {len(eligible_train_ids_sorted)} eligible patients; each fold trains on all remaining train patients...')
    train_ids_sorted = eligible_train_ids_sorted
    key_to_idx = {s['sample_key']: i for i, s in enumerate(train_samples)}
    oof_pred = np.full((len(train_samples),), np.nan, dtype=np.float32)
    oof_hidden = np.full((len(train_samples), args.hidden_dim), np.nan, dtype=np.float32)
    kf = KFold(n_splits=n_oof_splits, shuffle=True, random_state=args.oof_seed)
    full_train_id_set = set(str(x) for x in train_ids)

    fold_iter = tqdm(enumerate(kf.split(train_ids_sorted), start=1), total=n_oof_splits, desc='OOF folds', unit='fold')
    for fold_idx, (_, fold_idx_arr) in fold_iter:
        fold_valid_ids = {train_ids_sorted[i] for i in fold_idx_arr}
        fold_train_ids = full_train_id_set - fold_valid_ids
        fold_spec = fit_normalization_stats(df, fold_train_ids, feature_cols)
        fold_train_samples_raw = make_samples(df, fold_train_ids, fold_spec, mri_cols, fdg_cols, abeta_cols, min_history=args.min_history, max_future_visits=args.max_future_visits, min_future_targets=args.min_future_targets, delta_time_unit=args.delta_time_unit, use_image_history_memory=not args.no_image_history_memory, mri_memory_tau_months=args.mri_memory_tau_months, fdg_memory_tau_months=args.fdg_memory_tau_months, abeta_memory_tau_months=args.abeta_memory_tau_months, mri_memory_max_months=args.mri_memory_max_months, fdg_memory_max_months=args.fdg_memory_max_months, abeta_memory_max_months=args.abeta_memory_max_months)
        fold_valid_samples_raw = make_samples(df, fold_valid_ids, fold_spec, mri_cols, fdg_cols, abeta_cols, min_history=args.min_history, max_future_visits=args.max_future_visits, min_future_targets=args.min_future_targets, delta_time_unit=args.delta_time_unit, use_image_history_memory=not args.no_image_history_memory, mri_memory_tau_months=args.mri_memory_tau_months, fdg_memory_tau_months=args.fdg_memory_tau_months, abeta_memory_tau_months=args.abeta_memory_tau_months, mri_memory_max_months=args.mri_memory_max_months, fdg_memory_max_months=args.fdg_memory_max_months, abeta_memory_max_months=args.abeta_memory_max_months)
        fold_valid_samples = filter_samples_by_cohort(fold_valid_samples_raw, args.cohort_filter)
        if len(fold_train_samples_raw) == 0 or len(fold_valid_samples_raw) == 0 or len(fold_valid_samples) == 0:
            raise RuntimeError(f'OOF fold {fold_idx} has empty samples: full_train={len(fold_train_samples_raw)}, full_valid={len(fold_valid_samples_raw)}, correction_valid={len(fold_valid_samples)}')
        fold_model, _, fold_best_epoch, fold_best_mae = train_backbone_once(
            train_samples=fold_train_samples_raw,
            val_samples=fold_valid_samples_raw,
            spec=fold_spec,
            device=device,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            lr=args.lr,
            weight_decay=args.weight_decay,
            batch_size=args.batch_size,
            epochs=args.backbone_epochs,
            patience=args.backbone_patience,
            seed=args.train_seed + fold_idx,
            num_workers=args.num_workers,
            ckpt_path=None,
        )
        fold_loader = DataLoader(LongitudinalSampleDataset(fold_valid_samples), batch_size=args.batch_size, shuffle=False, collate_fn=collate_longitudinal, num_workers=args.num_workers)
        fold_x_mean = torch.tensor(fold_spec.empirical_mean, dtype=torch.float32, device=device)
        _, fold_pred_df, fold_hidden_mat = predict_with_meta(fold_model, fold_loader, device, fold_x_mean, return_hidden=True)
        if len(fold_pred_df) != fold_hidden_mat.shape[0]:
            raise RuntimeError('Fold prediction dataframe and hidden matrix size mismatch.')
        for row_idx, (_, row) in enumerate(fold_pred_df.iterrows()):
            sample_key = row['sample_key']
            idx_global = key_to_idx.get(sample_key, None)
            if idx_global is not None:
                oof_pred[idx_global] = float(row['y_pred'])
                oof_hidden[idx_global] = fold_hidden_mat[row_idx]
        print(f'[Info] OOF fold {fold_idx}/{n_oof_splits}: best_epoch={fold_best_epoch}, best_val_mae={fold_best_mae:.4f}, n_samples={len(fold_valid_samples)}')

    if np.isnan(oof_pred).any() or np.isnan(oof_hidden).any():
        raise RuntimeError('OOF predictions or OOF hidden states contain missing values. Check fold/sample alignment.')

    # Build correction frames
    train_frame = build_residual_frame(train_samples, oof_pred, oof_hidden, split_name='train')
    val_frame = build_residual_frame(val_samples, val_pred_df['y_pred'].values.astype(np.float32), val_hidden_mat.astype(np.float32), split_name='val')
    test_frame = build_residual_frame(test_samples, test_pred_df['y_pred'].values.astype(np.float32), test_hidden_mat.astype(np.float32), split_name='test')

    # ROI feature branches + quality features
    train_frame, val_frame, test_frame, train_pack, val_pack, test_pack, raw_bundles, raw_image_summary = add_raw_image_features_and_quality(
        train_frame, val_frame, test_frame,
        train_samples, val_samples, test_samples,
        tau_days=args.quality_tau_days,
        salience_clip=args.salience_clip,
        max_gap_days=args.max_gap_days,
        image_history_memory_scale=args.image_history_memory_scale,
        image_history_long_memory_scale=args.image_history_long_memory_scale,
        image_history_horizon_start_months=args.image_history_horizon_start_months,
        image_history_horizon_end_months=args.image_history_horizon_end_months,
        image_history_token_scale_power=args.image_history_token_scale_power,
        scale_historical_token_content=not args.no_scale_historical_token_content,
    )

    train_frame.to_csv(os.path.join(args.output_dir, 'correction_train_table.csv'), index=False)
    val_frame.to_csv(os.path.join(args.output_dir, 'correction_val_table.csv'), index=False)
    test_frame.to_csv(os.path.join(args.output_dir, 'correction_test_table.csv'), index=False)

    feature_groups = get_correction_feature_groups(train_frame)
    context_bundle = fit_fill_and_scale(train_frame, feature_groups['context'], do_scale=True)
    csf_bundle = fit_fill_and_scale(train_frame, feature_groups['csf'], do_scale=True)

    context_train = transform_with_bundle(train_frame, context_bundle)
    context_val = transform_with_bundle(val_frame, context_bundle)
    context_test = transform_with_bundle(test_frame, context_bundle)

    csf_train = transform_with_bundle(train_frame, csf_bundle)
    csf_val = transform_with_bundle(val_frame, csf_bundle)
    csf_test = transform_with_bundle(test_frame, csf_bundle)

    sample_weight_train = make_sample_weights(train_frame, extra_weight=args.extra_modality_weight)
    sample_weight_val = np.ones((len(val_frame),), dtype=np.float32)
    sample_weight_test = np.ones((len(test_frame),), dtype=np.float32)

    correction_ckpt_path = os.path.join(args.output_dir, 'correction_best.pt')
    correction_model, correction_hist_df, correction_best_epoch, correction_best_val_mae, correction_best_selection_score, correction_best_selection_breakdown = train_gated_correction(
        train_frame=train_frame,
        val_frame=val_frame,
        context_train=context_train,
        context_val=context_val,
        csf_train=csf_train,
        csf_val=csf_val,
        train_pack=train_pack,
        val_pack=val_pack,
        sample_weight_train=sample_weight_train,
        sample_weight_val=sample_weight_val,
        device=device,
        correction_hidden_dim=args.correction_hidden_dim,
        correction_dropout=args.correction_dropout,
        correction_lr=args.correction_lr,
        correction_weight_decay=args.correction_weight_decay,
        correction_batch_size=args.correction_batch_size,
        correction_epochs=args.correction_epochs,
        correction_patience=args.correction_patience,
        gate_l1=args.gate_l1,
        image_gate_penalty=args.image_gate_penalty,
        delta_l2=args.delta_l2,
        csf_image_overlap_penalty=args.csf_image_overlap_penalty,
        csf_image_corr_penalty=args.csf_image_corr_penalty,
        safe_correction_loss_weight=args.safe_correction_loss_weight,
        safe_correction_margin=args.safe_correction_margin,
        direction_loss_weight=args.direction_loss_weight,
        direction_residual_threshold=args.direction_residual_threshold,
        num_workers=args.num_workers,
        seed=args.train_seed,
        ckpt_path=correction_ckpt_path,
        csf_gate_bias_init=args.csf_gate_bias_init,
        image_gate_bias_init=args.image_gate_bias_init,
        max_abs_delta_csf=args.max_abs_delta_csf,
        max_abs_delta_img=args.max_abs_delta_img,
        csf_image_tradeoff=args.csf_image_tradeoff,
        joint_img_tradeoff=args.joint_img_tradeoff,
        min_image_scale_when_csf=args.min_image_scale_when_csf,
        use_horizon_gate=(not args.no_horizon_gate),
        horizon_gate_min_scale=args.horizon_gate_min_scale,
        horizon_gate_max_scale=args.horizon_gate_max_scale,
        horizon_gate_start_months=args.horizon_gate_start_months,
        horizon_gate_end_months=args.horizon_gate_end_months,
        short_horizon_safe_loss_weight=args.short_horizon_safe_loss_weight,
        short_horizon_safe_months=args.short_horizon_safe_months,
        short_horizon_cap_months=args.short_horizon_cap_months,
        mid_horizon_cap_months=args.mid_horizon_cap_months,
        short_horizon_final_cap=args.short_horizon_final_cap,
        mid_horizon_final_cap=args.mid_horizon_final_cap,
        long_horizon_final_cap=args.long_horizon_final_cap,
        use_transformer_adapter=(not args.no_transformer_adapter),
        transformer_layers=args.transformer_adapter_layers,
        transformer_heads=args.transformer_adapter_heads,
        transformer_ffn_dim=args.transformer_adapter_ffn_dim,
        transformer_dropout=args.transformer_adapter_dropout,
        transformer_adapter_scale=args.transformer_adapter_scale,
        use_modality_shortcut=(not args.no_modality_shortcut),
        shortcut_scale_csf=args.shortcut_scale_csf,
        shortcut_scale_mri=args.shortcut_scale_mri,
        shortcut_scale_fdg=args.shortcut_scale_fdg,
        shortcut_scale_abeta=args.shortcut_scale_abeta,
        historical_shortcut_scale=args.historical_shortcut_scale,
        shortcut_gate_bias_init=args.shortcut_gate_bias_init,
        shortcut_l2_weight=args.shortcut_l2_weight,
        shortcut_safe_loss_weight=args.shortcut_safe_loss_weight,
        shortcut_safe_margin=args.shortcut_safe_margin,
        correction_selection_metric=args.correction_selection_metric,
        selection_long_horizon_min_months=args.selection_long_horizon_min_months,
        selection_weight_overall=args.selection_weight_overall,
        selection_weight_long=args.selection_weight_long,
        selection_weight_endpoint=args.selection_weight_endpoint,
        selection_weight_slope=args.selection_weight_slope,
        selection_min_slope_targets=args.trend_min_slope_targets,
        short_selection_penalty_weight=args.short_selection_penalty_weight,
        short_selection_margin=args.short_selection_margin,
    )
    correction_hist_df.to_csv(os.path.join(args.output_dir, 'correction_training_history.csv'), index=False)

    train_corr_loader = DataLoader(CorrectionDataset(train_frame, context_train, csf_train, train_pack['mri'], train_pack['fdg'], train_pack['abeta'], train_pack['quality'], sample_weight_train), batch_size=args.correction_batch_size, shuffle=False, collate_fn=collate_correction, num_workers=args.num_workers)
    val_corr_loader = DataLoader(CorrectionDataset(val_frame, context_val, csf_val, val_pack['mri'], val_pack['fdg'], val_pack['abeta'], val_pack['quality'], sample_weight_val), batch_size=args.correction_batch_size, shuffle=False, collate_fn=collate_correction, num_workers=args.num_workers)
    test_corr_loader = DataLoader(CorrectionDataset(test_frame, context_test, csf_test, test_pack['mri'], test_pack['fdg'], test_pack['abeta'], test_pack['quality'], sample_weight_test), batch_size=args.correction_batch_size, shuffle=False, collate_fn=collate_correction, num_workers=args.num_workers)

    corrected_train_metrics, corrected_train_pred_df = predict_correction_with_meta(correction_model, train_corr_loader, device)
    corrected_val_metrics, corrected_val_pred_df = predict_correction_with_meta(correction_model, val_corr_loader, device)
    corrected_test_metrics, corrected_test_pred_df = predict_correction_with_meta(correction_model, test_corr_loader, device)

    merge_cols = [
        'sample_key', 'y_corrected',
        'y_pred_no_shortcut',
        'gate_csf', 'gate_img', 'gate_mri', 'gate_fdg', 'gate_abeta',
        'shortcut_gate_csf', 'shortcut_gate_mri', 'shortcut_gate_fdg', 'shortcut_gate_abeta',
        'delta_shortcut_csf', 'delta_shortcut_mri', 'delta_shortcut_fdg', 'delta_shortcut_abeta',
        'shortcut_csf', 'shortcut_mri', 'shortcut_fdg', 'shortcut_abeta',
        'shortcut_correction', 'shortcut_correction_raw', 'correction_raw_no_shortcut', 'shortcut_l2_value',
        'corr_csf_main', 'corr_img_main', 'corr_img_shortcut',
        'corr_csf', 'corr_img', 'corr_csf_scaled', 'corr_img_scaled', 'correction_raw', 'horizon_scale',
        'final_correction_cap', 'correction_uncapped', 'correction_no_shortcut_uncapped', 'correction_cap_abs_clip_amount',
        'corr_mri', 'corr_fdg', 'corr_abeta', 'correction',
        'attn_mri', 'attn_fdg', 'attn_abeta',
        'img_rel', 'img_sal', 'img_gap',
        'mri_rel', 'fdg_rel', 'abeta_rel',
        'mri_sal', 'fdg_sal', 'abeta_sal',
        'mri_gap', 'fdg_gap', 'abeta_gap',
        'csf_strength', 'image_budget_from_csf', 'joint_img_scale', 'joint_overlap',
        'mri_shortcut_source_scale', 'fdg_shortcut_source_scale', 'abeta_shortcut_source_scale',
        'adapter_context_to_ctx', 'adapter_context_to_csf', 'adapter_context_to_mri',
        'adapter_context_to_fdg', 'adapter_context_to_abeta', 'adapter_context_to_quality',
        'adapter_context_to_horizon',
        'adapter_delta_ctx_norm', 'adapter_delta_csf_norm', 'adapter_delta_mri_norm',
        'adapter_delta_fdg_norm', 'adapter_delta_abeta_norm', 'adapter_delta_quality_norm',
        'adapter_delta_horizon_norm',
    ]
    train_frame = train_frame.merge(corrected_train_pred_df[merge_cols], on='sample_key', how='left')
    val_frame = val_frame.merge(corrected_val_pred_df[merge_cols], on='sample_key', how='left')
    test_frame = test_frame.merge(corrected_test_pred_df[merge_cols], on='sample_key', how='left')

    train_frame.to_csv(os.path.join(args.output_dir, 'corrected_train_predictions.csv'), index=False)
    val_frame.to_csv(os.path.join(args.output_dir, 'corrected_val_predictions.csv'), index=False)
    test_frame.to_csv(os.path.join(args.output_dir, 'corrected_test_predictions.csv'), index=False)

    if getattr(args, 'save_interpretability', False):
        interp_dir = str(getattr(args, 'interpretability_output_dir', '') or '').strip()
        if not interp_dir:
            interp_dir = os.path.join(args.output_dir, 'interpretability')
        os.makedirs(interp_dir, exist_ok=True)
        requested_splits = [s.strip().lower() for s in str(getattr(args, 'interpretability_splits', 'test')).split(',') if s.strip()]
        split_frames_for_interp = {'train': train_frame, 'val': val_frame, 'test': test_frame}
        for split_name in requested_splits:
            if split_name not in split_frames_for_interp:
                print(f'[Warn] Unknown interpretability split `{split_name}`; expected train,val,test. Skipping.')
                continue
            interp_frame = build_interpretability_sample_frame(split_frames_for_interp[split_name], split_name, mri_cols, fdg_cols, abeta_cols)
            out_path = os.path.join(interp_dir, f'HARC_ADAS_interpretability_sample_level_{split_name}.csv')
            interp_frame.to_csv(out_path, index=False)
            print(f'[Info] Sample-level interpretability CSV saved to: {out_path}')

        if getattr(args, 'run_roi_perturbation', False):
            print('[Info] Running ROI zero-perturbation importance on the test correction cohort...')
            roi_table = run_roi_zero_perturbation_importance(
                correction_model,
                test_frame,
                context_test,
                csf_test,
                test_pack['mri'],
                test_pack['fdg'],
                test_pack['abeta'],
                test_pack['quality'],
                sample_weight_test,
                device,
                args.correction_batch_size,
                args.num_workers,
                mri_cols,
                fdg_cols,
                abeta_cols,
            )
            roi_path = os.path.join(interp_dir, 'HARC_ADAS_roi_zero_perturbation_importance_test.csv')
            roi_table.to_csv(roi_path, index=False)
            print(f'[Info] ROI zero-perturbation importance table saved to: {roi_path}')

    subset_comparison = {}
    gate_stats = {}
    for split_name, frame in [('val', val_frame), ('test', test_frame)]:
        masks = build_subset_masks(frame)
        subset_comparison[split_name] = {}
        gate_stats[split_name] = {}
        for subset_name, subset_mask in masks.items():
            back_m = subset_metrics(frame.rename(columns={'y_base': 'y_backbone'}), 'y_backbone', subset_mask)
            corr_m = subset_metrics(frame, 'y_corrected', subset_mask)
            subset_comparison[split_name][subset_name] = {
                'n': int(np.sum(subset_mask)),
                'backbone': back_m,
                'corrected': corr_m,
                'delta_corrected_vs_backbone': {
                    'mae': corr_m['mae'] - back_m['mae'] if back_m['n'] > 0 else np.nan,
                    'rmse': corr_m['rmse'] - back_m['rmse'] if back_m['n'] > 0 else np.nan,
                    'r2': corr_m['r2'] - back_m['r2'] if back_m['n'] > 0 else np.nan,
                }
            }
            gate_stats[split_name][subset_name] = subset_gate_stats(frame, subset_mask)

    trend_evaluation = {}
    for split_name, frame in [('val', val_frame), ('test', test_frame)]:
        trend_evaluation[split_name] = build_trend_evaluation(
            frame,
            corrected_col='y_corrected',
            min_slope_targets=args.trend_min_slope_targets,
            min_smooth_targets=args.trend_min_smooth_targets,
        )
        save_grouped_metric_rows(
            trend_evaluation[split_name]['future_step_comparison'],
            os.path.join(args.output_dir, f'trend_{split_name}_future_step_metrics.csv'),
        )
        save_grouped_metric_rows(
            trend_evaluation[split_name]['horizon_bin_comparison'],
            os.path.join(args.output_dir, f'trend_{split_name}_horizon_bin_metrics.csv'),
        )

    correction_diagnostic_summary = {}
    for split_name, frame in [('val', val_frame), ('test', test_frame)]:
        diag = build_correction_diagnostics(frame, pred_col='y_corrected')
        correction_diagnostic_summary[split_name] = diag
        save_correction_diagnostic_rows(
            diag['by_future_step'],
            os.path.join(args.output_dir, f'correction_diagnostics_{split_name}_future_step.csv'),
        )
        save_correction_diagnostic_rows(
            diag['by_horizon_bin'],
            os.path.join(args.output_dir, f'correction_diagnostics_{split_name}_horizon_bin.csv'),
        )
        save_correction_diagnostic_rows(
            diag['by_subset'],
            os.path.join(args.output_dir, f'correction_diagnostics_{split_name}_subset.csv'),
        )

    metrics = {
        'task': 'HARC-ADAS A2 / v9.3: no ROI-token Transformer, full-data ADAS GRU-D backbone, CSF-required residual correction, shortcut adapters, image history memory, and short-horizon protection',
        'data_path': args.data_path,
        'sheet_name': args.sheet_name,
        'seed': args.train_seed,
        'split_seed': args.split_seed,
        'train_seed': args.train_seed,
        'oof_seed': args.oof_seed,
        'split_json_path': args.split_json_path,
        'save_split_json': split_save_path,
        'device': str(device),
        'split_summary': {
            'original_split_patients_before_filter': {
                'train': len(train_ids),
                'val': len(val_ids),
                'test': len(test_ids),
            },
            'full_backbone_train_patients': len({s['patient_id'] for s in all_train_samples}),
            'full_backbone_val_patients': len({s['patient_id'] for s in all_val_samples}),
            'full_backbone_test_patients': len({s['patient_id'] for s in all_test_samples}),
            'full_backbone_train_anchors': len({s['anchor_key'] for s in all_train_samples}),
            'full_backbone_val_anchors': len({s['anchor_key'] for s in all_val_samples}),
            'full_backbone_test_anchors': len({s['anchor_key'] for s in all_test_samples}),
            'full_backbone_train_samples': len(all_train_samples),
            'full_backbone_val_samples': len(all_val_samples),
            'full_backbone_test_samples': len(all_test_samples),
            'correction_train_patients': len({s['patient_id'] for s in train_samples}),
            'correction_val_patients': len({s['patient_id'] for s in val_samples}),
            'correction_test_patients': len({s['patient_id'] for s in test_samples}),
            'correction_train_anchors': len({s['anchor_key'] for s in train_samples}),
            'correction_val_anchors': len({s['anchor_key'] for s in val_samples}),
            'correction_test_anchors': len({s['anchor_key'] for s in test_samples}),
            'correction_train_samples': len(train_samples),
            'correction_val_samples': len(val_samples),
            'correction_test_samples': len(test_samples),
        },
        'v9_3_correction_cohort_filter': {
            'enabled': bool(args.cohort_filter != 'none'),
            'filter_name': args.cohort_filter,
            'rule': V92_COHORT_RULE_TEXT.get(args.cohort_filter, args.cohort_filter),
            'note': 'In HARC-ADAS A2/v9.3, filtering is applied only to the residual-correction train/validation/test cohorts. The GRU-D backbone is trained on the full Task-C training split; the original source table is not modified.',
            'sample_counts_before_filter': pre_filter_counts,
            'modality_usage_by_split': modality_usage_rows,
            'modality_usage_csv': os.path.join(args.output_dir, 'v9_3_modality_usage_by_split.csv'),
        },
        'backbone': {
            'name': 'grud',
            'feature_set': 'adas_only',
            'training_strategy': 'trained on all Task-C train samples; metrics below are evaluated on the correction cohort only',
            'best_epoch': best_epoch,
            'best_val_mae': best_val_mae,
            'train': train_backbone_metrics,
            'val': val_backbone_metrics,
            'test': test_backbone_metrics,
            'baseline': {
                'val_persistence': val_base_persist,
                'test_persistence': test_base_persist,
            },
        },
        'gated_correction': {
            'name': 'HARC_ADAS_A2_v9_3_NoROITokenTransformerResidualCorrection',
            'best_epoch': correction_best_epoch,
            'best_val_mae_at_selected_epoch': correction_best_val_mae,
            'best_selection_score': correction_best_selection_score,
            'best_selection_breakdown': correction_best_selection_breakdown,
            'selection_metric': args.correction_selection_metric,
            'selection_note': 'HARC-ADAS A2/v9.3 uses the full-data GRU-D backbone and trains/selects/evaluates residual correction only on the has_csf == 1 cohort. ROI-derived imaging features are retained, but the ROI-token Transformer adapter is disabled by default; shortcut adapters and horizon-aware protection are retained.',
            'horizon_gate': {
                'enabled': bool(not args.no_horizon_gate),
                'type': 'deterministic_linear_scale',
                'formula': 'y_corrected = y_base + horizon_scale * correction_raw',
                'min_scale': float(args.horizon_gate_min_scale),
                'max_scale': float(args.horizon_gate_max_scale),
                'start_months': float(args.horizon_gate_start_months),
                'end_months': float(args.horizon_gate_end_months),
            },
            'short_horizon_protection': {
                'enabled': True,
                'purpose': 'Restore v5.2-style short-horizon conservative residual behavior while preserving long-horizon endpoint/slope gains.',
                'horizon_gate_min_scale': float(args.horizon_gate_min_scale),
                'horizon_gate_max_scale': float(args.horizon_gate_max_scale),
                'horizon_gate_start_months': float(args.horizon_gate_start_months),
                'horizon_gate_end_months': float(args.horizon_gate_end_months),
                'short_horizon_safe_loss_weight': float(args.short_horizon_safe_loss_weight),
                'short_horizon_safe_months': float(args.short_horizon_safe_months),
                'short_horizon_cap_months': float(args.short_horizon_cap_months),
                'mid_horizon_cap_months': float(args.mid_horizon_cap_months),
                'short_horizon_final_cap': float(args.short_horizon_final_cap),
                'mid_horizon_final_cap': float(args.mid_horizon_final_cap),
                'long_horizon_final_cap': float(args.long_horizon_final_cap),
                'short_selection_penalty_weight': float(args.short_selection_penalty_weight),
                'short_selection_margin': float(args.short_selection_margin),
            },
            'roi_tokenized_transformer_adapter': {
                'enabled': bool(not args.no_transformer_adapter),
                'type': 'ROI-tokenized confidence-aware cross-modal Transformer adapter inserted before original gate/delta heads',
                'token_layout': 'ctx, csf, quality, horizon, MRI ROI tokens, FDG ROI tokens, ABETA ROI tokens',
                'layers': int(args.transformer_adapter_layers),
                'heads': int(args.transformer_adapter_heads),
                'ffn_dim': int(args.transformer_adapter_ffn_dim),
                'dropout': args.transformer_adapter_dropout if args.transformer_adapter_dropout is not None else args.correction_dropout,
                'adapter_scale': float(args.transformer_adapter_scale),
                'roi_token_counts': {'mri': len(mri_cols), 'fdg': len(fdg_cols), 'abeta': len(abeta_cols)},
                'confidence_policy': 'current image ROI confidence=1; historical-only ROI confidence=history_confidence; missing ROI confidence=0; confidence is used as attention key bias and masked pooling weight',
                'pooling': 'ROI-level Transformer updates are masked-pooled and added to the original MRI/FDG/ABETA modality encodings before the original gate residual heads, preserving zero-init no-op behavior',
                'safety_note': 'final delta projection is zero-initialized, so training starts as an exact no-op relative to the original residual heads and learns ROI-level refinements gradually',
            },
            'safe_correction_loss': {
                'enabled': bool(args.safe_correction_loss_weight > 0),
                'formula': 'safe_loss = mean_w(relu(abs(y_corrected-y_true) - abs(y_base-y_true) + margin))',
                'weight': float(args.safe_correction_loss_weight),
                'margin': float(args.safe_correction_margin),
                'purpose': 'penalize harmful residual corrections that make the backbone prediction worse',
            },
            'short_horizon_safe_loss': {
                'enabled': bool(args.short_horizon_safe_loss_weight > 0),
                'formula': 'safe_loss restricted to samples with horizon_months <= short_horizon_safe_months',
                'weight': float(args.short_horizon_safe_loss_weight),
                'short_horizon_safe_months': float(args.short_horizon_safe_months),
                'purpose': 'protect 12m/short-horizon predictions from harmful residual over-correction',
            },
            'residual_direction_loss': {
                'enabled': bool(args.direction_loss_weight > 0),
                'formula': 'direction_loss = mean_w(relu(-(y_true-y_base)*(y_corrected-y_base))) on |y_true-y_base| > threshold',
                'weight': float(args.direction_loss_weight),
                'residual_threshold': float(args.direction_residual_threshold),
                'purpose': 'penalize residual corrections that move opposite to the true backbone residual direction for non-trivial residuals',
            },
            'v9_3_modality_shortcut_adapter': {
                'enabled': bool(not args.no_modality_shortcut),
                'placement': 'modality encoder outputs are connected as gated supplemental terms after the main modality gate/delta heads; this remains active when the ROI-token Transformer is disabled',
                'zero_initialization': 'all shortcut delta heads use zero-initialized output layers, so training starts from exact v5.2 correction behavior',
                'formula': 'corr_m = gate_m * delta_m_transformer + gate_m * shortcut_gate_m * source_quality_m * shortcut_delta_m',
                'shortcut_scales': {
                    'csf': float(args.shortcut_scale_csf),
                    'mri': float(args.shortcut_scale_mri),
                    'fdg': float(args.shortcut_scale_fdg),
                    'abeta': float(args.shortcut_scale_abeta),
                    'historical_image_scale_relative_to_current': float(args.historical_shortcut_scale),
                },
                'constraints': {
                    'shortcut_l2_weight': float(args.shortcut_l2_weight),
                    'shortcut_safe_loss_weight': float(args.shortcut_safe_loss_weight),
                    'shortcut_safe_margin': float(args.shortcut_safe_margin),
                },
            },
            'context_feature_count': int(context_train.shape[1]),
            'csf_feature_count': int(csf_train.shape[1]),
            'mri_roi_dim': int(train_pack['mri'].shape[1]),
            'fdg_roi_dim': int(train_pack['fdg'].shape[1]),
            'abeta_roi_dim': int(train_pack['abeta'].shape[1]),
            'mri_roi_cols': mri_cols,
            'fdg_roi_cols': fdg_cols,
            'abeta_roi_cols': abeta_cols,
            'quality_feature_count': int(train_pack['quality'].shape[1]),
            'train': corrected_train_metrics,
            'val': corrected_val_metrics,
            'test': corrected_test_metrics,
            'delta_vs_backbone': {
                'val_mae': corrected_val_metrics['mae'] - val_backbone_metrics['mae'],
                'test_mae': corrected_test_metrics['mae'] - test_backbone_metrics['mae'],
                'val_rmse': corrected_val_metrics['rmse'] - val_backbone_metrics['rmse'],
                'test_rmse': corrected_test_metrics['rmse'] - test_backbone_metrics['rmse'],
                'val_r2': corrected_val_metrics['r2'] - val_backbone_metrics['r2'],
                'test_r2': corrected_test_metrics['r2'] - test_backbone_metrics['r2'],
            },
            'subset_comparison': subset_comparison,
            'gate_stats': gate_stats,
        },
        'trend_evaluation': trend_evaluation,
        'correction_diagnostics': correction_diagnostic_summary,
        'trend_task_summary': {
            'min_history': int(args.min_history),
            'max_future_visits': int(args.max_future_visits),
            'min_future_targets': int(args.min_future_targets),
            'delta_time_unit': args.delta_time_unit,
            'primary_future_steps': [1, 2, 3, 4],
            'primary_horizon_interpretation': 'future_step 1/2/3/4 roughly corresponds to 12/24/36/48 months in the audited ADNI table',
            'horizon_bin_edges_months': HORIZON_BIN_EDGES_MONTHS,
            'horizon_bin_labels': HORIZON_BIN_LABELS,
        },
        'raw_image_summary': raw_image_summary,
        'image_historical_memory': {
            'enabled': bool(not args.no_image_history_memory),
            'scope': 'image-only: MRI, FDG, Aβ-PET; CSF remains current-only',
            'method': 'nearest previous same-patient image observation with exponential time decay',
            'mri_tau_months': float(args.mri_memory_tau_months),
            'fdg_tau_months': float(args.fdg_memory_tau_months),
            'abeta_tau_months': float(args.abeta_memory_tau_months),
            'mri_max_months': float(args.mri_memory_max_months),
            'fdg_max_months': float(args.fdg_memory_max_months),
            'abeta_max_months': float(args.abeta_memory_max_months),
            'confidence_calibration': {
                'enabled': True,
                'image_history_memory_scale': float(args.image_history_memory_scale),
                'image_history_long_memory_scale': float(args.image_history_long_memory_scale),
                'horizon_start_months': float(args.image_history_horizon_start_months),
                'horizon_end_months': float(args.image_history_horizon_end_months),
                'token_scale_power': float(args.image_history_token_scale_power),
                'scale_historical_token_content': bool(not args.no_scale_historical_token_content),
                'formula': 'calibrated_conf = raw_conf * linear_scale(horizon); historical ROI token *= calibrated_conf ** token_scale_power',
            },
            'token_semantics': 'current observations have has_*_current=1; historical weak evidence has has_*_history=1 and calibrated confidence; fully missing tokens have confidence=0',
            'csf_policy': 'no historical carry-forward is used for CSF',
        },
        'feature_groups': feature_groups,
        'config': vars(args),
    }

    metrics_path = os.path.join(args.output_dir, 'metrics_HARC_ADAS_A2_v9_3.json')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2, default=to_serializable)

    # Compatibility alias for older summary scanners can be enabled explicitly.
    if getattr(args, 'write_legacy_metrics_name', False):
        legacy_metrics_path = os.path.join(args.output_dir, 'metrics_taskC_v9_2_trend_roi.json')
        with open(legacy_metrics_path, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2, default=to_serializable)
        print(f'[Info] Legacy metrics alias written to: {legacy_metrics_path}')

    print('[Final] Backbone VAL:', val_backbone_metrics)
    print('[Final] Backbone TEST:', test_backbone_metrics)
    print('[Final] Corrected VAL:', corrected_val_metrics)
    print('[Final] Corrected TEST:', corrected_test_metrics)
    print('[Final] Trend VAL slope:', trend_evaluation['val']['slope_comparison'])
    print('[Final] Trend TEST slope:', trend_evaluation['test']['slope_comparison'])
    print('[Final] Trend TEST endpoint:', trend_evaluation['test']['endpoint_comparison'])
    print(f'[Final] Outputs saved to: {args.output_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='HARC-ADAS A2/v9.3: final no-ROI-token-Transformer model with full-data GRU-D backbone, CSF-required residual correction, shortcut adapters, image history memory, and short-horizon protection')
    parser.add_argument('--data_path', type=str, default=r'F:\ADNI\PredictionAD\ADNI-MultiPredict\data\AD_multimodal_master_table_with_roi.csv')
    parser.add_argument('--sheet_name', type=str, default=None)
    parser.add_argument('--mri_roi_cols', type=str, default='')
    parser.add_argument('--fdg_roi_cols', type=str, default='')
    parser.add_argument('--abeta_roi_cols', type=str, default='')
    parser.add_argument('--output_dir', type=str, default=r'F:\ADNI\PredictionAD\ADNI-MultiPredict\models\final_A2_HARC_ADAS\01_main_3seed')

    parser.add_argument('--seed', type=int, default=None, help='Deprecated alias for --train_seed. Kept for backward compatibility only.')
    parser.add_argument('--split_seed', type=int, default=42, help='Patient-level train/validation/test split seed. Keep fixed across training seeds for main paper experiments.')
    parser.add_argument('--train_seed', type=int, default=None, help='Training random seed for model initialization, shuffle, dropout and CUDA randomness. If omitted, uses --seed when provided, otherwise 42.')
    parser.add_argument('--oof_seed', type=int, default=None, help='Seed for OOF correction-training fold assignment. Default: split_seed, so OOF patient folds stay fixed across train_seed runs.')
    parser.add_argument('--split_json_path', type=str, default='', help='Optional path to an existing fixed_patient_split_seed*.json. If provided, patient split is loaded from this file instead of regenerated.')
    parser.add_argument('--save_split_json', type=str, default='', help='Optional path to save the generated/loaded patient split JSON. Default: output_dir/fixed_patient_split_seed{split_seed}.json')
    parser.add_argument('--no_seed_output_subdir', action='store_true', help='Disable automatic output subdirectory split{split_seed}_train{train_seed}. Not recommended for multi-seed runs because files can be overwritten.')
    parser.add_argument('--train_ratio', type=float, default=0.7)
    parser.add_argument('--val_ratio', type=float, default=0.15)
    parser.add_argument('--min_history', type=int, default=2)
    parser.add_argument('--max_future_visits', type=int, default=4)
    parser.add_argument('--min_future_targets', type=int, default=1, help='Use 1 to train on all available future targets; set 2 for strict trajectory anchors only.')
    parser.add_argument('--delta_time_unit', type=str, default='months', choices=['months', 'days', 'years'])
    parser.add_argument('--cohort_filter', type=str, default='csf_required', choices=V92_COHORT_FILTER_CHOICES, help='v9.3 correction cohort filter. Default keeps only samples with has_csf == 1 for correction training/selection/evaluation; backbone training uses all Task-C train samples.')
    parser.add_argument('--trend_min_slope_targets', type=int, default=2)
    parser.add_argument('--trend_min_smooth_targets', type=int, default=3)

    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--backbone_epochs', type=int, default=80)
    parser.add_argument('--backbone_patience', type=int, default=12)
    parser.add_argument('--oof_folds', type=int, default=5)

    parser.add_argument('--extra_modality_weight', type=float, default=2.0)
    parser.add_argument('--correction_hidden_dim', type=int, default=64)
    parser.add_argument('--correction_dropout', type=float, default=0.2)
    parser.add_argument('--correction_lr', type=float, default=5e-4)
    parser.add_argument('--correction_weight_decay', type=float, default=1e-4)
    parser.add_argument('--correction_batch_size', type=int, default=128)
    parser.add_argument('--correction_epochs', type=int, default=100)
    parser.add_argument('--correction_patience', type=int, default=15)
    parser.add_argument('--correction_selection_metric', type=str, default='composite_4321_ratio', choices=['val_mae', 'composite_4321', 'composite_4321_ratio'], help='Correction checkpoint selection. val_mae reproduces v1; composite_4321_ratio is the v1.5 default.')
    parser.add_argument('--selection_long_horizon_min_months', type=float, default=30.0, help='Horizon threshold for the long-horizon MAE term in correction selection. 30 means approximately >=36m bin.')
    parser.add_argument('--selection_weight_overall', type=float, default=0.4)
    parser.add_argument('--selection_weight_long', type=float, default=0.3)
    parser.add_argument('--selection_weight_endpoint', type=float, default=0.2)
    parser.add_argument('--selection_weight_slope', type=float, default=0.1)
    parser.add_argument('--no_horizon_gate', action='store_true', help='Disable the v5.2 deterministic horizon gate; useful as an ablation to reproduce v1.1-style correction strength.')
    parser.add_argument('--horizon_gate_min_scale', type=float, default=0.25, help='v9.3 short-horizon correction scale at and below horizon_gate_start_months. Default: 0.25 for ~12m.')
    parser.add_argument('--horizon_gate_max_scale', type=float, default=1.00, help='Final correction scale at and above horizon_gate_end_months. Default: 1.00 for ~36m and longer.')
    parser.add_argument('--horizon_gate_start_months', type=float, default=12.0, help='Horizon where correction damping starts being released.')
    parser.add_argument('--horizon_gate_end_months', type=float, default=36.0, help='Horizon where full correction is released.')
    parser.add_argument('--short_horizon_safe_loss_weight', type=float, default=0.25, help='v9.3 additional safe-loss weight for short-horizon samples.')
    parser.add_argument('--short_horizon_safe_months', type=float, default=18.0, help='Horizon threshold in months for v9.3 short-horizon safe loss and selection protection.')
    parser.add_argument('--short_horizon_cap_months', type=float, default=18.0, help='Samples at/below this horizon use short_horizon_final_cap.')
    parser.add_argument('--mid_horizon_cap_months', type=float, default=30.0, help='Samples above short cap and at/below this horizon use mid_horizon_final_cap.')
    parser.add_argument('--short_horizon_final_cap', type=float, default=0.75, help='Absolute cap on final correction for short horizons.')
    parser.add_argument('--mid_horizon_final_cap', type=float, default=1.50, help='Absolute cap on final correction for mid horizons.')
    parser.add_argument('--long_horizon_final_cap', type=float, default=3.00, help='Absolute cap on final correction for long horizons.')
    parser.add_argument('--short_selection_penalty_weight', type=float, default=0.10, help='Soft penalty added to checkpoint selection when short-horizon validation MAE is worse than backbone beyond margin.')
    parser.add_argument('--short_selection_margin', type=float, default=0.03, help='Allowed short-horizon MAE degradation before applying selection penalty.')
    parser.add_argument('--gate_l1', type=float, default=1e-3)
    parser.add_argument('--image_gate_penalty', type=float, default=2.5)
    parser.add_argument('--delta_l2', type=float, default=1e-4)
    parser.add_argument('--csf_gate_bias_init', type=float, default=0.0)
    parser.add_argument('--image_gate_bias_init', type=float, default=-2.5)
    parser.add_argument('--max_abs_delta_csf', type=float, default=3.0)
    parser.add_argument('--max_abs_delta_img', type=float, default=1.0)
    parser.add_argument('--csf_image_tradeoff', type=float, default=0.50)
    parser.add_argument('--joint_img_tradeoff', type=float, default=0.25)
    parser.add_argument('--min_image_scale_when_csf', type=float, default=0.35)
    parser.add_argument('--csf_image_overlap_penalty', type=float, default=1e-3)
    parser.add_argument('--csf_image_corr_penalty', type=float, default=5e-4)
    parser.add_argument('--safe_correction_loss_weight', type=float, default=0.10, help='Task-C v5.2 safe correction penalty weight. Penalizes corrected predictions that are worse than backbone.')
    parser.add_argument('--safe_correction_margin', type=float, default=0.0, help='Margin in safe correction loss: relu(|corrected-y|-|backbone-y|+margin).')
    parser.add_argument('--direction_loss_weight', type=float, default=0.03, help='Task-C v5.2 residual direction penalty weight. Penalizes corrections with direction opposite to true backbone residual.')
    parser.add_argument('--direction_residual_threshold', type=float, default=1.0, help='Only apply residual direction loss when |y_true - y_base| exceeds this threshold.')
    parser.add_argument('--no_transformer_adapter', dest='no_transformer_adapter', action='store_true', default=True, help='Keep the ROI-token Transformer adapter disabled. This is the v9.3/A2 final-model default.')
    parser.add_argument('--use_transformer_adapter', dest='no_transformer_adapter', action='store_false', help='Enable the ROI-token Transformer adapter only for add-on/ablation comparison; not used in the final A2 model.')
    parser.add_argument('--transformer_adapter_layers', type=int, default=1, help='Number of cross-modal Transformer adapter layers. Start with 1 to avoid overfitting.')
    parser.add_argument('--transformer_adapter_heads', type=int, default=4, help='Attention heads in the cross-modal Transformer adapter.')
    parser.add_argument('--transformer_adapter_ffn_dim', type=int, default=128, help='Feed-forward dimension in the cross-modal Transformer adapter.')
    parser.add_argument('--transformer_adapter_dropout', type=float, default=None, help='Dropout inside Transformer adapter. Defaults to correction_dropout when omitted.')
    parser.add_argument('--transformer_adapter_scale', type=float, default=0.25, help='Residual scale for Transformer feature refinements. 0.25 is conservative; 0.10 is safer; 0.50 is stronger.')
    parser.add_argument('--no_modality_shortcut', action='store_true', help='Disable v8.3/v8.0 pre-Transformer modality shortcut adapters. With shortcut heads zero-initialized, the enabled model starts from v5.2 behavior.')
    parser.add_argument('--shortcut_scale_csf', type=float, default=1.0, help='Max ADAS-point scale for CSF shortcut delta. Default: 1.0.')
    parser.add_argument('--shortcut_scale_mri', type=float, default=0.8, help='Max ADAS-point scale for MRI shortcut delta. Default: 0.8.')
    parser.add_argument('--shortcut_scale_fdg', type=float, default=0.6, help='Max ADAS-point scale for FDG-PET shortcut delta. Default: 0.6.')
    parser.add_argument('--shortcut_scale_abeta', type=float, default=0.4, help='Max ADAS-point scale for Aβ-PET shortcut delta. Default: 0.4.')
    parser.add_argument('--historical_shortcut_scale', type=float, default=0.50, help='Scale applied to historical-only image shortcut evidence relative to current imaging. Default: 0.50.')
    parser.add_argument('--shortcut_gate_bias_init', type=float, default=-1.0, help='Initial bias for shortcut-specific gates. Shortcut delta heads are zero-initialized regardless of this value.')
    parser.add_argument('--shortcut_l2_weight', type=float, default=0.01, help='L2 penalty on gated shortcut correction terms.')
    parser.add_argument('--shortcut_safe_loss_weight', type=float, default=0.05, help='Safe-loss weight comparing prediction with shortcut against prediction without shortcut.')
    parser.add_argument('--shortcut_safe_margin', type=float, default=0.0, help='Margin for shortcut safe loss: relu(|with_shortcut-y|-|without_shortcut-y|+margin).')
    parser.add_argument('--quality_tau_days', type=float, default=365.0)
    parser.add_argument('--salience_clip', type=float, default=10.0)
    parser.add_argument('--max_gap_days', type=float, default=2190.0)
    parser.add_argument('--no_image_history_memory', action='store_true', help='Disable Task-C v5.2 image-only time-decayed historical modality memory; CSF is never carried forward.')
    parser.add_argument('--mri_memory_tau_months', type=float, default=24.0, help='Exponential decay tau for historical MRI memory, in months.')
    parser.add_argument('--fdg_memory_tau_months', type=float, default=18.0, help='Exponential decay tau for historical FDG memory, in months.')
    parser.add_argument('--abeta_memory_tau_months', type=float, default=36.0, help='Exponential decay tau for historical Aβ-PET memory, in months.')
    parser.add_argument('--mri_memory_max_months', type=float, default=36.0, help='Maximum past lookback for MRI memory, in months.')
    parser.add_argument('--fdg_memory_max_months', type=float, default=24.0, help='Maximum past lookback for FDG memory, in months.')
    parser.add_argument('--abeta_memory_max_months', type=float, default=48.0, help='Maximum past lookback for Aβ-PET memory, in months.')
    parser.add_argument('--image_history_memory_scale', type=float, default=0.75, help='Task-C v5.2 global calibration scale for historical image memory confidence at shorter horizons.')
    parser.add_argument('--image_history_long_memory_scale', type=float, default=1.10, help='Task-C v5.2 calibration scale for historical image memory confidence at long horizons. Default 1.10 mildly boosts historical image memory for long horizons.')
    parser.add_argument('--image_history_horizon_start_months', type=float, default=30.0, help='Horizon month where historical image memory scale starts ramping from short scale to long scale. Default 30 keeps short/mid horizon conservative and starts long-horizon release near the 36m bin.')
    parser.add_argument('--image_history_horizon_end_months', type=float, default=48.0, help='Horizon month where historical image memory scale reaches long scale.')
    parser.add_argument('--image_history_token_scale_power', type=float, default=0.50, help='Historical ROI token content is multiplied by calibrated_confidence ** this power. Use 0 to disable content attenuation while retaining calibrated reliability.')
    parser.add_argument('--no_scale_historical_token_content', action='store_true', help='Disable v5.2 attenuation of historical ROI token content; only reliability/gate confidence is calibrated.')

    parser.add_argument('--save_interpretability', action='store_true', help='Save sample-level interpretability CSV files after correction prediction export.')
    parser.add_argument('--interpretability_output_dir', type=str, default='', help='Directory for interpretability CSV outputs. Default: output_dir/interpretability.')
    parser.add_argument('--interpretability_splits', type=str, default='test', help='Comma-separated splits for sample-level interpretability export: train,val,test. Default: test.')
    parser.add_argument('--run_roi_perturbation', action='store_true', help='Run test-set ROI zero-perturbation importance after training and prediction. This sets each standardized ROI input to zero, one ROI at a time.')

    parser.add_argument('--write_legacy_metrics_name', action='store_true', help='Also write metrics_taskC_v9_2_trend_roi.json for compatibility with old summary scanners. Primary v9.3 metrics file is metrics_HARC_ADAS_A2_v9_3.json.')

    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--force_cpu', action='store_true')
    args = parser.parse_args()
    main(args)
