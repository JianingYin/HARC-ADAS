import os
import json
import random
import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pack_padded_sequence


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
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan
    return {
        "loss": float(loss_value) if not np.isnan(loss_value) else np.nan,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
    }


def get_feature_columns(df: pd.DataFrame, feature_set: str) -> Dict[str, List[str]]:
    scalar_cols = []
    mri_cols = [c for c in df.columns if c.startswith("MRI_emb_")]
    fdg_cols = [c for c in df.columns if c.startswith("FDG_emb_")]
    abeta_cols = [c for c in df.columns if c.startswith("ABETA_emb_")]

    if feature_set == "adas_only":
        scalar_cols = ["ADAS-13"]
        mri_cols, fdg_cols, abeta_cols = [], [], []
    elif feature_set == "adas_clinical":
        scalar_cols = [
            "ADAS-13",
            "CSF_ABETA42",
            "CSF_TAU",
            "CSF_PTAU",
            "AGE",
            "PTGENDER",
            "PTEDUCAT",
        ]
        mri_cols, fdg_cols, abeta_cols = [], [], []
    elif feature_set == "full":
        scalar_cols = [
            "ADAS-13",
            "CSF_ABETA42",
            "CSF_TAU",
            "CSF_PTAU",
            "AGE",
            "PTGENDER",
            "PTEDUCAT",
        ]
    else:
        raise ValueError(f"Unsupported feature_set: {feature_set}")

    missing_scalar = [c for c in scalar_cols if c not in df.columns]
    if missing_scalar:
        raise KeyError(f"Missing required scalar columns: {missing_scalar}")

    return {
        "scalar": scalar_cols,
        "mri": mri_cols,
        "fdg": fdg_cols,
        "abeta": abeta_cols,
    }


@dataclass
class FeatureSpec:
    feature_names: List[str]
    empirical_mean: np.ndarray
    empirical_std: np.ndarray
    adas_index: int
    scalar_cols: List[str]
    mri_cols: List[str]
    fdg_cols: List[str]
    abeta_cols: List[str]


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
        "patient_id": [],
        "current_visit_time": [],
        "target_visit_time": [],
        "history_length": [],
        "current_adas": [],
        "target_adas": [],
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

        meta["patient_id"].append(item["patient_id"])
        meta["current_visit_time"].append(item["current_visit_time"])
        meta["target_visit_time"].append(item["target_visit_time"])
        meta["history_length"].append(item["length"])
        meta["current_adas"].append(item["current_adas"])
        meta["target_adas"].append(item["y"])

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

    def forward(self, x, m, d, step_dt, padding_mask, lengths, x_mean, horizon):
        B, T, F = x.shape
        h = torch.zeros(B, self.hidden_dim, device=x.device, dtype=x.dtype)
        x_last = x_mean.unsqueeze(0).repeat(B, 1)

        for t in range(T):
            valid = padding_mask[:, t].unsqueeze(-1)
            h_new, x_last_new = self.cell(x[:, t, :], m[:, t, :], d[:, t, :], x_last, x_mean, h)
            h = valid * h_new + (1.0 - valid) * h
            x_last = valid * x_last_new + (1.0 - valid) * x_last

        head_in = torch.cat([h, horizon], dim=-1) if self.use_horizon_head else h
        return self.head(head_in).squeeze(-1)


class PackedRNNRegressor(nn.Module):
    def __init__(self, model_name: str, input_dim: int, hidden_dim: int, num_layers: int, dropout: float, use_horizon_head: bool = True):
        super().__init__()
        self.model_name = model_name
        self.use_horizon_head = use_horizon_head
        rnn_dropout = dropout if num_layers > 1 else 0.0
        if model_name == "gru":
            self.rnn = nn.GRU(input_size=input_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True, dropout=rnn_dropout)
        elif model_name == "lstm":
            self.rnn = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True, dropout=rnn_dropout)
        else:
            raise ValueError(f"Unsupported model_name for PackedRNNRegressor: {model_name}")
        head_in = hidden_dim + (1 if use_horizon_head else 0)
        self.head = nn.Sequential(
            nn.Linear(head_in, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, m, d, step_dt, padding_mask, lengths, x_mean, horizon):
        inp = torch.cat([x, m, step_dt], dim=-1)
        packed = pack_padded_sequence(inp, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, hidden = self.rnn(packed)
        if self.model_name == "lstm":
            h_last = hidden[0][-1]
        else:
            h_last = hidden[-1]
        head_in = torch.cat([h_last, horizon], dim=-1) if self.use_horizon_head else h_last
        return self.head(head_in).squeeze(-1)


class TLSTMCell(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.x2h = nn.Linear(input_dim, 4 * hidden_dim)
        self.h2h = nn.Linear(hidden_dim, 4 * hidden_dim)
        self.time_decay = nn.Linear(1, hidden_dim)

    def forward(self, x_t, dt_t, h, c):
        # Time-aware decay on memory cell.
        gamma = torch.exp(-torch.relu(self.time_decay(dt_t)))
        c = gamma * c
        gates = self.x2h(x_t) + self.h2h(h)
        i, f, g, o = gates.chunk(4, dim=-1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)
        c = f * c + i * g
        h = o * torch.tanh(c)
        return h, c


class TLSTMRegressor(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float, use_horizon_head: bool = True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_horizon_head = use_horizon_head
        self.cell = TLSTMCell(input_dim=input_dim, hidden_dim=hidden_dim)
        self.dropout = nn.Dropout(dropout)
        head_in = hidden_dim + (1 if use_horizon_head else 0)
        self.head = nn.Sequential(
            nn.Linear(head_in, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, m, d, step_dt, padding_mask, lengths, x_mean, horizon):
        inp = torch.cat([x, m], dim=-1)
        B, T, F = inp.shape
        h = torch.zeros(B, self.hidden_dim, device=inp.device, dtype=inp.dtype)
        c = torch.zeros(B, self.hidden_dim, device=inp.device, dtype=inp.dtype)

        for t in range(T):
            valid = padding_mask[:, t].unsqueeze(-1)
            h_new, c_new = self.cell(inp[:, t, :], step_dt[:, t, :], h, c)
            h = valid * h_new + (1.0 - valid) * h
            c = valid * c_new + (1.0 - valid) * c

        h = self.dropout(h)
        head_in = torch.cat([h, horizon], dim=-1) if self.use_horizon_head else h
        return self.head(head_in).squeeze(-1)


def build_model(model_name: str, feature_dim: int, hidden_dim: int, num_layers: int, dropout: float) -> nn.Module:
    if model_name == "grud":
        return GRUDRegressor(input_dim=feature_dim, hidden_dim=hidden_dim, dropout=dropout, use_horizon_head=True)
    if model_name == "gru":
        return PackedRNNRegressor(model_name="gru", input_dim=feature_dim * 2 + 1, hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout, use_horizon_head=True)
    if model_name == "lstm":
        return PackedRNNRegressor(model_name="lstm", input_dim=feature_dim * 2 + 1, hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout, use_horizon_head=True)
    if model_name == "tlstm":
        return TLSTMRegressor(input_dim=feature_dim * 2, hidden_dim=hidden_dim, dropout=dropout, use_horizon_head=True)
    raise ValueError(f"Unsupported model_name: {model_name}")


def patient_level_split(patient_ids: List[str], seed: int, train_ratio: float = 0.7, val_ratio: float = 0.15):
    ids = sorted(list(set(patient_ids)))
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)

    n = len(ids)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    if n_train + n_val >= n:
        n_val = max(1, n - n_train - 1)
    n_test = n - n_train - n_val
    if n_test <= 0:
        n_test = 1
        n_train = max(1, n_train - 1)

    train_ids = set(ids[:n_train])
    val_ids = set(ids[n_train:n_train + n_val])
    test_ids = set(ids[n_train + n_val:])
    return train_ids, val_ids, test_ids


def fit_normalization_stats(df: pd.DataFrame, train_ids: set, feature_cols: Dict[str, List[str]]) -> FeatureSpec:
    scalar_cols = feature_cols["scalar"]
    mri_cols = feature_cols["mri"]
    fdg_cols = feature_cols["fdg"]
    abeta_cols = feature_cols["abeta"]
    feature_names = scalar_cols + mri_cols + fdg_cols + abeta_cols

    if "ADAS-13" not in feature_names:
        raise ValueError("ADAS-13 must be included in feature_names.")

    train_df = df[df["patient_id"].isin(train_ids)].copy()

    means = []
    stds = []
    for col in feature_names:
        if col in scalar_cols:
            vals = pd.to_numeric(train_df[col], errors="coerce").astype(float)
            mean = float(vals.mean()) if vals.notna().any() else 0.0
            std = float(vals.std(ddof=0)) if vals.notna().any() else 1.0
        elif col in mri_cols:
            vals = pd.to_numeric(train_df.loc[train_df["MRI_emb_available"] == 1, col], errors="coerce").astype(float)
            mean = float(vals.mean()) if vals.notna().any() else 0.0
            std = float(vals.std(ddof=0)) if vals.notna().any() else 1.0
        elif col in fdg_cols:
            vals = pd.to_numeric(train_df.loc[train_df["FDG_emb_available"] == 1, col], errors="coerce").astype(float)
            mean = float(vals.mean()) if vals.notna().any() else 0.0
            std = float(vals.std(ddof=0)) if vals.notna().any() else 1.0
        else:
            vals = pd.to_numeric(train_df.loc[train_df["ABETA_emb_available"] == 1, col], errors="coerce").astype(float)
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
        mri_cols=mri_cols,
        fdg_cols=fdg_cols,
        abeta_cols=abeta_cols,
    )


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

    if spec.mri_cols:
        avail = int(safe_float(row.get("MRI_emb_available"), 0.0) or 0)
        for col in spec.mri_cols:
            val = pd.to_numeric(row.get(col), errors="coerce")
            if avail == 1 and pd.notna(val):
                x[idx] = (float(val) - spec.empirical_mean[idx]) / spec.empirical_std[idx]
                m[idx] = 1.0
            idx += 1

    if spec.fdg_cols:
        avail = int(safe_float(row.get("FDG_emb_available"), 0.0) or 0)
        for col in spec.fdg_cols:
            val = pd.to_numeric(row.get(col), errors="coerce")
            if avail == 1 and pd.notna(val):
                x[idx] = (float(val) - spec.empirical_mean[idx]) / spec.empirical_std[idx]
                m[idx] = 1.0
            idx += 1

    if spec.abeta_cols:
        avail = int(safe_float(row.get("ABETA_emb_available"), 0.0) or 0)
        for col in spec.abeta_cols:
            val = pd.to_numeric(row.get(col), errors="coerce")
            if avail == 1 and pd.notna(val):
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


def sort_patient_visits(patient_df: pd.DataFrame) -> pd.DataFrame:
    out = patient_df.copy()
    out["__delta_num__"] = pd.to_numeric(out["delta_time"], errors="coerce")
    if "visit_time" in out.columns:
        out["__visit_ord__"] = pd.to_datetime(out["visit_time"], errors="coerce")
    else:
        out["__visit_ord__"] = pd.NaT
    out = out.sort_values(["__delta_num__", "__visit_ord__"], kind="mergesort")
    return out.drop(columns=["__delta_num__", "__visit_ord__"])


def make_samples(df: pd.DataFrame, patient_ids: set, spec: FeatureSpec, min_history: int = 1) -> List[Dict]:
    samples = []
    subset = df[df["patient_id"].isin(patient_ids)]
    for pid, pdf in subset.groupby("patient_id"):
        pdf = sort_patient_visits(pdf)
        rows = list(pdf.to_dict("records"))
        if len(rows) < 2:
            continue

        seq_x, seq_m, seq_time = [], [], []
        for row in rows:
            row_s = pd.Series(row)
            x, m = build_visit_feature_vector(row_s, spec)
            seq_x.append(x)
            seq_m.append(m)
            seq_time.append(safe_float(row_s.get("delta_time"), 0.0))

        seq_x = np.asarray(seq_x, dtype=np.float32)
        seq_m = np.asarray(seq_m, dtype=np.float32)
        seq_time = np.asarray(seq_time, dtype=np.float32)
        seq_d = build_delta_matrix(seq_m, seq_time)
        seq_step_dt = build_step_dt(seq_time)

        for i in range(len(rows) - 1):
            current = rows[i]
            target = rows[i + 1]
            current_adas = safe_float(current.get("ADAS-13"), np.nan)
            target_adas = safe_float(target.get("ADAS-13"), np.nan)
            if np.isnan(current_adas) or np.isnan(target_adas):
                continue
            hist_len = i + 1
            if hist_len < min_history:
                continue
            current_time = safe_float(current.get("delta_time"), 0.0)
            target_time = safe_float(target.get("delta_time"), current_time)
            horizon = max(0.0, target_time - current_time)
            samples.append({
                "patient_id": pid,
                "x": seq_x[:hist_len].copy(),
                "m": seq_m[:hist_len].copy(),
                "d": seq_d[:hist_len].copy(),
                "step_dt": seq_step_dt[:hist_len].copy(),
                "length": hist_len,
                "horizon": float(horizon),
                "y": float(target_adas),
                "current_adas": float(current_adas),
                "current_visit_time": current.get("visit_time", None),
                "target_visit_time": target.get("visit_time", None),
            })
    return samples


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


def predict_with_meta(model, loader, device, x_mean):
    model.eval()
    all_true, all_pred, rows = [], [], []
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

            pred = model(x=x, m=m, d=d, step_dt=step_dt, padding_mask=padding_mask, lengths=lengths, x_mean=x_mean, horizon=horizon)
            pred_np = pred.detach().cpu().numpy()
            y_np = y.detach().cpu().numpy()
            all_true.append(y_np)
            all_pred.append(pred_np)
            meta = batch["meta"]
            for i in range(len(pred_np)):
                rows.append({
                    "patient_id": meta["patient_id"][i],
                    "current_visit_time": meta["current_visit_time"][i],
                    "target_visit_time": meta["target_visit_time"][i],
                    "history_length": int(meta["history_length"][i]),
                    "current_adas": float(meta["current_adas"][i]),
                    "y_true": float(y_np[i]),
                    "y_pred": float(pred_np[i]),
                    "abs_error": float(abs(y_np[i] - pred_np[i])),
                })
    y_true = np.concatenate(all_true, axis=0) if all_true else np.array([])
    y_pred = np.concatenate(all_pred, axis=0) if all_pred else np.array([])
    return compute_metrics(y_true, y_pred, np.nan), pd.DataFrame(rows)


def persistence_baseline(samples: List[Dict]) -> Dict[str, float]:
    y_true = np.array([s["y"] for s in samples], dtype=np.float64)
    y_pred = np.array([s["current_adas"] for s in samples], dtype=np.float64)
    return compute_metrics(y_true, y_pred, np.nan)


def main():
    parser = argparse.ArgumentParser(description="Benchmark multiple temporal backbones for next-visit ADAS prediction")
    parser.add_argument("--data_path", type=str, default=r"F:\ADNI\PredictionAD\ADNI-MultiPredict\data\AD_multimodal_master_table_with_embeddings.xlsx")
    parser.add_argument("--sheet_name", type=str, default="master_with_embeddings")
    parser.add_argument("--output_dir", type=str, default=r"F:\ADNI\PredictionAD\ADNI-MultiPredict\models\baseline_backbone\benchmark_lstm_seed62")
    parser.add_argument("--feature_set", type=str, default="adas_only", choices=["adas_only", "adas_clinical", "full"])
    parser.add_argument("--model_name", type=str, default="lstm", choices=["grud", "gru", "lstm", "tlstm"])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=62)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--min_history", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    args = parser.parse_args()

    ensure_dir(args.output_dir)
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Info] Device: {device}")

    df = pd.read_excel(args.data_path, sheet_name=args.sheet_name)
    print(f"[Info] Loaded dataframe: {df.shape}")
    if "patient_id" not in df.columns:
        raise KeyError("Column 'patient_id' not found.")
    if "delta_time" not in df.columns:
        raise KeyError("Column 'delta_time' not found.")
    if "ADAS-13" not in df.columns:
        raise KeyError("Column 'ADAS-13' not found.")

    feature_cols = get_feature_columns(df, args.feature_set)
    print(
        f"[Info] Feature groups: scalar={len(feature_cols['scalar'])}, MRI={len(feature_cols['mri'])}, FDG={len(feature_cols['fdg'])}, ABETA={len(feature_cols['abeta'])}"
    )

    patient_ids = df["patient_id"].astype(str).tolist()
    train_ids, val_ids, test_ids = patient_level_split(patient_ids, seed=args.seed, train_ratio=args.train_ratio, val_ratio=args.val_ratio)
    print(f"[Info] Patient split sizes: train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}")

    spec = fit_normalization_stats(df, train_ids=train_ids, feature_cols=feature_cols)
    input_dim = len(spec.feature_names)
    print(f"[Info] Input dim = {input_dim}")

    train_samples = make_samples(df, train_ids, spec=spec, min_history=args.min_history)
    val_samples = make_samples(df, val_ids, spec=spec, min_history=args.min_history)
    test_samples = make_samples(df, test_ids, spec=spec, min_history=args.min_history)
    print(f"[Info] Sample counts (history -> next ADAS): train={len(train_samples)}, val={len(val_samples)}, test={len(test_samples)}")

    train_loader = DataLoader(LongitudinalSampleDataset(train_samples), batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate_longitudinal)
    val_loader = DataLoader(LongitudinalSampleDataset(val_samples), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_longitudinal)
    test_loader = DataLoader(LongitudinalSampleDataset(test_samples), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_longitudinal)

    x_mean = torch.tensor(spec.empirical_mean, dtype=torch.float32, device=device)
    model = build_model(args.model_name, feature_dim=input_dim, hidden_dim=args.hidden_dim, num_layers=args.num_layers, dropout=args.dropout).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    val_base = persistence_baseline(val_samples)
    test_base = persistence_baseline(test_samples)
    print(f"[Baseline][VAL ] {val_base}")
    print(f"[Baseline][TEST] {test_base}")

    best_val_mae = float("inf")
    best_epoch = -1
    best_ckpt_path = os.path.join(args.output_dir, "best_model.pt")
    patience_counter = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        train_metrics, _, _ = run_epoch(model, train_loader, optimizer, criterion, device, x_mean, train=True)
        val_metrics, _, _ = run_epoch(model, val_loader, optimizer, criterion, device, x_mean, train=False)

        history.append({
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_mae": train_metrics["mae"],
            "train_rmse": train_metrics["rmse"],
            "train_r2": train_metrics["r2"],
            "val_loss": val_metrics["loss"],
            "val_mae": val_metrics["mae"],
            "val_rmse": val_metrics["rmse"],
            "val_r2": val_metrics["r2"],
            "baseline_val_mae": val_base["mae"],
            "baseline_val_rmse": val_base["rmse"],
        })
        print(
            f"[Epoch {epoch:03d}] train_mae={train_metrics['mae']:.4f} val_mae={val_metrics['mae']:.4f} "
            f"train_rmse={train_metrics['rmse']:.4f} val_rmse={val_metrics['rmse']:.4f}"
        )

        if val_metrics["mae"] < best_val_mae:
            best_val_mae = val_metrics["mae"]
            best_epoch = epoch
            patience_counter = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "config": vars(args),
                "feature_names": spec.feature_names,
                "empirical_mean": spec.empirical_mean,
                "empirical_std": spec.empirical_std,
                "best_epoch": best_epoch,
                "best_val_mae": best_val_mae,
            }, best_ckpt_path)
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"[Info] Early stopping triggered at epoch {epoch}.")
                break

    print(f"[Info] Best epoch = {best_epoch}, best val MAE = {best_val_mae:.4f}")
    ckpt = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    train_metrics, train_pred_df = predict_with_meta(model, train_loader, device, x_mean)
    val_metrics, val_pred_df = predict_with_meta(model, val_loader, device, x_mean)
    test_metrics, test_pred_df = predict_with_meta(model, test_loader, device, x_mean)

    print(f"[Final] Train: {train_metrics}")
    print(f"[Final] Val  : {val_metrics}")
    print(f"[Final] Test : {test_metrics}")

    pd.DataFrame(history).to_csv(os.path.join(args.output_dir, "training_history.csv"), index=False)
    train_pred_df.to_csv(os.path.join(args.output_dir, "train_predictions.csv"), index=False)
    val_pred_df.to_csv(os.path.join(args.output_dir, "val_predictions.csv"), index=False)
    test_pred_df.to_csv(os.path.join(args.output_dir, "test_predictions.csv"), index=False)

    metrics = {
        "model_name": args.model_name,
        "feature_set": args.feature_set,
        "best_epoch": best_epoch,
        "best_val_mae": best_val_mae,
        "train": train_metrics,
        "val": val_metrics,
        "test": test_metrics,
        "baseline": {
            "val_persistence": val_base,
            "test_persistence": test_base,
        },
        "config": vars(args),
        "feature_summary": {
            "scalar_dim": len(spec.scalar_cols),
            "mri_dim": len(spec.mri_cols),
            "fdg_dim": len(spec.fdg_cols),
            "abeta_dim": len(spec.abeta_cols),
            "input_dim": len(spec.feature_names),
            "scalar_cols": spec.scalar_cols,
        },
        "split_summary": {
            "train_patients": len(train_ids),
            "val_patients": len(val_ids),
            "test_patients": len(test_ids),
            "train_samples": len(train_samples),
            "val_samples": len(val_samples),
            "test_samples": len(test_samples),
        },
    }
    with open(os.path.join(args.output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2, default=to_serializable)

    split_payload = {
        "train_ids": sorted(list(train_ids)),
        "val_ids": sorted(list(val_ids)),
        "test_ids": sorted(list(test_ids)),
    }
    with open(os.path.join(args.output_dir, "splits.json"), "w", encoding="utf-8") as f:
        json.dump(split_payload, f, ensure_ascii=False, indent=2)

    print(f"[Final] Outputs saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
