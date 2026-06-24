import pandas as pd
import numpy as np

def audit_trend_feasibility(
    data_path,
    patient_col="patient_id",
    time_col="delta_time",
    target_col="ADAS-13",
    max_future_visits=4,
    min_history=2,
):
    df = pd.read_csv(data_path) if data_path.endswith(".csv") else pd.read_excel(data_path)
    df = df.copy()
    df[patient_col] = df[patient_col].astype(str)
    df[time_col] = pd.to_numeric(df[time_col], errors="coerce")
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")

    rows = []
    patient_rows = []

    for pid, pdf in df.groupby(patient_col):
        pdf = pdf.sort_values(time_col)
        pdf = pdf[pdf[target_col].notna() & pdf[time_col].notna()].copy()
        n_visits = len(pdf)

        patient_rows.append({
            "patient_id": pid,
            "n_adas_visits": n_visits,
            "first_time": pdf[time_col].min() if n_visits else np.nan,
            "last_time": pdf[time_col].max() if n_visits else np.nan,
            "followup_span_days": pdf[time_col].max() - pdf[time_col].min() if n_visits >= 2 else np.nan,
        })

        times = pdf[time_col].values
        adas = pdf[target_col].values

        for i in range(n_visits - 1):
            history_len = i + 1
            if history_len < min_history:
                continue

            n_future_available = n_visits - i - 1
            n_future_used = min(n_future_available, max_future_visits)

            for j in range(1, n_future_used + 1):
                target_idx = i + j
                horizon_days = times[target_idx] - times[i]
                rows.append({
                    "patient_id": pid,
                    "current_index": i,
                    "future_step": j,
                    "history_len": history_len,
                    "n_future_available_from_anchor": n_future_available,
                    "horizon_days": horizon_days,
                    "horizon_months": horizon_days / 30.4375,
                    "horizon_years": horizon_days / 365.25,
                    "current_adas": adas[i],
                    "target_adas": adas[target_idx],
                })

    patient_df = pd.DataFrame(patient_rows)
    sample_df = pd.DataFrame(rows)

    print("\n=== Patient ADAS visit count distribution ===")
    print(patient_df["n_adas_visits"].describe())
    print(patient_df["n_adas_visits"].value_counts().sort_index())

    print("\n=== Patient counts by ADAS visits ===")
    for k in [2, 3, 4, 5, 6]:
        print(f"patients with >= {k} ADAS visits:", int((patient_df["n_adas_visits"] >= k).sum()))

    if len(sample_df) == 0:
        print("\nNo valid trend samples under current min_history / max_future_visits.")
        return patient_df, sample_df

    print("\n=== Trend sample count ===")
    print("total future-target samples:", len(sample_df))
    print("unique patients:", sample_df["patient_id"].nunique())
    print("unique anchors:", sample_df[["patient_id", "current_index"]].drop_duplicates().shape[0])

    print("\n=== Anchors by available future targets ===")
    anchor_df = sample_df.groupby(["patient_id", "current_index"])["future_step"].max().reset_index()
    print(anchor_df["future_step"].value_counts().sort_index())
    for k in [1, 2, 3, 4]:
        print(f"anchors with >= {k} future targets:", int((anchor_df["future_step"] >= k).sum()))

    print("\n=== Horizon distribution by future_step ===")
    print(sample_df.groupby("future_step")["horizon_days"].describe())

    bins = [0, 365, 730, 1095, np.inf]
    labels = ["0-12m", "12-24m", "24-36m", ">36m"]
    sample_df["horizon_bin"] = pd.cut(
        sample_df["horizon_days"],
        bins=bins,
        labels=labels,
        right=True,
        include_lowest=True,
    )

    print("\n=== Horizon bin counts ===")
    print(sample_df["horizon_bin"].value_counts().sort_index())

    print("\n=== Horizon bin counts by future_step ===")
    print(pd.crosstab(sample_df["future_step"], sample_df["horizon_bin"]))

    return patient_df, sample_df