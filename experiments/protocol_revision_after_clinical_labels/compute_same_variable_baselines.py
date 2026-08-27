"""Compute pretreatment same-variable baselines under the active raw-after lock.

This script is a reporting comparator only. It never changes the locked model.
Persistence uses the pretreatment homologous E-plane distance directly. The
foldwise linear comparator fits the post-treatment value on that distance in
each training partition and averages the three held-out predictions per patient.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "clinical_data.xlsx"
DATA = ROOT / "experiments" / "protocol_revision_after_clinical_labels" / "data"
RESULTS = ROOT / "experiments" / "protocol_revision_after_clinical_labels" / "results"
N_BOOT = 5000
BOOT_SEED = 260805


def metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    error = np.abs(pred - y)
    return {
        "R2": float(r2_score(y, pred)),
        "MAE": float(mean_absolute_error(y, pred)),
        "RMSE": float(math.sqrt(mean_squared_error(y, pred))),
        "within_1_0": float(np.mean(error <= 1.0)),
    }


def percentile_ci(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    rng = np.random.RandomState(BOOT_SEED)
    values = []
    for _ in range(N_BOOT):
        ix = rng.randint(0, len(y), len(y))
        values.append(metrics(y[ix], pred[ix]))
    sampled = pd.DataFrame(values)
    result = {}
    for name in ["R2", "MAE", "RMSE", "within_1_0"]:
        result[f"{name}_CI_low"] = float(np.percentile(sampled[name], 2.5))
        result[f"{name}_CI_high"] = float(np.percentile(sampled[name], 97.5))
    return result


def paired_baseline_delta(y: np.ndarray, baseline: np.ndarray, active: np.ndarray) -> dict[str, float]:
    rng = np.random.RandomState(BOOT_SEED)
    values = []
    for _ in range(N_BOOT):
        ix = rng.randint(0, len(y), len(y))
        baseline_metrics = metrics(y[ix], baseline[ix])
        active_metrics = metrics(y[ix], active[ix])
        values.append({
            "Delta_R2_baseline_minus_active": baseline_metrics["R2"] - active_metrics["R2"],
            "Delta_MAE_baseline_minus_active": baseline_metrics["MAE"] - active_metrics["MAE"],
            "Delta_RMSE_baseline_minus_active": baseline_metrics["RMSE"] - active_metrics["RMSE"],
            "Delta_within_1_0_baseline_minus_active": baseline_metrics["within_1_0"] - active_metrics["within_1_0"],
        })
    sampled = pd.DataFrame(values)
    result = {}
    for name in sampled.columns:
        result[name] = float(sampled[name].mean())
        result[f"{name}_CI_low"] = float(np.percentile(sampled[name], 2.5))
        result[f"{name}_CI_high"] = float(np.percentile(sampled[name], 97.5))
    return result


def main() -> None:
    raw = pd.read_excel(RAW)
    before = raw.loc[raw["treatment"].astype(str).str.lower().eq("before")].copy()
    after = raw.loc[raw["treatment"].astype(str).str.lower().eq("after")].copy()
    before["Index"] = before["Index"].astype(int)
    after["Index"] = after["Index"].astype(int)
    before = before.set_index("Index")
    after = after.set_index("Index")

    assignments = pd.read_csv(DATA / "fixed_repeated5foldx3_assignments.csv")
    locked_ids = pd.read_csv(DATA / "locked_patient_ids_771.csv")["patient_id"].astype(int).tolist()
    position = {patient_id: i for i, patient_id in enumerate(locked_ids)}
    rows = []
    prediction_rows = []

    for target, source_column in [("Lower_Move", "Dis_LL_EP"), ("Upper_Move", "Dis_UL_EP")]:
        y = after.loc[locked_ids, source_column].astype(float).to_numpy()
        baseline_persistence = before.loc[locked_ids, source_column].astype(float).to_numpy()
        baseline_linear = np.zeros(len(locked_ids), dtype=float)
        counts = np.zeros(len(locked_ids), dtype=float)

        for split_id in sorted(assignments["split_id"].unique()):
            split = assignments.loc[assignments["split_id"].eq(split_id)]
            train_ids = split.loc[split["role"].eq("train"), "patient_id"].astype(int).tolist()
            test_ids = split.loc[split["role"].eq("test"), "patient_id"].astype(int).tolist()
            train = np.array([position[patient_id] for patient_id in train_ids])
            test = np.array([position[patient_id] for patient_id in test_ids])
            x_train = baseline_persistence[train]
            y_train = y[train]
            slope = np.cov(x_train, y_train, ddof=0)[0, 1] / np.var(x_train)
            intercept = float(y_train.mean() - slope * x_train.mean())
            baseline_linear[test] += intercept + slope * baseline_persistence[test]
            counts[test] += 1.0

        baseline_linear /= counts
        active = (
            pd.read_csv(RESULTS / f"oof_{target}_clinical_plus_anatomical_json.csv")
            .set_index("patient_id")
            .loc[locked_ids, "y_pred"]
            .astype(float)
            .to_numpy()
        )
        for name, prediction in [("Persistence", baseline_persistence), ("Foldwise univariable linear", baseline_linear)]:
            row = {"target": target, "baseline": name, "n": len(y), **metrics(y, prediction)}
            row.update(percentile_ci(y, prediction))
            row.update(paired_baseline_delta(y, prediction, active))
            rows.append(row)

        for patient_id, truth, persistence, linear, active_pred in zip(
            locked_ids, y, baseline_persistence, baseline_linear, active
        ):
            prediction_rows.append({
                "patient_id": patient_id,
                "target": target,
                "y_true": truth,
                "persistence_pred": persistence,
                "foldwise_linear_pred": linear,
                "active_structured_pred": active_pred,
            })

    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "same_variable_baselines.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(RESULTS / "same_variable_baseline_oof.csv", index=False)
    print(pd.DataFrame(rows)[["target", "baseline", "R2", "MAE", "RMSE", "within_1_0"]].to_string(index=False))


if __name__ == "__main__":
    main()
