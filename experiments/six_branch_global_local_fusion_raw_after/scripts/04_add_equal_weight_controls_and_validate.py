"""Add prespecified equal-weight controls and validate completed CV artifacts."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments" / "six_branch_global_local_fusion_raw_after"
RESULTS = EXP / "results"
SEED = 42
N_BOOT = 5000
TARGETS = ["Lower_Move", "Upper_Move", "score"]


def metric_pack(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = pred - y
    return {
        "R2": float(r2_score(y, pred)),
        "MAE": float(mean_absolute_error(y, pred)),
        "RMSE": float(math.sqrt(mean_squared_error(y, pred))),
        "within_0_5": float(np.mean(np.abs(err) <= 0.5)),
        "within_1_0": float(np.mean(np.abs(err) <= 1.0)),
        "within_2_0": float(np.mean(np.abs(err) <= 2.0)),
        "Pearson": float(pd.Series(y).corr(pd.Series(pred), method="pearson")),
        "Spearman": float(pd.Series(y).corr(pd.Series(pred), method="spearman")),
    }


def paired_bootstrap(
    y: np.ndarray, candidate: np.ndarray, reference: np.ndarray, seed: int
) -> dict[str, float]:
    candidate_point = metric_pack(y, candidate)
    reference_point = metric_pack(y, reference)
    names = ["R2", "MAE", "RMSE", "within_1_0"]
    samples = {name: [] for name in names}
    rng = np.random.RandomState(seed)
    for _ in range(N_BOOT):
        index = rng.randint(0, len(y), len(y))
        sampled_y = y[index]
        candidate_error = candidate[index] - sampled_y
        reference_error = reference[index] - sampled_y
        denominator = float(np.sum((sampled_y - sampled_y.mean()) ** 2))
        a = {
            "R2": 1.0 - float(np.sum(candidate_error**2)) / denominator,
            "MAE": float(np.mean(np.abs(candidate_error))),
            "RMSE": float(np.sqrt(np.mean(candidate_error**2))),
            "within_1_0": float(np.mean(np.abs(candidate_error) <= 1.0)),
        }
        b = {
            "R2": 1.0 - float(np.sum(reference_error**2)) / denominator,
            "MAE": float(np.mean(np.abs(reference_error))),
            "RMSE": float(np.sqrt(np.mean(reference_error**2))),
            "within_1_0": float(np.mean(np.abs(reference_error) <= 1.0)),
        }
        for name in names:
            samples[name].append(a[name] - b[name])
    out: dict[str, float] = {}
    for name in names:
        values = np.asarray(samples[name])
        out[f"Delta_{name}"] = candidate_point[name] - reference_point[name]
        out[f"Delta_{name}_CI_low"] = float(np.quantile(values, 0.025))
        out[f"Delta_{name}_CI_high"] = float(np.quantile(values, 0.975))
    return out


def main() -> None:
    raw_path = RESULTS / "outer_test_predictions_all_splits.csv"
    patient_path = RESULTS / "patient_aggregated_oof_predictions.csv"
    metrics_path = RESULTS / "all_configuration_metrics.csv"
    comparisons_path = RESULTS / "paired_bootstrap_comparisons.csv"
    for path in (raw_path, patient_path, metrics_path, comparisons_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing completed model artifact: {path}")

    raw = pd.read_csv(raw_path)
    patient = pd.read_csv(patient_path)
    metrics = pd.read_csv(metrics_path)
    comparisons = pd.read_csv(comparisons_path)

    expected_raw_rows = 3 * 771 * 3
    required = {
        "B_DG",
        "B_DL",
        "B_D",
        "B_RG",
        "B_RL",
        "B_R",
        "H_C",
        "H_S",
        "H_C+S+D+R",
    }
    missing = sorted(required.difference(raw.columns))
    if missing:
        raise RuntimeError(f"Missing prediction columns: {missing}")
    if len(raw) != expected_raw_rows:
        raise RuntimeError(f"Expected {expected_raw_rows} raw rows, found {len(raw)}")
    if raw[["target", "patient_id"]].value_counts().ne(3).any():
        raise RuntimeError("Each target-patient must have exactly three outer predictions")
    if raw.select_dtypes(include=[np.number]).isna().any().any():
        raise RuntimeError("NaN found in raw predictions")

    controls = {
        "CTRL_D_equal": 0.5 * patient["B_DG"] + 0.5 * patient["B_DL"],
        "CTRL_R_equal": 0.5 * patient["B_RG"] + 0.5 * patient["B_RL"],
    }
    controls["CTRL_full_equal_high_with_learned_DR"] = (
        patient["H_C"] + patient["H_S"] + patient["B_D"] + patient["B_R"]
    ) / 4.0
    controls["CTRL_full_equal_all_levels"] = (
        patient["H_C"]
        + patient["H_S"]
        + controls["CTRL_D_equal"]
        + controls["CTRL_R_equal"]
    ) / 4.0
    for name, values in controls.items():
        patient[name] = values
    patient.to_csv(patient_path, index=False)

    metrics = metrics[~metrics["configuration"].isin(controls)].copy()
    metric_rows = []
    for target in TARGETS:
        part = patient[patient["target"].eq(target)]
        y = part["y_true"].to_numpy(float)
        for name in controls:
            metric_rows.append(
                {
                    "target": target,
                    "configuration": name,
                    "n": len(part),
                    **metric_pack(y, part[name].to_numpy(float)),
                }
            )
    metrics = pd.concat([metrics, pd.DataFrame(metric_rows)], ignore_index=True)
    metrics = metrics.sort_values(["target", "R2"], ascending=[True, False])
    metrics.to_csv(metrics_path, index=False)

    control_names = set(controls)
    comparisons = comparisons[
        ~comparisons["candidate"].isin(control_names)
        & ~comparisons["reference"].isin(control_names)
    ].copy()
    pairs = [
        ("B_D", "CTRL_D_equal", "deep_learned_vs_equal"),
        ("B_R", "CTRL_R_equal", "rad_learned_vs_equal"),
        (
            "H_C+S+D+R",
            "CTRL_full_equal_high_with_learned_DR",
            "full_learned_high_vs_equal_high",
        ),
        (
            "H_C+S+D+R",
            "CTRL_full_equal_all_levels",
            "full_learned_vs_equal_all_levels",
        ),
    ]
    comparison_rows = []
    for target_index, target in enumerate(TARGETS):
        part = patient[patient["target"].eq(target)]
        y = part["y_true"].to_numpy(float)
        for pair_index, (candidate, reference, family) in enumerate(pairs):
            comparison_rows.append(
                {
                    "target": target,
                    "comparison_family": family,
                    "candidate": candidate,
                    "reference": reference,
                    "bootstrap_iterations": N_BOOT,
                    **paired_bootstrap(
                        y,
                        part[candidate].to_numpy(float),
                        part[reference].to_numpy(float),
                        SEED + 50000 + 1000 * target_index + pair_index,
                    ),
                }
            )
    comparisons = pd.concat(
        [comparisons, pd.DataFrame(comparison_rows)], ignore_index=True
    )
    comparisons.to_csv(comparisons_path, index=False)

    high_configs = [
        column
        for column in raw.columns
        if column.startswith("H_")
    ]
    expected_active_r2 = {
        "Lower_Move": 0.3469161765,
        "Upper_Move": 0.6344766849,
        "score": 0.2934049892,
    }
    observed_active_r2 = {
        target: float(
            metrics.loc[
                metrics["target"].eq(target)
                & metrics["configuration"].eq("REF_CS90_active"),
                "R2",
            ].iloc[0]
        )
        for target in TARGETS
    }
    active_r2_absolute_error = {
        target: abs(observed_active_r2[target] - expected_active_r2[target])
        for target in TARGETS
    }
    validation = {
        "expected_raw_prediction_rows": expected_raw_rows,
        "observed_raw_prediction_rows": int(len(raw)),
        "patient_aggregated_rows": int(len(patient)),
        "all_target_patient_pairs_have_three_predictions": True,
        "high_level_nonempty_subsets_observed": len(high_configs),
        "expected_high_level_nonempty_subsets": 15,
        "numeric_predictions_all_finite": bool(
            np.isfinite(raw.select_dtypes(include=[np.number]).to_numpy()).all()
        ),
        "equal_weight_controls_added": sorted(controls),
        "active_CS90_expected_R2": expected_active_r2,
        "active_CS90_observed_R2": observed_active_r2,
        "active_CS90_max_absolute_R2_error": max(
            active_r2_absolute_error.values()
        ),
    }
    if (
        len(high_configs) != 15
        or len(patient) != 3 * 771
        or max(active_r2_absolute_error.values()) > 1e-9
    ):
        raise RuntimeError(f"Validation mismatch: {validation}")
    (RESULTS / "integrity_validation.json").write_text(
        json.dumps(validation, indent=2), encoding="utf-8"
    )
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
