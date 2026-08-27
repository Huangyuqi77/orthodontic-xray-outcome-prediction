"""Run leakage-safe six-bottom-branch / four-high-level-branch ablations."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_selection import f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments" / "six_branch_global_local_fusion_raw_after"
FEATURES = EXP / "features"
DATA = EXP / "data"
RESULTS = EXP / "results"
AUDIT = EXP / "audit"
for directory in (RESULTS, AUDIT):
    directory.mkdir(parents=True, exist_ok=True)

SEED = 42
TARGETS = ["Lower_Move", "Upper_Move", "score"]
N_SPLITS = 5
N_REPEATS = 3
INNER_SPLITS = 3
N_BOOT = 5000
FUSION_STEP = 0.1
HIGH_BRANCHES = ["C", "S", "D", "R"]

FEATURE_PATHS = {
    "C": FEATURES / "branch_clinical_pure.csv",
    "S": FEATURES / "branch_structured_clean.csv",
    "DG": FEATURES / "branch_deep_global.csv",
    "DL": FEATURES / "branch_deep_local.csv",
    "RG": FEATURES / "branch_rad_global.csv",
    "RL": FEATURES / "branch_rad_local.csv",
    "CEPH": FEATURES / "branch_structured_cephalometric.csv",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metric_pack(y: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y, float)
    pred = np.asarray(pred, float)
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


def load_feature(path: Path, pids: Sequence[int]) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["patient_id"] = frame["patient_id"].astype(int)
    frame = frame.set_index("patient_id").reindex(pids)
    if frame.shape[0] != len(pids) or frame.index.hasnans:
        raise RuntimeError(f"Patient alignment failed: {path}")
    return frame


def make_tree_pipeline(frame: pd.DataFrame) -> Pipeline:
    categorical = [
        column
        for column in frame.columns
        if column in {"rawclin__gender", "rawclin__ethnic"}
        or not pd.api.types.is_numeric_dtype(frame[column])
    ]
    numeric = [column for column in frame.columns if column not in categorical]
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
    transformer = ColumnTransformer(
        [
            ("num", Pipeline([("impute", SimpleImputer(strategy="median"))]), numeric),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", encoder),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        [
            ("preprocess", transformer),
            (
                "model",
                ExtraTreesRegressor(
                    n_estimators=240,
                    min_samples_leaf=4,
                    max_features=0.75,
                    random_state=SEED,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def fit_tree(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_test: pd.DataFrame,
) -> Tuple[np.ndarray, List[str]]:
    pipeline = make_tree_pipeline(x_train)
    pipeline.fit(x_train, y_train)
    return np.asarray(pipeline.predict(x_test), float), list(x_train.columns)


def fit_numeric_ridge(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_test: pd.DataFrame,
    cap: int = 64,
) -> Tuple[np.ndarray, List[str]]:
    columns = list(x_train.columns)
    imputer = SimpleImputer(strategy="median")
    train = imputer.fit_transform(x_train)
    test = imputer.transform(x_test)
    finite = np.isfinite(train).all(axis=0)
    train, test = train[:, finite], test[:, finite]
    columns = [column for column, keep in zip(columns, finite) if keep]
    variable = np.nanstd(train, axis=0) > 1e-12
    train, test = train[:, variable], test[:, variable]
    columns = [column for column, keep in zip(columns, variable) if keep]
    if train.shape[1] == 0:
        return np.repeat(float(np.mean(y_train)), len(x_test)), []
    scaler = StandardScaler()
    train = scaler.fit_transform(train)
    test = scaler.transform(test)
    scores, _ = f_regression(train, y_train)
    scores = np.nan_to_num(scores, nan=-np.inf, posinf=np.finfo(float).max)
    order = np.argsort(-scores)
    selected = order[: min(cap, len(order))]
    model = Ridge(alpha=10.0)
    model.fit(train[:, selected], y_train)
    pred = model.predict(test[:, selected])
    return np.asarray(pred, float), [columns[index] for index in selected]


def fit_branch(
    branch: str,
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_test: pd.DataFrame,
) -> Tuple[np.ndarray, List[str]]:
    if branch in {"C", "S", "CEPH"}:
        return fit_tree(x_train, y_train, x_test)
    return fit_numeric_ridge(x_train, y_train, x_test)


def branch_inner_and_outer_predictions(
    branch: str,
    frame: pd.DataFrame,
    y: np.ndarray,
    outer_train: np.ndarray,
    outer_test: np.ndarray,
    split_id: int,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    train_frame = frame.iloc[outer_train]
    train_y = y[outer_train]
    inner = KFold(
        n_splits=INNER_SPLITS,
        shuffle=True,
        random_state=SEED + 1000 + split_id,
    )
    inner_pred = np.zeros(len(outer_train), float)
    for inner_train, inner_valid in inner.split(np.arange(len(outer_train))):
        pred, _ = fit_branch(
            branch,
            train_frame.iloc[inner_train],
            train_y[inner_train],
            train_frame.iloc[inner_valid],
        )
        inner_pred[inner_valid] = pred
    outer_pred, selected = fit_branch(
        branch,
        train_frame,
        train_y,
        frame.iloc[outer_test],
    )
    return inner_pred, outer_pred, selected


def simplex_weights(n: int, step: float = FUSION_STEP) -> List[np.ndarray]:
    units = round(1.0 / step)
    weights = []
    for composition in itertools.product(range(units + 1), repeat=n):
        if sum(composition) == units:
            weights.append(np.asarray(composition, float) / units)
    return weights


def choose_weights(y: np.ndarray, predictions: Sequence[np.ndarray]) -> np.ndarray:
    if len(predictions) == 1:
        return np.array([1.0])
    matrix = np.column_stack(predictions)
    best_weight = None
    best_key = None
    equal = np.repeat(1.0 / len(predictions), len(predictions))
    for weight in simplex_weights(len(predictions)):
        pred = matrix @ weight
        metrics = metric_pack(y, pred)
        key = (
            metrics["RMSE"],
            -metrics["R2"],
            metrics["MAE"],
            float(np.sum((weight - equal) ** 2)),
            tuple(weight.tolist()),
        )
        if best_key is None or key < best_key:
            best_key = key
            best_weight = weight
    return np.asarray(best_weight, float)


def fuse(predictions: Sequence[np.ndarray], weights: np.ndarray) -> np.ndarray:
    return np.column_stack(predictions) @ weights


def high_level_subsets() -> List[Tuple[str, ...]]:
    out = []
    for size in range(1, len(HIGH_BRANCHES) + 1):
        out.extend(itertools.combinations(HIGH_BRANCHES, size))
    return out


def config_name(subset: Sequence[str]) -> str:
    return "H_" + "+".join(subset)


def paired_bootstrap(
    y: np.ndarray,
    candidate: np.ndarray,
    reference: np.ndarray,
    seed: int,
) -> Dict[str, float]:
    y = np.asarray(y, float)
    candidate = np.asarray(candidate, float)
    reference = np.asarray(reference, float)
    point_candidate = metric_pack(y, candidate)
    point_reference = metric_pack(y, reference)
    metric_names = ["R2", "MAE", "RMSE", "within_1_0"]
    rng = np.random.RandomState(seed)
    deltas = {metric: [] for metric in metric_names}
    n = len(y)
    for _ in range(N_BOOT):
        index = rng.randint(0, n, n)
        sampled_y = y[index]
        candidate_error = candidate[index] - sampled_y
        reference_error = reference[index] - sampled_y
        denominator = float(np.sum((sampled_y - sampled_y.mean()) ** 2))
        candidate_metrics = {
            "R2": 1.0 - float(np.sum(candidate_error**2)) / denominator,
            "MAE": float(np.mean(np.abs(candidate_error))),
            "RMSE": float(np.sqrt(np.mean(candidate_error**2))),
            "within_1_0": float(np.mean(np.abs(candidate_error) <= 1.0)),
        }
        reference_metrics = {
            "R2": 1.0 - float(np.sum(reference_error**2)) / denominator,
            "MAE": float(np.mean(np.abs(reference_error))),
            "RMSE": float(np.sqrt(np.mean(reference_error**2))),
            "within_1_0": float(np.mean(np.abs(reference_error) <= 1.0)),
        }
        for metric in metric_names:
            deltas[metric].append(
                candidate_metrics[metric] - reference_metrics[metric]
            )
    out: Dict[str, float] = {}
    for metric in metric_names:
        values = np.asarray(deltas[metric], float)
        out[f"Delta_{metric}"] = (
            point_candidate[metric] - point_reference[metric]
        )
        out[f"Delta_{metric}_CI_low"] = float(np.quantile(values, 0.025))
        out[f"Delta_{metric}_CI_high"] = float(np.quantile(values, 0.975))
    return out


def existing_reference_predictions(
    pids: Sequence[int], target: str, role: str
) -> np.ndarray:
    path = (
        ROOT
        / "experiments"
        / "protocol_revision_after_clinical_labels"
        / "results"
        / f"oof_{target}_{role}.csv"
    )
    table = pd.read_csv(path)
    table["patient_id"] = table["patient_id"].astype(int)
    return (
        table.set_index("patient_id")
        .reindex(pids)["y_pred"]
        .to_numpy(float)
    )


def run() -> None:
    protocol_path = EXP / "protocol.md"
    preparation_manifest = DATA / "preparation_run_manifest.json"
    if not protocol_path.exists() or not preparation_manifest.exists():
        raise FileNotFoundError("Run 01_prepare_and_audit_branches.py first")

    outcomes = pd.read_csv(DATA / "raw_after_outcomes.csv")
    outcomes["patient_id"] = outcomes["patient_id"].astype(int)
    outcomes = outcomes.sort_values("patient_id").reset_index(drop=True)
    pids = outcomes["patient_id"].astype(int).tolist()
    frames = {name: load_feature(path, pids) for name, path in FEATURE_PATHS.items()}
    splits = list(
        RepeatedKFold(
            n_splits=N_SPLITS,
            n_repeats=N_REPEATS,
            random_state=SEED,
        ).split(np.zeros(len(pids)))
    )

    fold_assignment_rows = []
    for split_id, (outer_train, outer_test) in enumerate(splits):
        for index in outer_test:
            fold_assignment_rows.append(
                {
                    "split_id": split_id,
                    "repeat": split_id // N_SPLITS,
                    "fold": split_id % N_SPLITS,
                    "patient_id": int(pids[index]),
                    "role": "test",
                }
            )
    pd.DataFrame(fold_assignment_rows).to_csv(
        DATA / "fixed_repeated5foldx3_test_assignments.csv", index=False
    )

    prediction_rows = []
    weight_rows = []
    selection_rows = []
    subsets = high_level_subsets()
    for target_index, target in enumerate(TARGETS):
        y = outcomes[target].to_numpy(float)
        for split_id, (outer_train, outer_test) in enumerate(splits):
            inner_predictions: Dict[str, np.ndarray] = {}
            outer_predictions: Dict[str, np.ndarray] = {}
            for branch in ["C", "S", "DG", "DL", "RG", "RL", "CEPH"]:
                inner_pred, outer_pred, selected = branch_inner_and_outer_predictions(
                    branch,
                    frames[branch],
                    y,
                    outer_train,
                    outer_test,
                    split_id + 100 * target_index,
                )
                inner_predictions[branch] = inner_pred
                outer_predictions[branch] = outer_pred
                selection_rows.append(
                    {
                        "target": target,
                        "split_id": split_id,
                        "branch": branch,
                        "n_raw_features": int(frames[branch].shape[1]),
                        "n_outer_selected": len(selected),
                        "outer_selected_features": json.dumps(selected),
                    }
                )

            deep_weight = choose_weights(
                y[outer_train],
                [inner_predictions["DG"], inner_predictions["DL"]],
            )
            rad_weight = choose_weights(
                y[outer_train],
                [inner_predictions["RG"], inner_predictions["RL"]],
            )
            inner_predictions["D"] = fuse(
                [inner_predictions["DG"], inner_predictions["DL"]], deep_weight
            )
            outer_predictions["D"] = fuse(
                [outer_predictions["DG"], outer_predictions["DL"]], deep_weight
            )
            inner_predictions["R"] = fuse(
                [inner_predictions["RG"], inner_predictions["RL"]], rad_weight
            )
            outer_predictions["R"] = fuse(
                [outer_predictions["RG"], outer_predictions["RL"]], rad_weight
            )
            inner_predictions["C"] = inner_predictions["C"]
            inner_predictions["S"] = inner_predictions["S"]

            for family, names, weight in [
                ("deep_global_local", ["DG", "DL"], deep_weight),
                ("rad_global_local", ["RG", "RL"], rad_weight),
            ]:
                weight_rows.append(
                    {
                        "target": target,
                        "split_id": split_id,
                        "fusion_level": "within_modality",
                        "configuration": family,
                        "members": json.dumps(names),
                        "weights": json.dumps(weight.tolist()),
                    }
                )

            config_predictions: Dict[str, np.ndarray] = {
                "B_DG": outer_predictions["DG"],
                "B_DL": outer_predictions["DL"],
                "B_RG": outer_predictions["RG"],
                "B_RL": outer_predictions["RL"],
                "B_D": outer_predictions["D"],
                "B_R": outer_predictions["R"],
                "REF_ceph54": outer_predictions["CEPH"],
            }
            for subset in subsets:
                weight = choose_weights(
                    y[outer_train],
                    [inner_predictions[name] for name in subset],
                )
                name = config_name(subset)
                config_predictions[name] = fuse(
                    [outer_predictions[member] for member in subset], weight
                )
                weight_rows.append(
                    {
                        "target": target,
                        "split_id": split_id,
                        "fusion_level": "high_level",
                        "configuration": name,
                        "members": json.dumps(list(subset)),
                        "weights": json.dumps(weight.tolist()),
                    }
                )

            for local_index, patient_index in enumerate(outer_test):
                row = {
                    "target": target,
                    "split_id": split_id,
                    "repeat": split_id // N_SPLITS,
                    "fold": split_id % N_SPLITS,
                    "patient_id": int(pids[patient_index]),
                    "y_true": float(y[patient_index]),
                }
                row.update(
                    {
                        configuration: float(pred[local_index])
                        for configuration, pred in config_predictions.items()
                    }
                )
                prediction_rows.append(row)

    raw_predictions = pd.DataFrame(prediction_rows)
    raw_predictions.to_csv(RESULTS / "outer_test_predictions_all_splits.csv", index=False)
    pd.DataFrame(weight_rows).to_csv(RESULTS / "nested_fusion_weights.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(
        RESULTS / "outer_fold_feature_selection.csv", index=False
    )

    prediction_columns = [
        column
        for column in raw_predictions.columns
        if column
        not in {"target", "split_id", "repeat", "fold", "patient_id", "y_true"}
    ]
    patient = (
        raw_predictions.groupby(["target", "patient_id"], as_index=False)
        .agg(
            {
                "y_true": "first",
                **{column: "mean" for column in prediction_columns},
            }
        )
        .sort_values(["target", "patient_id"])
    )

    reference_rows = []
    for target in TARGETS:
        target_mask = patient["target"].eq(target)
        target_pids = patient.loc[target_mask, "patient_id"].astype(int).tolist()
        if target_pids != pids:
            raise RuntimeError(f"Patient order mismatch for {target}")
        references = {
            "REF_mixed_clinical57_active": existing_reference_predictions(
                pids, target, "clinical_excel_raw_before"
            ),
            "REF_json33_active": existing_reference_predictions(
                pids, target, "anatomical_json"
            ),
            "REF_CS90_active": existing_reference_predictions(
                pids, target, "clinical_plus_anatomical_json"
            ),
        }
        for name, values in references.items():
            patient.loc[target_mask, name] = values
            reference_rows.append(
                {
                    "target": target,
                    "configuration": name,
                    "source": "active raw-after lock OOF prediction",
                }
            )
    patient.to_csv(RESULTS / "patient_aggregated_oof_predictions.csv", index=False)

    all_prediction_columns = [
        column
        for column in patient.columns
        if column not in {"target", "patient_id", "y_true"}
    ]
    metric_rows = []
    for target in TARGETS:
        part = patient[patient["target"].eq(target)]
        y = part["y_true"].to_numpy(float)
        for configuration in all_prediction_columns:
            if part[configuration].isna().all():
                continue
            metrics = metric_pack(y, part[configuration].to_numpy(float))
            metric_rows.append(
                {
                    "target": target,
                    "configuration": configuration,
                    "n": len(y),
                    **metrics,
                }
            )
    metrics = pd.DataFrame(metric_rows).sort_values(
        ["target", "R2"], ascending=[True, False]
    )
    metrics.to_csv(RESULTS / "all_configuration_metrics.csv", index=False)

    comparison_pairs = []
    full = "H_C+S+D+R"
    for configuration in all_prediction_columns:
        if configuration != "REF_CS90_active":
            comparison_pairs.append(
                (configuration, "REF_CS90_active", "vs_active_CS90")
            )
        if configuration != full:
            comparison_pairs.append((configuration, full, "vs_full_fusion"))
    comparison_pairs.extend(
        [
            ("B_D", "B_DG", "deep_fusion_vs_global"),
            ("B_D", "B_DL", "deep_fusion_vs_local"),
            ("B_R", "B_RG", "rad_fusion_vs_global"),
            ("B_R", "B_RL", "rad_fusion_vs_local"),
            ("H_C+S+D+R", "H_C+S+D", "full_vs_no_rad"),
            ("H_C+S+D+R", "H_C+S+R", "full_vs_no_deep"),
            ("H_C+S+D+R", "H_C+D+R", "full_vs_no_structured"),
            ("H_C+S+D+R", "H_S+D+R", "full_vs_no_clinical"),
            ("H_C+S", "REF_CS90_active", "late_vs_early_CS"),
            ("H_S", "REF_json33_active", "clean_structured_vs_json_only"),
            (
                "REF_mixed_clinical57_active",
                "H_C",
                "mixed_clinical57_vs_pure_clinical3",
            ),
        ]
    )
    comparison_rows = []
    for target_index, target in enumerate(TARGETS):
        part = patient[patient["target"].eq(target)]
        y = part["y_true"].to_numpy(float)
        for pair_index, (candidate, reference, family) in enumerate(comparison_pairs):
            if candidate not in part.columns or reference not in part.columns:
                continue
            if part[candidate].isna().all() or part[reference].isna().all():
                continue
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
                        SEED + 10000 * target_index + pair_index,
                    ),
                }
            )
    comparisons = pd.DataFrame(comparison_rows)
    comparisons.to_csv(RESULTS / "paired_bootstrap_comparisons.csv", index=False)

    run_manifest = {
        "protocol_sha256": sha256(protocol_path),
        "preparation_manifest_sha256": sha256(preparation_manifest),
        "cohort_n": len(pids),
        "targets": TARGETS,
        "cv": {
            "outer": "RepeatedKFold 5x3 seed 42",
            "inner": "KFold 3 seed 1042+split",
            "patient_level": True,
        },
        "bottom_branches": ["C", "S", "DG", "DL", "RG", "RL"],
        "high_branches": HIGH_BRANCHES,
        "within_modality_fusion": "inner-OOF nonnegative simplex step 0.1",
        "high_level_fusion": "inner-OOF nonnegative simplex step 0.1",
        "all_high_level_nonempty_subsets_evaluated": True,
        "bootstrap_iterations": N_BOOT,
        "primary_lock_changed": False,
        "experiment_role": "exploratory branch decomposition and fusion ablation",
    }
    (RESULTS / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(metrics.groupby("target").head(12).to_string(index=False))
    print(f"Saved {len(comparisons)} paired comparisons")


if __name__ == "__main__":
    run()
