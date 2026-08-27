"""Knowledge-guided nested attention fusion and 13-regressor benchmark."""
from __future__ import annotations

import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.compose import ColumnTransformer
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import (
    AdaBoostRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import (
    BayesianRidge,
    ElasticNet,
    HuberRegressor,
    Ridge,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RepeatedKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments" / "knowledge_guided_attention_fusion_raw_after"
PREV = ROOT / "experiments" / "six_branch_global_local_fusion_raw_after"
RESULTS = EXP / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
SEED = 42
TARGETS = ["Lower_Move", "Upper_Move", "score"]
N_SPLITS = 5
N_REPEATS = 3
N_BOOT = 5000
GL_METHODS = ["global", "local", "equal", "simplex", "ridge", "elastic", "attention"]
HIGH_METHODS = [
    "structured",
    "equal",
    "simplex",
    "ridge",
    "elastic",
    "attention",
    "structured_residual",
]


def load_previous_module():
    path = PREV / "scripts" / "02_run_nested_ablation.py"
    spec = importlib.util.spec_from_file_location("six_branch_previous", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


PREVIOUS = load_previous_module()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metric_pack(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    error = pred - y
    return {
        "R2": float(r2_score(y, pred)),
        "MAE": float(mean_absolute_error(y, pred)),
        "RMSE": float(math.sqrt(mean_squared_error(y, pred))),
        "within_1_0": float(np.mean(np.abs(error) <= 1.0)),
        "Pearson": float(np.corrcoef(y, pred)[0, 1]),
        "Spearman": float(pd.Series(y).corr(pd.Series(pred), method="spearman")),
    }


def attention_fit_predict(
    train_predictions: np.ndarray,
    y: np.ndarray,
    test_predictions: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Fit a low-capacity sample-adaptive softmax gate."""
    train_predictions = np.asarray(train_predictions, float)
    test_predictions = np.asarray(test_predictions, float)
    k = train_predictions.shape[1]
    center = train_predictions.mean(axis=0)
    scale = train_predictions.std(axis=0)
    scale[scale < 1e-8] = 1.0
    z_train = (train_predictions - center) / scale
    z_test = (test_predictions - center) / scale
    y_variance = max(float(np.var(y)), 1e-8)

    def predict(params: np.ndarray, predictions: np.ndarray, z: np.ndarray):
        bias = params[:k]
        slope = params[k : 2 * k]
        intercept = params[-1]
        weights = softmax(bias[None, :] + z * slope[None, :], axis=1)
        return np.sum(weights * predictions, axis=1) + intercept, weights

    def objective(params: np.ndarray) -> float:
        pred, _ = predict(params, train_predictions, z_train)
        normalized_mse = float(np.mean((pred - y) ** 2)) / y_variance
        penalty = 0.02 * float(np.mean(params[: 2 * k] ** 2))
        return normalized_mse + penalty

    rng = np.random.RandomState(seed)
    starts = [np.zeros(2 * k + 1)]
    starts.extend(rng.normal(0, 0.08, 2 * k + 1) for _ in range(3))
    bounds = [(-3.0, 3.0)] * (2 * k) + [(None, None)]
    fitted = [
        minimize(
            objective,
            start,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 600, "ftol": 1e-11},
        )
        for start in starts
    ]
    result = min(fitted, key=lambda item: float(item.fun))
    train_pred, train_weights = predict(result.x, train_predictions, z_train)
    test_pred, test_weights = predict(result.x, test_predictions, z_test)
    audit = {
        "success": bool(result.success),
        "objective": float(result.fun),
        "parameters": result.x.tolist(),
        "n_iterations": int(result.nit),
    }
    return train_pred, test_pred, test_weights, audit


def fit_fusion_head(
    method: str,
    train_predictions: np.ndarray,
    y: np.ndarray,
    test_predictions: np.ndarray,
    seed: int,
    structured_index: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    train_predictions = np.asarray(train_predictions, float)
    test_predictions = np.asarray(test_predictions, float)
    k = train_predictions.shape[1]
    if method == "global":
        return train_predictions[:, 0], test_predictions[:, 0], {}
    if method == "local":
        return train_predictions[:, 1], test_predictions[:, 1], {}
    if method == "structured":
        assert structured_index is not None
        return (
            train_predictions[:, structured_index],
            test_predictions[:, structured_index],
            {},
        )
    if method == "equal":
        weights = np.repeat(1.0 / k, k)
        return train_predictions @ weights, test_predictions @ weights, {
            "fixed_weights": weights.tolist()
        }
    if method == "simplex":
        weights = PREVIOUS.choose_weights(
            y, [train_predictions[:, index] for index in range(k)]
        )
        return train_predictions @ weights, test_predictions @ weights, {
            "fixed_weights": weights.tolist()
        }
    if method in {"ridge", "elastic"}:
        model = Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    Ridge(alpha=10.0)
                    if method == "ridge"
                    else ElasticNet(
                        alpha=0.01,
                        l1_ratio=0.2,
                        max_iter=10000,
                        random_state=seed,
                    ),
                ),
            ]
        )
        model.fit(train_predictions, y)
        return (
            np.asarray(model.predict(train_predictions), float),
            np.asarray(model.predict(test_predictions), float),
            {},
        )
    if method == "attention":
        train_pred, test_pred, weights, audit = attention_fit_predict(
            train_predictions, y, test_predictions, seed
        )
        audit["test_mean_weights"] = weights.mean(axis=0).tolist()
        audit["test_weight_sd"] = weights.std(axis=0).tolist()
        return train_pred, test_pred, audit
    if method == "structured_residual":
        assert structured_index is not None
        anchor_train = train_predictions[:, structured_index]
        anchor_test = test_predictions[:, structured_index]
        residual_columns = [
            train_predictions[:, index] - anchor_train
            for index in range(k)
            if index != structured_index
        ]
        residual_test_columns = [
            test_predictions[:, index] - anchor_test
            for index in range(k)
            if index != structured_index
        ]
        train_x = np.column_stack(residual_columns)
        test_x = np.column_stack(residual_test_columns)
        model = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=25.0))])
        model.fit(train_x, y - anchor_train)
        return (
            anchor_train + model.predict(train_x),
            anchor_test + model.predict(test_x),
            {},
        )
    raise ValueError(method)


def categorical_and_numeric(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    categorical = [
        column
        for column in frame.columns
        if not pd.api.types.is_numeric_dtype(frame[column])
        or column.endswith("gender")
        or column.endswith("ethnic")
    ]
    numeric = [column for column in frame.columns if column not in categorical]
    return categorical, numeric


def algorithm_factories() -> dict[str, Callable[[], object]]:
    return {
        "Ridge": lambda: Ridge(alpha=10.0),
        "ElasticNet": lambda: ElasticNet(
            alpha=0.01, l1_ratio=0.2, max_iter=10000, random_state=SEED
        ),
        "BayesianRidge": lambda: BayesianRidge(),
        "Huber": lambda: HuberRegressor(
            epsilon=1.5, alpha=0.1, max_iter=1500, tol=1e-4
        ),
        "SVR_RBF": lambda: SVR(C=10.0, epsilon=0.1, gamma="scale"),
        "KNN": lambda: KNeighborsRegressor(n_neighbors=15, weights="distance"),
        "PLS": lambda: PLSRegression(n_components=8, scale=False, max_iter=500),
        "RandomForest": lambda: RandomForestRegressor(
            n_estimators=160,
            min_samples_leaf=4,
            max_features=0.5,
            random_state=SEED,
            n_jobs=-1,
        ),
        "ExtraTrees": lambda: ExtraTreesRegressor(
            n_estimators=160,
            min_samples_leaf=4,
            max_features=0.5,
            random_state=SEED,
            n_jobs=-1,
        ),
        "GradientBoosting": lambda: GradientBoostingRegressor(
            n_estimators=180,
            learning_rate=0.03,
            max_depth=2,
            min_samples_leaf=5,
            loss="huber",
            random_state=SEED,
        ),
        "HistGradientBoosting": lambda: HistGradientBoostingRegressor(
            max_iter=180,
            learning_rate=0.04,
            max_leaf_nodes=15,
            min_samples_leaf=12,
            l2_regularization=1.0,
            random_state=SEED,
        ),
        "AdaBoost": lambda: AdaBoostRegressor(
            n_estimators=180,
            learning_rate=0.03,
            loss="square",
            random_state=SEED,
        ),
        "MLP": lambda: MLPRegressor(
            hidden_layer_sizes=(32,),
            activation="relu",
            alpha=1.0,
            learning_rate_init=0.002,
            max_iter=800,
            tol=1e-3,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=15,
            random_state=SEED,
        ),
    }


def make_algorithm_pipeline(
    frame: pd.DataFrame, estimator: object, select_cap: int = 128
) -> Pipeline:
    categorical, numeric = categorical_and_numeric(frame)
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
    preprocess = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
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
    k: int | str = select_cap if frame.shape[1] >= select_cap else "all"
    return Pipeline(
        [
            ("preprocess", preprocess),
            ("select", SelectKBest(f_regression, k=k)),
            ("model", estimator),
        ]
    )


def prefixed_concat(frames: dict[str, pd.DataFrame], names: list[str]) -> pd.DataFrame:
    return pd.concat(
        [frames[name].add_prefix(f"{name}__") for name in names], axis=1
    )


def existing_active_prediction(pids: list[int], target: str) -> np.ndarray:
    path = (
        ROOT
        / "experiments"
        / "protocol_revision_after_clinical_labels"
        / "results"
        / f"oof_{target}_clinical_plus_anatomical_json.csv"
    )
    table = pd.read_csv(path)
    table["patient_id"] = table["patient_id"].astype(int)
    return table.set_index("patient_id").reindex(pids)["y_pred"].to_numpy(float)


def paired_bootstrap(
    y: np.ndarray, candidate: np.ndarray, reference: np.ndarray, seed: int
) -> dict[str, float]:
    point_a = metric_pack(y, candidate)
    point_b = metric_pack(y, reference)
    names = ["R2", "MAE", "RMSE", "within_1_0"]
    values = {name: np.empty(N_BOOT, float) for name in names}
    rng = np.random.RandomState(seed)
    n = len(y)
    for iteration in range(N_BOOT):
        index = rng.randint(0, n, n)
        sampled_y = y[index]
        error_a = candidate[index] - sampled_y
        error_b = reference[index] - sampled_y
        denominator = max(
            float(np.sum((sampled_y - sampled_y.mean()) ** 2)), 1e-12
        )
        a = {
            "R2": 1.0 - float(np.sum(error_a**2)) / denominator,
            "MAE": float(np.mean(np.abs(error_a))),
            "RMSE": float(np.sqrt(np.mean(error_a**2))),
            "within_1_0": float(np.mean(np.abs(error_a) <= 1.0)),
        }
        b = {
            "R2": 1.0 - float(np.sum(error_b**2)) / denominator,
            "MAE": float(np.mean(np.abs(error_b))),
            "RMSE": float(np.sqrt(np.mean(error_b**2))),
            "within_1_0": float(np.mean(np.abs(error_b) <= 1.0)),
        }
        for name in names:
            values[name][iteration] = a[name] - b[name]
    out: dict[str, float] = {}
    for name in names:
        out[f"Delta_{name}"] = point_a[name] - point_b[name]
        out[f"Delta_{name}_CI_low"] = float(np.quantile(values[name], 0.025))
        out[f"Delta_{name}_CI_high"] = float(np.quantile(values[name], 0.975))
    return out


def run() -> None:
    protocol = EXP / "protocol.md"
    outcomes = pd.read_csv(PREV / "data" / "raw_after_outcomes.csv")
    outcomes["patient_id"] = outcomes["patient_id"].astype(int)
    outcomes = outcomes.sort_values("patient_id").reset_index(drop=True)
    pids = outcomes["patient_id"].tolist()
    paths = {
        "C": PREV / "features" / "branch_clinical_pure.csv",
        "S": PREV / "features" / "branch_structured_clean.csv",
        "DG": PREV / "features" / "branch_deep_global.csv",
        "DL": PREV / "features" / "branch_deep_local.csv",
        "RG": PREV / "features" / "branch_rad_global.csv",
        "RL": PREV / "features" / "branch_rad_local.csv",
    }
    frames = {
        name: PREVIOUS.load_feature(path, pids) for name, path in paths.items()
    }
    views = {
        "CS90": prefixed_concat(frames, ["C", "S"]),
        "FULL6": prefixed_concat(frames, ["C", "S", "DG", "DL", "RG", "RL"]),
    }
    splits = list(
        RepeatedKFold(
            n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED
        ).split(np.zeros(len(pids)))
    )
    factories = algorithm_factories()
    prediction_rows: list[dict] = []
    attention_rows: list[dict] = []
    selection_rows: list[dict] = []
    convergence_rows: list[dict] = []

    for target_index, target in enumerate(TARGETS):
        y = outcomes[target].to_numpy(float)
        for split_id, (outer_train, outer_test) in enumerate(splits):
            inner: dict[str, np.ndarray] = {}
            outer: dict[str, np.ndarray] = {}
            for branch in ["C", "S", "DG", "DL", "RG", "RL"]:
                inner_pred, outer_pred, _ = (
                    PREVIOUS.branch_inner_and_outer_predictions(
                        branch,
                        frames[branch],
                        y,
                        outer_train,
                        outer_test,
                        split_id + 100 * target_index,
                    )
                )
                inner[branch] = inner_pred
                outer[branch] = outer_pred

            config_outer: dict[str, np.ndarray] = {}
            selected_modality: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for family, members in {
                "D": ["DG", "DL"],
                "R": ["RG", "RL"],
            }.items():
                train_matrix = np.column_stack([inner[name] for name in members])
                test_matrix = np.column_stack([outer[name] for name in members])
                candidates = {}
                for method_index, method in enumerate(GL_METHODS):
                    train_pred, test_pred, audit = fit_fusion_head(
                        method,
                        train_matrix,
                        y[outer_train],
                        test_matrix,
                        SEED
                        + 100000 * target_index
                        + 1000 * split_id
                        + method_index,
                    )
                    name = f"GL_{family}_{method}"
                    config_outer[name] = test_pred
                    candidates[method] = (train_pred, test_pred)
                    if method == "attention":
                        attention_rows.append(
                            {
                                "target": target,
                                "split_id": split_id,
                                "level": f"{family}_global_local",
                                "members": json.dumps(members),
                                **audit,
                            }
                        )
                selected_method = min(
                    GL_METHODS,
                    key=lambda method: (
                        math.sqrt(
                            mean_squared_error(
                                y[outer_train], candidates[method][0]
                            )
                        ),
                        GL_METHODS.index(method),
                    ),
                )
                selected_modality[family] = candidates[selected_method]
                selection_rows.append(
                    {
                        "target": target,
                        "split_id": split_id,
                        "family": family,
                        "selected_method": selected_method,
                    }
                )

            high_train = np.column_stack(
                [
                    inner["C"],
                    inner["S"],
                    selected_modality["D"][0],
                    selected_modality["R"][0],
                ]
            )
            high_test = np.column_stack(
                [
                    outer["C"],
                    outer["S"],
                    selected_modality["D"][1],
                    selected_modality["R"][1],
                ]
            )
            for method_index, method in enumerate(HIGH_METHODS):
                train_pred, test_pred, audit = fit_fusion_head(
                    method,
                    high_train,
                    y[outer_train],
                    high_test,
                    SEED
                    + 200000 * target_index
                    + 1000 * split_id
                    + method_index,
                    structured_index=1,
                )
                config_outer[f"HIGH_{method}"] = test_pred
                if method == "attention":
                    attention_rows.append(
                        {
                            "target": target,
                            "split_id": split_id,
                            "level": "C_S_D_R",
                            "members": json.dumps(["C", "S", "D", "R"]),
                            **audit,
                        }
                    )

            for view_name, frame in views.items():
                for algorithm_name, factory in factories.items():
                    model = make_algorithm_pipeline(frame.iloc[outer_train], factory())
                    try:
                        model.fit(frame.iloc[outer_train], y[outer_train])
                        prediction = np.asarray(
                            model.predict(frame.iloc[outer_test]), float
                        ).reshape(-1)
                        status = "ok"
                    except Exception as exc:
                        prediction = np.repeat(
                            float(np.mean(y[outer_train])), len(outer_test)
                        )
                        status = f"fallback_mean:{type(exc).__name__}:{exc}"
                    config_outer[
                        f"ML_{view_name}_{algorithm_name}"
                    ] = prediction
                    convergence_rows.append(
                        {
                            "target": target,
                            "split_id": split_id,
                            "view": view_name,
                            "algorithm": algorithm_name,
                            "status": status,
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
                        name: float(prediction[local_index])
                        for name, prediction in config_outer.items()
                    }
                )
                prediction_rows.append(row)
            print(
                f"completed target={target} split={split_id + 1}/{len(splits)}",
                flush=True,
            )

    raw = pd.DataFrame(prediction_rows)
    raw.to_csv(RESULTS / "outer_test_predictions.csv", index=False)
    pd.DataFrame(attention_rows).to_csv(
        RESULTS / "attention_gate_audit.csv", index=False
    )
    pd.DataFrame(selection_rows).to_csv(
        RESULTS / "global_local_method_selection.csv", index=False
    )
    pd.DataFrame(convergence_rows).to_csv(
        RESULTS / "algorithm_fit_status.csv", index=False
    )

    prediction_columns = [
        column
        for column in raw.columns
        if column
        not in {"target", "split_id", "repeat", "fold", "patient_id", "y_true"}
    ]
    patient = (
        raw.groupby(["target", "patient_id"], as_index=False)
        .agg(
            {
                "y_true": "first",
                **{column: "mean" for column in prediction_columns},
            }
        )
        .sort_values(["target", "patient_id"])
    )
    for target in TARGETS:
        mask = patient["target"].eq(target)
        patient.loc[mask, "REF_active_CS90"] = existing_active_prediction(
            pids, target
        )
    patient.to_csv(RESULTS / "patient_aggregated_predictions.csv", index=False)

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
            metric_rows.append(
                {
                    "target": target,
                    "configuration": configuration,
                    "n": len(part),
                    **metric_pack(
                        y, part[configuration].to_numpy(float)
                    ),
                }
            )
    metrics = pd.DataFrame(metric_rows).sort_values(
        ["target", "R2"], ascending=[True, False]
    )
    metrics.to_csv(RESULTS / "all_metrics.csv", index=False)

    pairs: list[tuple[str, str, str]] = []
    for method in HIGH_METHODS:
        pairs.append(
            (f"HIGH_{method}", "REF_active_CS90", "high_vs_active_CS90")
        )
    for family in ["D", "R"]:
        for method in GL_METHODS:
            if method != "local":
                pairs.append(
                    (
                        f"GL_{family}_{method}",
                        f"GL_{family}_local",
                        f"{family}_fusion_vs_local",
                    )
                )
    for algorithm in factories:
        pairs.extend(
            [
                (
                    f"ML_FULL6_{algorithm}",
                    f"ML_CS90_{algorithm}",
                    "same_algorithm_full6_vs_CS90",
                ),
                (
                    f"ML_FULL6_{algorithm}",
                    "REF_active_CS90",
                    "full6_algorithm_vs_active_CS90",
                ),
            ]
        )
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
                        SEED + 1000000 * target_index + pair_index,
                    ),
                }
            )
    pd.DataFrame(comparison_rows).to_csv(
        RESULTS / "paired_bootstrap.csv", index=False
    )
    manifest = {
        "protocol_sha256": sha256(protocol),
        "cohort_n": len(pids),
        "targets": TARGETS,
        "outer_cv": "RepeatedKFold 5x3 seed42",
        "inner_cv": "three-fold cross-fitting inside each outer train",
        "global_local_methods": GL_METHODS,
        "high_level_methods": HIGH_METHODS,
        "algorithms": list(factories),
        "n_algorithms": len(factories),
        "bootstrap_iterations": N_BOOT,
        "primary_lock_changed": False,
    }
    (RESULTS / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(metrics.groupby("target").head(15).to_string(index=False))


if __name__ == "__main__":
    run()
