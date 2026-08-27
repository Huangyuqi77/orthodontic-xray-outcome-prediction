"""Relock the three-endpoint model using raw clinical after-row outcomes.

Inputs are pretreatment clinical rows and x0 JSON landmarks.  The labels are
rebuilt from the paired after rows in clinical_data.xlsx:
  Lower_Move = after.Dis_LL_EP
  Upper_Move = after.Dis_UL_EP
  score      = after.score

The 78-case clinical_data_images.xlsx table is intentionally not used.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.anatomical_descriptors import compute_descriptors
from pipeline.landmark_preprocessing import parse_landmark_json


OUT = ROOT / "experiments" / "protocol_revision_after_clinical_labels"
RESULTS = OUT / "results"
DATA = OUT / "data"
IMAGE_ROOT = ROOT / "images_all"
CLINICAL_RAW = ROOT / "clinical_data.xlsx"
CLINICAL_PROCESSED = ROOT / "data_v3_adaptive" / "clinical_processed.csv"
MANIFEST = ROOT / "clinical_data_images_all.xlsx"
SEED = 42
N_SPLITS = 5
N_REPEATS = 3
N_BOOT = 5000
TARGETS = ["Lower_Move", "Upper_Move", "score"]
FEATURE_ROLES = ["anatomical_json", "clinical_excel_raw_before", "clinical_plus_anatomical_json"]
CATEGORICAL_SOURCE_COLUMNS = {"rawclin__gender", "rawclin__ethnic"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_json(pid: int, suffix: str) -> Path | None:
    for name in (f"{pid:04d}-{suffix}.json", f"{pid}-{suffix}.json"):
        p = IMAGE_ROOT / name
        if p.exists():
            return p
    return None


def json_descriptors(pids: Iterable[int]) -> pd.DataFrame:
    rows = []
    for pid in pids:
        p = resolve_json(int(pid), "x0")
        if p is None:
            raise RuntimeError(f"Missing x0 JSON for patient {pid}")
        parsed = parse_landmark_json(p)
        if not parsed["coords_px"]:
            raise RuntimeError(f"No parsed landmarks in {p}")
        rows.append({"patient_id": int(pid), **compute_descriptors(parsed["coords_px"])})
    return pd.DataFrame(rows).set_index("patient_id").sort_index()


def metric_pack(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    e = np.abs(p - y)
    return {
        "R2": float(r2_score(y, p)),
        "MAE": float(mean_absolute_error(y, p)),
        "RMSE": float(math.sqrt(mean_squared_error(y, p))),
        "within_0_5": float(np.mean(e <= 0.5)),
        "within_1_0": float(np.mean(e <= 1.0)),
        "within_2_0": float(np.mean(e <= 2.0)),
        "Pearson": float(pd.Series(y).corr(pd.Series(p), method="pearson")),
        "Spearman": float(pd.Series(y).corr(pd.Series(p), method="spearman")),
    }


def bootstrap_ci(y: np.ndarray, p: np.ndarray, seed: int) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(N_BOOT):
        ix = rng.integers(0, len(y), len(y))
        vals.append(metric_pack(y[ix], p[ix]))
    b = pd.DataFrame(vals)
    out = {}
    for m in ["R2", "MAE", "RMSE", "within_1_0", "within_2_0"]:
        out[f"{m}_CI_low"] = float(np.percentile(b[m], 2.5))
        out[f"{m}_CI_high"] = float(np.percentile(b[m], 97.5))
    return out


def paired_delta(y: np.ndarray, p: np.ndarray, ref: np.ndarray, seed: int) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(N_BOOT):
        ix = rng.integers(0, len(y), len(y))
        a, b = metric_pack(y[ix], p[ix]), metric_pack(y[ix], ref[ix])
        vals.append({
            "Delta_R2": a["R2"] - b["R2"],
            "Delta_MAE": a["MAE"] - b["MAE"],
            "Delta_RMSE": a["RMSE"] - b["RMSE"],
            "Delta_within_1_0": a["within_1_0"] - b["within_1_0"],
        })
    b = pd.DataFrame(vals)
    out = {}
    for m in b.columns:
        out[f"{m}_CI_low"] = float(np.percentile(b[m], 2.5))
        out[f"{m}_CI_high"] = float(np.percentile(b[m], 97.5))
    return out


def make_pipe(X: pd.DataFrame) -> Pipeline:
    # Gender is coded as 1/2 in the source workbook, but those values are
    # nominal sex categories rather than an ordinal numeric predictor.  Keep
    # this rule explicit so the primary lock cannot silently revert to the
    # old dtype-based numeric handling when a source table is re-read.
    cat = [
        c for c in X.columns
        if c in CATEGORICAL_SOURCE_COLUMNS
        or not pd.api.types.is_numeric_dtype(X[c])
    ]
    num = [c for c in X.columns if c not in cat]
    try:
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        enc = OneHotEncoder(handle_unknown="ignore", sparse=False)
    prep = ColumnTransformer([
        ("num", Pipeline([( "impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
        ("cat", Pipeline([( "impute", SimpleImputer(strategy="most_frequent")), ("onehot", enc)]), cat),
    ], remainder="drop")
    return Pipeline([
        ("preprocess", prep),
        ("variance", VarianceThreshold(threshold=0.0)),
        ("model", ExtraTreesRegressor(
            n_estimators=240, min_samples_leaf=4, max_features=0.75,
            random_state=SEED, n_jobs=-1,
        )),
    ])


def load_inputs():
    raw = pd.read_excel(CLINICAL_RAW)
    manifest = pd.read_excel(MANIFEST)
    manifest["patient_id"] = manifest["patient_id"].astype(int)
    before = raw.loc[raw["treatment"].astype(str).str.lower().eq("before")].copy()
    after = raw.loc[raw["treatment"].astype(str).str.lower().eq("after")].copy()
    before["Index"] = before["Index"].astype(int)
    after["Index"] = after["Index"].astype(int)
    if before["Index"].duplicated().any() or after["Index"].duplicated().any():
        raise RuntimeError("Duplicate before/after clinical row per patient")
    manual = manifest.loc[
        manifest["manual_landmarks_available"].astype(bool)
        & manifest["cohort"].astype(str).str.lower().eq("old")
    ]
    before_ids, after_ids, manual_ids = set(before["Index"]), set(after["Index"]), set(manual["patient_id"])
    json_x0_ids = {int(p.stem.split("-")[0]) for p in IMAGE_ROOT.glob("*-x0.json") if "-x0" in p.stem}
    # x1 JSON files describe the post-treatment image/landmark state. They
    # must not determine eligibility for a model whose predictors are
    # pretreatment variables and whose labels come from the after clinical row.
    pids = sorted(before_ids & after_ids & manual_ids & json_x0_ids)
    if len(pids) != 771:
        raise RuntimeError(f"Expected 771 old/manual paired cases, got {len(pids)}")

    b = before.set_index("Index").loc[pids]
    a = after.set_index("Index").loc[pids]
    y = pd.DataFrame({
        "Lower_Move": a["Dis_LL_EP"].astype(float),
        "Upper_Move": a["Dis_UL_EP"].astype(float),
        "score": a["score"].astype(float),
    }, index=pids)
    if y.isna().any().any():
        raise RuntimeError("Missing after-row outcome values")

    exclude = {"sn", "Index", "patient_id", "score", "treatment"}
    cols = [c for c in b.columns if c not in exclude]
    clinical = b[cols].copy()
    if "gender" not in clinical.columns:
        raise RuntimeError("The pretreatment clinical table has no gender field")
    gender_numeric = pd.to_numeric(clinical["gender"], errors="coerce")
    if gender_numeric.isna().any() or not set(gender_numeric.astype(int).unique()).issubset({1, 2}):
        raise RuntimeError("Unexpected pretreatment gender coding; expected only source codes 1 and 2")
    # Preserve the source mapping while forcing nominal, one-hot treatment in
    # every Extra Trees pipeline (primary, clinical-only and combined).
    clinical["gender"] = gender_numeric.map({1: "male", 2: "female"}).astype(object)
    clinical.index.name = "patient_id"
    clinical.columns = [f"rawclin__{c}" for c in clinical.columns]
    desc = json_descriptors(pids)
    desc.columns = [f"desc__{c}" for c in desc.columns]
    frames = {
        "anatomical_json": desc,
        "clinical_excel_raw_before": clinical,
        "clinical_plus_anatomical_json": pd.concat([desc, clinical], axis=1),
    }

    # Audit the historical processed labels without using them for training.
    proc = pd.read_csv(CLINICAL_PROCESSED).set_index("patient_id")
    legacy_delta = pd.DataFrame({
        "Lower_Move": a["Dis_LL_EP"].to_numpy(float) - b["Dis_LL_EP"].to_numpy(float),
        "Upper_Move": a["Dis_UL_EP"].to_numpy(float) - b["Dis_UL_EP"].to_numpy(float),
        "score": a["score"].to_numpy(float),
    }, index=pids)
    old = proc.loc[pids, TARGETS]
    audit = {
        "label_source": "clinical_data.xlsx after rows",
        "n_patients": len(pids),
        "after_columns": {"Lower_Move": "Dis_LL_EP", "Upper_Move": "Dis_UL_EP", "score": "score"},
        "before_rows": int(len(before)),
        "after_rows": int(len(after)),
        "preprocessing": {
            "categorical_source_fields": {
                "gender": "one-hot categorical; source code 1=male, 2=female",
                "ethnic": "one-hot categorical",
            },
            "numeric_source_fields": int(sum(pd.api.types.is_numeric_dtype(clinical[c]) for c in clinical.columns if c not in {"rawclin__gender", "rawclin__ethnic"})),
            "n_raw_clinical_predictors": int(clinical.shape[1]),
            "n_raw_combined_predictors": int(clinical.shape[1] + desc.shape[1]),
            "n_encoded_combined_predictors_before_variance_filter": int(
                sum(pd.api.types.is_numeric_dtype(clinical[c]) for c in clinical.columns if c not in {"rawclin__gender", "rawclin__ethnic"})
                + clinical["rawclin__gender"].nunique(dropna=True)
                + clinical["rawclin__ethnic"].nunique(dropna=True)
                + desc.shape[1]
            ),
            "variance_threshold": 0.0,
        },
        "legacy_processed_not_used_for_training": True,
        "legacy_delta_matches_processed": {
            t: bool(np.allclose(legacy_delta[t].to_numpy(float), old[t].to_numpy(float), rtol=1e-9, atol=1e-9))
            for t in ["Lower_Move", "Upper_Move"]
        },
        "after_score_matches_processed": bool(np.allclose(y["score"].to_numpy(float), old["score"].to_numpy(float), rtol=1e-9, atol=1e-9)),
        "new_label_summary": {
            t: {"min": float(y[t].min()), "max": float(y[t].max()), "mean": float(y[t].mean()), "sd": float(y[t].std(ddof=1))}
            for t in TARGETS
        },
        "excluded_78_case_table": "clinical_data_images.xlsx",
        "x0_json_required_for_locked_cohort": True,
        "x1_json_used_for_cohort_selection": False,
        "x1_json_used_as_predictor": False,
    }
    return pids, frames, y, audit


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    pids, frames, ydf, audit = load_inputs()
    pd.DataFrame({"patient_id": pids}).to_csv(DATA / "locked_patient_ids_771.csv", index=False)
    (RESULTS / "label_reconstruction_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    rkf = RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    splits = list(rkf.split(np.zeros(len(pids))))
    split_rows = []
    for sid, (tr, te) in enumerate(splits):
        for i in tr:
            split_rows.append({"split_id": sid, "repeat": sid // N_SPLITS, "fold": sid % N_SPLITS, "patient_id": pids[i], "role": "train"})
        for i in te:
            split_rows.append({"split_id": sid, "repeat": sid // N_SPLITS, "fold": sid % N_SPLITS, "patient_id": pids[i], "role": "test"})
    pd.DataFrame(split_rows).to_csv(DATA / "fixed_repeated5foldx3_assignments.csv", index=False)

    metric_rows, fold_rows, delta_rows = [], [], []
    predictions = {}
    for target in TARGETS:
        y = ydf[target].to_numpy(float)
        predictions[target] = {}
        for role in FEATURE_ROLES:
            X = frames[role]
            total = np.zeros(len(y), dtype=float)
            count = np.zeros(len(y), dtype=float)
            for sid, (tr, te) in enumerate(splits):
                pipe = make_pipe(X)
                pipe.fit(X.iloc[tr], y[tr])
                pred = pipe.predict(X.iloc[te])
                total[te] += pred
                count[te] += 1
                fold_rows.append({"target": target, "feature_role": role, "split_id": sid, "repeat": sid // N_SPLITS, "fold": sid % N_SPLITS, **metric_pack(y[te], pred)})
            oof = total / count
            predictions[target][role] = oof
            metric_rows.append({"target": target, "feature_role": role, "n": len(y), "n_features_raw": X.shape[1], **metric_pack(y, oof), **bootstrap_ci(y, oof, SEED + len(metric_rows))})
            pd.DataFrame({"patient_id": pids, "y_true": y, "y_pred": oof}).to_csv(RESULTS / f"oof_{target}_{role}.csv", index=False)
        ref = predictions[target]["anatomical_json"]
        for role in ["clinical_excel_raw_before", "clinical_plus_anatomical_json"]:
            a, b = metric_pack(y, predictions[target][role]), metric_pack(y, ref)
            delta_rows.append({"target": target, "reference": "anatomical_json", "candidate": role,
                               "Delta_R2": a["R2"] - b["R2"], "Delta_MAE": a["MAE"] - b["MAE"],
                               "Delta_RMSE": a["RMSE"] - b["RMSE"], "Delta_within_1_0": a["within_1_0"] - b["within_1_0"],
                               **paired_delta(y, predictions[target][role], ref, SEED + 100 + len(delta_rows))})

    pd.DataFrame(metric_rows).to_csv(RESULTS / "three_endpoint_model_metrics.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(RESULTS / "three_endpoint_fold_metrics.csv", index=False)
    pd.DataFrame(delta_rows).to_csv(RESULTS / "paired_bootstrap_vs_anatomical.csv", index=False)

    inputs = []
    for path in [CLINICAL_RAW, CLINICAL_PROCESSED, MANIFEST]:
        inputs.append({"path": str(path.relative_to(ROOT)), "sha256": sha256(path), "bytes": path.stat().st_size})
    pd.DataFrame(inputs).to_csv(DATA / "input_hash_manifest.csv", index=False)
    summary = pd.DataFrame(metric_rows)
    primary = summary[(summary.target == "Lower_Move") & (summary.feature_role == "clinical_plus_anatomical_json")].iloc[0]
    lock = {
        "model_lock_id": "primary_lower_move_after_clinical_labels_et_20260725",
        "status": "locked_after_raw_after_label_reconstruction",
        "cohort": {"name": "old_manual_landmark", "n": 771, "excluded_78_case_table": "clinical_data_images.xlsx"},
        "inputs": {
            "clinical_before": "clinical_data.xlsx::treatment=before",
            "anatomical_before": "images_all/*-x0.json",
            "postoperative_json": "not used for cohort selection, feature extraction, or prediction; x1 JSON is excluded from the active lock",
            "labels": "clinical_data.xlsx::treatment=after",
        },
        "label_definition": {"Lower_Move": "after.Dis_LL_EP", "Upper_Move": "after.Dis_UL_EP", "score": "after.score"},
        "primary": {"target": "Lower_Move", "feature_role": "clinical_plus_anatomical_json", "n_features_raw": int(primary.n_features_raw), "n_encoded_predictors_before_variance_filter": 100, "R2": float(primary.R2), "MAE": float(primary.MAE), "RMSE": float(primary.RMSE), "within_1_0": float(primary.within_1_0)},
        "preprocessing": {
            "categorical_source_fields": {
                "gender": "one-hot categorical; source code 1=male, 2=female",
                "ethnic": "one-hot categorical",
            },
            "numeric_source_fields": 55,
            "n_raw_clinical_predictors": 57,
            "n_raw_combined_predictors": 90,
            "n_encoded_combined_predictors_before_variance_filter": 100,
            "variance_threshold": 0.0,
        },
        "model": {"name": "ExtraTreesRegressor", "n_estimators": 240, "min_samples_leaf": 4, "max_features": 0.75, "random_state": SEED},
        "validation": {"method": "RepeatedKFold", "n_splits": N_SPLITS, "n_repeats": N_REPEATS, "patient_level": True, "preprocessing_fit_inside_training_folds": True, "fresh_oof": True, "bootstrap_iterations": N_BOOT},
        "artifacts": {"metrics": "results/three_endpoint_model_metrics.csv", "labels": "results/label_reconstruction_audit.json", "splits": "data/fixed_repeated5foldx3_assignments.csv"},
    }
    (RESULTS / "after_label_primary_lock.json").write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# Raw after-row label reconstruction and three-endpoint relock",
        "",
        "The 771-case old/manual cohort was relocked using raw after-row outcomes from clinical_data.xlsx. The 78-case clinical_data_images.xlsx table was excluded.",
        "",
        "Inputs were treatment=before clinical variables and x0 JSON landmark descriptors. Labels were read only from treatment=after: Lower_Move=Dis_LL_EP, Upper_Move=Dis_UL_EP, and score=score. Postoperative x1 JSON files were not used for cohort selection, feature extraction, or prediction.",
        "",
        "The primary lock is the Lower_Move clinical-plus-anatomical JSON model. Upper_Move and score were retrained under the same fixed patient-level repeated 5-fold CV x3 protocol as secondary endpoints.",
        "",
        "See three_endpoint_model_metrics.csv and label_reconstruction_audit.json for all endpoint-specific results and provenance.",
    ]
    (RESULTS / "after_label_relock_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(summary[["target", "feature_role", "R2", "MAE", "RMSE", "within_1_0"]].to_string(index=False))


if __name__ == "__main__":
    main()
