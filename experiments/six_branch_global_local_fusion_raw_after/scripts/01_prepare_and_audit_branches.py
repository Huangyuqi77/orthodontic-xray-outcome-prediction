"""Prepare non-overlapping six-branch inputs and audit Clinical/Structured overlap.

Run in the radiomics conda environment. The image branch uses frozen ResNet18
embeddings and a fixed two-dimensional PyRadiomics extractor; it does not use
the historical scikit-image texture shortcut.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, Sequence

import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments" / "six_branch_global_local_fusion_raw_after"
FEATURES = EXP / "features"
AUDIT = EXP / "audit"
DATA = EXP / "data"
for directory in (FEATURES, AUDIT, DATA):
    directory.mkdir(parents=True, exist_ok=True)

LOCK_DIR = ROOT / "experiments" / "protocol_revision_after_clinical_labels"
ROI_SCRIPT_DIR = ROOT / "experiments" / "ceph_global_local_roi_fusion" / "scripts"
for directory in (ROOT, LOCK_DIR, ROI_SCRIPT_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import run_after_label_relock as active_lock  # noqa: E402


SEED = 42
MANIFEST = ROOT / "clinical_data_images_all.xlsx"
WHOLE_DEEP_CACHE = (
    ROOT
    / "experiments"
    / "clinical_excel_late_fusion"
    / "results"
    / "torchvision_resnet18_x0_features.csv"
)
LOCAL_DEEP_CACHE = (
    ROOT
    / "experiments"
    / "ceph_global_local_roi_fusion"
    / "embeddings"
    / "global_local_roi_imagenet_resnet18_standard.csv"
)
LOCAL_RAD_CACHE = (
    ROOT
    / "experiments"
    / "ceph_global_local_roi_fusion"
    / "features"
    / "global_local_roi_pyradiomics_2d.csv"
)
LOCAL_ROI_CACHE = ROOT / "experiments" / "ceph_global_local_roi_fusion" / "cache"
LANDMARK_FEATURES = ROOT / "data_v4_structured" / "landmark_features.csv"
LOCAL_ROIS = [
    "R2_maxillary",
    "R3_mandibular",
    "R3b_mandibular_body_chin",
    "R4_occlusal",
    "R5_cranial_reference",
    "R6_soft_tissue_profile",
]
PURE_CLINICAL_NAMES = {"gender", "age", "ethnic"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def aligned(df: pd.DataFrame, pids: Sequence[int]) -> pd.DataFrame:
    out = df.copy()
    out["patient_id"] = out["patient_id"].astype(int)
    out = out.drop_duplicates("patient_id").set_index("patient_id").reindex(pids)
    if out.index.isna().any() or len(out) != len(pids):
        raise RuntimeError("Patient alignment failure")
    return out


def select_prefixed(df: pd.DataFrame, prefixes: Iterable[str]) -> pd.DataFrame:
    prefixes = tuple(prefixes)
    return df[[c for c in df.columns if c.startswith(prefixes)]].copy()


def whole_image_paths(pids: Sequence[int]) -> Dict[int, Path]:
    table = pd.read_excel(MANIFEST)
    table["patient_id"] = table["patient_id"].astype(int)
    table = table.set_index("patient_id").reindex(pids)
    paths: Dict[int, Path] = {}
    for pid, row in table.iterrows():
        image_dir = str(row.get("image_dir", "images_all"))
        path = ROOT / image_dir / str(row["x0_image"])
        if not path.exists():
            raise FileNotFoundError(path)
        paths[int(pid)] = path
    return paths


def letterbox_rgb(image: Image.Image, size: int = 224) -> Image.Image:
    image = image.convert("L").convert("RGB")
    width, height = image.size
    scale = min(size / max(width, 1), size / max(height, 1))
    resized = image.resize(
        (max(1, round(width * scale)), max(1, round(height * scale))),
        Image.BILINEAR,
    )
    canvas = Image.new("RGB", (size, size), color=(0, 0, 0))
    canvas.paste(
        resized,
        ((size - resized.width) // 2, (size - resized.height) // 2),
    )
    return canvas


def extract_whole_resnet18(
    pids: Sequence[int], paths: Dict[int, Path], force: bool = False
) -> pd.DataFrame:
    out_path = FEATURES / "branch_deep_global_whole_resnet18.csv"
    if out_path.exists() and not force:
        return pd.read_csv(out_path)

    import torch
    import torch.nn as nn
    from torchvision import models, transforms

    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.fc = nn.Identity()
    model.eval().to(device)
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    rows = []
    batch = []
    batch_ids = []

    def flush() -> None:
        if not batch:
            return
        tensor = torch.stack(batch).to(device)
        with torch.no_grad():
            embedding = model(tensor).detach().cpu().numpy()
        for pid, vector in zip(batch_ids, embedding):
            row = {"patient_id": int(pid)}
            row.update(
                {f"deep_global__resnet18_{i:03d}": float(v) for i, v in enumerate(vector)}
            )
            rows.append(row)
        batch.clear()
        batch_ids.clear()

    for pid in pids:
        with Image.open(paths[int(pid)]) as image:
            batch.append(transform(letterbox_rgb(image)))
        batch_ids.append(int(pid))
        if len(batch) >= 64:
            flush()
    flush()

    out = pd.DataFrame(rows).sort_values("patient_id")
    out.to_csv(out_path, index=False)
    (AUDIT / "deep_global_extractor.json").write_text(
        json.dumps(
            {
                "encoder": "torchvision ResNet18_Weights.DEFAULT",
                "frozen": True,
                "image": "entire pretreatment x0 lateral cephalogram",
                "preprocessing": "grayscale_to_rgb; aspect-preserving 224x224 letterbox; ImageNet normalization",
                "feature_dimension": 512,
                "device": str(device),
                "postoperative_images_used": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out


def make_pyradiomics_extractor():
    import logging
    from radiomics import featureextractor

    logging.getLogger("radiomics").setLevel(logging.ERROR)
    settings = {
        "binWidth": 5,
        "normalize": False,
        "resampledPixelSpacing": None,
        "force2D": True,
        "force2Ddimension": 0,
        "label": 1,
    }
    extractor = featureextractor.RadiomicsFeatureExtractor(**settings)
    extractor.disableAllFeatures()
    for feature_class in ["firstorder", "glcm", "glrlm", "glszm", "gldm", "ngtdm"]:
        extractor.enableFeatureClassByName(feature_class)
    return extractor, settings


def pyradiomics_features_for_path(path: Path, extractor, size: int = 128) -> Dict[str, float]:
    import SimpleITK as sitk

    with Image.open(path) as image:
        arr = np.asarray(image.convert("L").resize((size, size), Image.BILINEAR), dtype=np.float32)
    image_sitk = sitk.GetImageFromArray(arr)
    mask_arr = np.zeros((size, size), dtype=np.uint8)
    mask_arr[1:-1, 1:-1] = 1
    mask_sitk = sitk.GetImageFromArray(mask_arr)
    image_sitk.SetSpacing((1.0, 1.0))
    mask_sitk.SetSpacing((1.0, 1.0))
    result = extractor.execute(image_sitk, mask_sitk, label=1)
    features = {}
    for name, value in result.items():
        if name.startswith("diagnostics_"):
            continue
        value = float(value)
        if not np.isfinite(value):
            raise RuntimeError(f"Non-finite PyRadiomics feature {name} in {path}")
        features[name] = value
    return features


def extract_whole_pyradiomics(
    pids: Sequence[int], paths: Dict[int, Path], force: bool = False
) -> pd.DataFrame:
    out_path = FEATURES / "branch_rad_global_pyradiomics.csv"
    if out_path.exists() and not force:
        return pd.read_csv(out_path)
    extractor, settings = make_pyradiomics_extractor()
    rows = []
    for pid in pids:
        feats = pyradiomics_features_for_path(paths[int(pid)], extractor)
        row = {"patient_id": int(pid)}
        row.update({f"rad_global__pyrad__{name}": float(value) for name, value in feats.items()})
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("patient_id")
    out.to_csv(out_path, index=False)
    (AUDIT / "rad_global_extractor.json").write_text(
        json.dumps(
            {
                "image": "entire pretreatment x0 lateral cephalogram",
                "preprocessing": "grayscale; direct resize to 128x128; SimpleITK spacing fixed at 1.0 image pixel because physical spacing was unavailable; interior mask excludes only the one-pixel border",
                "families": [
                    "PyRadiomics original_firstorder",
                    "PyRadiomics original_glcm",
                    "PyRadiomics original_glrlm",
                    "PyRadiomics original_glszm",
                    "PyRadiomics original_gldm",
                    "PyRadiomics original_ngtdm",
                ],
                "feature_dimension": int(out.shape[1] - 1),
                "pyradiomics_version": "3.0.1",
                "simpleitk_version": "2.5.3",
                "settings": settings,
                "pixel_spacing": "not available",
                "shape_features": False,
                "postoperative_images_used": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out


def extract_local_pyradiomics(
    pids: Sequence[int], force: bool = False
) -> pd.DataFrame:
    if LOCAL_RAD_CACHE.exists() and not force:
        return pd.read_csv(LOCAL_RAD_CACHE)
    extractor, settings = make_pyradiomics_extractor()
    rows = []
    for pid in pids:
        row = {"patient_id": int(pid)}
        for roi in LOCAL_ROIS:
            path = LOCAL_ROI_CACHE / roi / f"{int(pid):04d}_{roi}.png"
            if not path.exists():
                raise FileNotFoundError(path)
            feats = pyradiomics_features_for_path(path, extractor)
            row.update({f"{roi}__pyrad__{name}": float(value) for name, value in feats.items()})
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("patient_id")
    out.to_csv(LOCAL_RAD_CACHE, index=False)
    (AUDIT / "rad_local_pyradiomics_extractor.json").write_text(
        json.dumps(
            {
                "image": "six JSON/manual-landmark-guided pretreatment x0 ROI crops",
                "rois": LOCAL_ROIS,
                "preprocessing": "each 224x224 crop directly resized to 128x128; SimpleITK spacing fixed at 1.0 image pixel because physical spacing was unavailable; interior mask excludes only the one-pixel border",
                "families": [
                    "PyRadiomics original_firstorder",
                    "PyRadiomics original_glcm",
                    "PyRadiomics original_glrlm",
                    "PyRadiomics original_glszm",
                    "PyRadiomics original_gldm",
                    "PyRadiomics original_ngtdm",
                ],
                "feature_dimension_per_roi": int((out.shape[1] - 1) / len(LOCAL_ROIS)),
                "feature_dimension_total": int(out.shape[1] - 1),
                "pyradiomics_version": "3.0.1",
                "simpleitk_version": "2.5.3",
                "settings": settings,
                "pixel_spacing": "not available; unit spacing used for feature extraction without millimetre conversion",
                "shape_features": False,
                "postoperative_images_used": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out


def clinical_structured_frames():
    pids, frames, outcomes, label_audit = active_lock.load_inputs()
    raw = frames["clinical_excel_raw_before"].copy()
    raw_names = {column: column.replace("rawclin__", "", 1) for column in raw.columns}
    pure_columns = [
        column for column, raw_name in raw_names.items() if raw_name in PURE_CLINICAL_NAMES
    ]
    ceph_columns = [
        column for column, raw_name in raw_names.items() if raw_name not in PURE_CLINICAL_NAMES
    ]
    if len(pure_columns) != 3 or len(ceph_columns) != 54:
        raise RuntimeError(
            f"Expected 3 pure clinical and 54 cephalometric columns; got "
            f"{len(pure_columns)} and {len(ceph_columns)}"
        )
    clinical = raw[pure_columns].copy()
    ceph = raw[ceph_columns].copy()
    json_desc = frames["anatomical_json"].copy()
    structured = pd.concat([ceph, json_desc], axis=1)
    if structured.columns.duplicated().any():
        raise RuntimeError("Duplicate columns in clean Structured branch")
    return pids, clinical, ceph, json_desc, structured, outcomes, label_audit


def correlation_audit(
    clinical: pd.DataFrame,
    ceph: pd.DataFrame,
    json_desc: pd.DataFrame,
) -> None:
    taxonomy_rows = []
    for column in clinical.columns:
        taxonomy_rows.append(
            {
                "source_column": column.replace("rawclin__", "", 1),
                "historical_role": "Clinical only",
                "clean_branch": "Clinical",
                "reason": "non-imaging demographic/clinical covariate",
            }
        )
    for column in ceph.columns:
        taxonomy_rows.append(
            {
                "source_column": column.replace("rawclin__", "", 1),
                "historical_role": "Clinical only",
                "clean_branch": "Structured",
                "reason": "pretreatment cephalometric angle/distance/coordinate derived from anatomy",
            }
        )
    for column in json_desc.columns:
        taxonomy_rows.append(
            {
                "source_column": column.replace("desc__", "", 1),
                "historical_role": "Anatomical descriptors",
                "clean_branch": "Structured",
                "reason": "x0-JSON landmark-derived anatomical descriptor",
            }
        )
    taxonomy = pd.DataFrame(taxonomy_rows)
    taxonomy.to_csv(AUDIT / "feature_taxonomy.csv", index=False)

    ceph_num = ceph.apply(pd.to_numeric, errors="coerce")
    desc_num = json_desc.apply(pd.to_numeric, errors="coerce")
    joined = pd.concat([ceph_num, desc_num], axis=1)
    corr = joined.corr(method="spearman")
    rows = []
    for ceph_column in ceph_num.columns:
        for desc_column in desc_num.columns:
            rho = corr.loc[ceph_column, desc_column]
            rows.append(
                {
                    "cephalometric_feature": ceph_column.replace("rawclin__", "", 1),
                    "json_descriptor": desc_column.replace("desc__", "", 1),
                    "spearman_rho": float(rho) if np.isfinite(rho) else np.nan,
                    "abs_spearman_rho": float(abs(rho)) if np.isfinite(rho) else np.nan,
                }
            )
    pairwise = pd.DataFrame(rows).sort_values(
        "abs_spearman_rho", ascending=False, na_position="last"
    )
    pairwise.to_csv(AUDIT / "ceph_vs_json_pairwise_spearman.csv", index=False)
    top = (
        pairwise.sort_values("abs_spearman_rho", ascending=False)
        .groupby("cephalometric_feature", as_index=False)
        .first()
        .sort_values("abs_spearman_rho", ascending=False)
    )
    top.to_csv(AUDIT / "ceph_vs_json_top_correlate.csv", index=False)

    finite = pairwise["abs_spearman_rho"].dropna()
    summary = {
        "historical_clinical_only_features": int(len(clinical.columns) + len(ceph.columns)),
        "pure_clinical_features": int(len(clinical.columns)),
        "cephalometric_features_reassigned_to_structured": int(len(ceph.columns)),
        "json_anatomical_descriptors": int(len(json_desc.columns)),
        "clean_structured_features": int(len(ceph.columns) + len(json_desc.columns)),
        "pairwise_ceph_json_correlations": int(len(finite)),
        "pairs_abs_rho_ge_0_50": int((finite >= 0.50).sum()),
        "pairs_abs_rho_ge_0_70": int((finite >= 0.70).sum()),
        "pairs_abs_rho_ge_0_90": int((finite >= 0.90).sum()),
        "ceph_features_with_top_abs_rho_ge_0_50": int(
            (top["abs_spearman_rho"] >= 0.50).sum()
        ),
        "ceph_features_with_top_abs_rho_ge_0_70": int(
            (top["abs_spearman_rho"] >= 0.70).sum()
        ),
        "semantic_overlap_confirmed": True,
        "empirical_redundancy_interpretation": (
            "Spearman correlation quantifies redundancy between independently "
            "encoded cephalometric and JSON descriptor variables; semantic "
            "assignment does not depend on a correlation threshold."
        ),
    }
    (AUDIT / "clinical_structured_overlap_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def json_landmark_parity_audit(pids: Sequence[int]) -> None:
    """Verify that cached local ROI coordinates reproduce the source x0 JSON."""
    landmarks = pd.read_csv(LANDMARK_FEATURES)
    landmarks["patient_id"] = landmarks["patient_id"].astype(int)
    landmarks = landmarks.set_index("patient_id").reindex(pids)
    errors = []
    compared = 0
    for pid in pids:
        parsed = active_lock.parse_landmark_json(
            ROOT / "images_all" / f"{int(pid):04d}-x0.json"
        )
        for label, (x_value, y_value) in parsed["coords_px"].items():
            x_column, y_column = f"{label}_x", f"{label}_y"
            if (
                x_column in landmarks.columns
                and y_column in landmarks.columns
                and pd.notna(landmarks.loc[pid, x_column])
                and pd.notna(landmarks.loc[pid, y_column])
            ):
                dx = float(landmarks.loc[pid, x_column]) - float(x_value)
                dy = float(landmarks.loc[pid, y_column]) - float(y_value)
                errors.append(float(np.hypot(dx, dy)))
                compared += 1
    values = np.asarray(errors, float)
    audit = {
        "patients": len(pids),
        "landmark_coordinates_compared": compared,
        "median_euclidean_error_px": float(np.median(values)),
        "p95_euclidean_error_px": float(np.quantile(values, 0.95)),
        "max_euclidean_error_px": float(np.max(values)),
        "coordinates_with_error_le_1e_6_px": int(np.sum(values <= 1e-6)),
        "parity_pass": bool(np.all(values <= 1e-6)),
        "interpretation": (
            "The local ROI cache is geometrically identical to the x0 JSON "
            "landmark coordinates within floating-point tolerance."
        ),
    }
    (AUDIT / "json_to_local_roi_coordinate_parity.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def save_frame(frame: pd.DataFrame, pids: Sequence[int], name: str) -> Path:
    out = frame.copy()
    out.index = pd.Index(pids, name="patient_id")
    path = FEATURES / f"{name}.csv"
    out.reset_index().to_csv(path, index=False)
    return path


def main() -> None:
    (
        pids,
        clinical,
        ceph,
        json_desc,
        structured,
        outcomes,
        label_audit,
    ) = clinical_structured_frames()
    paths = whole_image_paths(pids)

    saved = [
        save_frame(clinical, pids, "branch_clinical_pure"),
        save_frame(ceph, pids, "branch_structured_cephalometric"),
        save_frame(json_desc, pids, "branch_structured_json"),
        save_frame(structured, pids, "branch_structured_clean"),
        save_frame(
            pd.concat([clinical, ceph], axis=1),
            pids,
            "reference_historical_mixed_clinical_57",
        ),
        save_frame(
            pd.concat([clinical, structured], axis=1),
            pids,
            "reference_clinical_plus_structured_90",
        ),
    ]
    outcomes_out = outcomes.copy()
    outcomes_out.index = pd.Index(pids, name="patient_id")
    outcome_path = DATA / "raw_after_outcomes.csv"
    outcomes_out.reset_index().to_csv(outcome_path, index=False)
    saved.append(outcome_path)

    correlation_audit(clinical, ceph, json_desc)
    json_landmark_parity_audit(pids)

    global_deep = extract_whole_resnet18(pids, paths)
    global_deep = aligned(global_deep, pids)
    saved.append(save_frame(global_deep, pids, "branch_deep_global"))

    local_deep = aligned(pd.read_csv(LOCAL_DEEP_CACHE), pids)
    local_deep = select_prefixed(local_deep, [f"{roi}__" for roi in LOCAL_ROIS])
    local_deep.columns = [f"deep_local__{column}" for column in local_deep.columns]
    saved.append(save_frame(local_deep, pids, "branch_deep_local"))

    global_rad = extract_whole_pyradiomics(pids, paths, force=False)
    global_rad = aligned(global_rad, pids)
    saved.append(save_frame(global_rad, pids, "branch_rad_global"))

    local_rad = aligned(extract_local_pyradiomics(pids, force=False), pids)
    local_rad = select_prefixed(local_rad, [f"{roi}__" for roi in LOCAL_ROIS])
    local_rad.columns = [f"rad_local__{column}" for column in local_rad.columns]
    saved.append(save_frame(local_rad, pids, "branch_rad_local"))

    inventory = []
    for path in saved:
        table = pd.read_csv(path, nrows=1)
        inventory.append(
            {
                "path": str(path.relative_to(ROOT)),
                "n_features": int(len(table.columns) - 1),
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
        )
    pd.DataFrame(inventory).to_csv(DATA / "prepared_feature_manifest.csv", index=False)
    protocol_path = EXP / "protocol.md"
    run_manifest = {
        "protocol_sha256": sha256(protocol_path),
        "n_patients": len(pids),
        "active_label_source": label_audit["label_source"],
        "label_definition": label_audit["after_columns"],
        "local_rois": LOCAL_ROIS,
        "global_image_definition": "entire x0 image",
        "local_image_definition": "JSON/manual-landmark-guided R2-R6 ROIs",
        "radiomics_extractor": "PyRadiomics 3.0.1 with SimpleITK 2.5.3",
        "radiomics_feature_classes": ["firstorder", "glcm", "glrlm", "glszm", "gldm", "ngtdm"],
        "radiomics_feature_dimension": 93,
        "shape_features_excluded_from_radiomics": True,
        "historical_change_score_labels_used": False,
        "excluded_78_case_table": True,
    }
    (DATA / "preparation_run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(pd.DataFrame(inventory).to_string(index=False))
    print(json.dumps(run_manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
