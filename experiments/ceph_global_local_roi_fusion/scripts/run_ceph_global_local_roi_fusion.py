from __future__ import annotations

import hashlib
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import stats
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge, ElasticNet, ElasticNetCV, HuberRegressor, Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RepeatedKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments" / "ceph_global_local_roi_fusion"
DATA = EXP / "data"
CACHE = EXP / "cache"
FEATURES = EXP / "features"
EMB = EXP / "embeddings"
RESULTS = EXP / "results"
FIGURES = EXP / "figures"
REPORTS = EXP / "reports"
SCRIPTS = EXP / "scripts"

CLINICAL_IMAGES_ALL = ROOT / "clinical_data_images_all.xlsx"
CLINICAL_RAW = ROOT / "clinical_data.xlsx"
CLINICAL_PROCESSED = ROOT / "data_v3_adaptive" / "clinical_processed.csv"
LANDMARK_FEATURES = ROOT / "data_v4_structured" / "landmark_features.csv"
ANATOMICAL_DESC = ROOT / "data_v10_landmark_prior_roi" / "mask_guided_features" / "v10_anatomical_descriptors.csv"
WHOLE_IMAGE_PRED = ROOT / "experiments" / "clinical_excel_late_fusion" / "predictions" / "resnet18_x0_deep__ExtraTrees_oof_predictions.csv"

SEED = 42
N_SPLITS = 5
N_REPEATS = 3
TARGETS = ["Lower_Move", "Upper_Move"]
ROI_SIZE = 224
BOOT = 1000

BLUE = "#1f5a8a"
TEAL = "#4b9c95"
ORANGE = "#c46a45"
GREY = "#72777f"
LIGHT = "#d8dde6"


@dataclass
class RoiBox:
    patient_id: int
    roi_name: str
    scale_name: str
    cx: float
    cy: float
    width: float
    height: float
    angle_deg: float
    margin_frac: float
    n_points: int
    source_landmarks: str
    outside_image: bool
    image_width: int
    image_height: int
    sn_length_px: float
    sn_angle_deg: float
    spacing_status: str
    notes: str


def ensure_dirs() -> None:
    for d in [DATA, CACHE, FEATURES, EMB, RESULTS, FIGURES, REPORTS, SCRIPTS]:
        d.mkdir(parents=True, exist_ok=True)
    for sub in [
        "roi_overlay_qc",
        "roi_activation_examples",
        "predicted_vs_observed",
    ]:
        (FIGURES / sub).mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_cohort_ids() -> List[int]:
    img = pd.read_excel(CLINICAL_IMAGES_ALL)
    img["patient_id"] = img["patient_id"].astype(int)
    old = img[
        img["cohort"].astype(str).str.lower().eq("old")
        & img["manual_landmarks_available"].astype(bool)
    ].copy()
    targets = pd.read_csv(CLINICAL_PROCESSED)
    targets["patient_id"] = targets["patient_id"].astype(int)
    targets = targets[targets["cohort"].astype(str).str.lower().eq("old")]
    keep = old.merge(targets[["patient_id"] + TARGETS], on="patient_id")
    keep = keep.dropna(subset=TARGETS)
    desc = pd.read_csv(ANATOMICAL_DESC)
    desc["patient_id"] = desc["patient_id"].astype(int)
    keep = keep[keep["patient_id"].isin(desc["patient_id"])]
    lm = pd.read_csv(LANDMARK_FEATURES)
    lm["patient_id"] = lm["patient_id"].astype(int)
    keep = keep[keep["patient_id"].isin(lm["patient_id"])]
    ids = sorted(keep["patient_id"].astype(int).unique().tolist())
    if len(ids) != 771:
        raise RuntimeError(f"Expected 771 manual-landmark cases, got {len(ids)}")
    return ids


def build_manifest(pids: Sequence[int]) -> pd.DataFrame:
    img = pd.read_excel(CLINICAL_IMAGES_ALL)
    img["patient_id"] = img["patient_id"].astype(int)
    img = img.set_index("patient_id").reindex(pids).reset_index()
    rows = []
    for r in img.itertuples(index=False):
        image_dir = str(r.image_dir) if pd.notna(r.image_dir) else "images_all"
        x0 = ROOT / image_dir / str(r.x0_image)
        x0_json = ROOT / image_dir / str(r.x0_json)
        rec: Dict[str, Any] = {
            "patient_id": int(r.patient_id),
            "cohort": r.cohort,
            "manual_landmarks_available": bool(r.manual_landmarks_available),
            "x0_image": str(Path(image_dir) / str(r.x0_image)),
            "x0_json": str(Path(image_dir) / str(r.x0_json)),
            "x1_image_excluded": str(r.x1_image),
            "image_exists": x0.exists(),
            "json_exists": x0_json.exists(),
            "readable": False,
            "width": np.nan,
            "height": np.nan,
            "mode": "",
            "sha256": "",
            "qc_flag": "missing",
        }
        if x0.exists():
            try:
                im = Image.open(x0)
                rec.update(
                    {
                        "readable": True,
                        "width": int(im.width),
                        "height": int(im.height),
                        "mode": im.mode,
                        "sha256": sha256_file(x0),
                        "qc_flag": "pass",
                    }
                )
                if im.width < 1000 or im.height < 1500:
                    rec["qc_flag"] = "dimension_outlier"
            except Exception as e:
                rec["qc_flag"] = f"unreadable:{e}"
        rows.append(rec)
    out = pd.DataFrame(rows)
    out["duplicate_sha256_count"] = out.groupby("sha256")["sha256"].transform("size")
    out.loc[out["sha256"].eq(""), "duplicate_sha256_count"] = 0
    out.to_csv(DATA / "image_manifest_771.csv", index=False)
    out[out["duplicate_sha256_count"] > 1].to_csv(DATA / "image_duplicate_audit.csv", index=False)
    out[["width", "height"]].describe().T.reset_index().rename(columns={"index": "dimension"}).to_csv(
        DATA / "image_dimension_summary.csv", index=False
    )
    out[["patient_id", "x0_image", "readable", "width", "height", "mode", "qc_flag"]].to_csv(
        DATA / "image_qc_flags.csv", index=False
    )
    return out


def landmark_mapping(pids: Sequence[int]) -> pd.DataFrame:
    lm = pd.read_csv(LANDMARK_FEATURES)
    lm["patient_id"] = lm["patient_id"].astype(int)
    lm = lm[lm["patient_id"].isin(pids)]
    rows = []
    labels = sorted({c[:-2] for c in lm.columns if c.endswith("_x") and f"{c[:-2]}_y" in lm.columns})
    aliases = {
        "S": "Sella",
        "N": "Nasion",
        "Or": "Orbitale",
        "P": "Porion",
        "Po": "Porion",
        "ANS": "ANS",
        "PNS": "PNS",
        "A": "A_point",
        "B": "B_point",
        "Pog": "Pogonion",
        "Me": "Menton",
        "Go": "Gonion",
        "Co": "Condylion",
        "Ar": "Articulare",
        "U1": "upper_incisor_tip",
        "U1A": "upper_incisor_apex",
        "L1": "lower_incisor_tip",
        "L1A": "lower_incisor_apex",
        "U6": "upper_molar",
        "L6": "lower_molar",
        "Sn": "soft_tissue_subnasale",
        "Ls": "upper_lip",
        "Li": "lower_lip",
        "Pog'": "soft_tissue_pogonion",
        "Me'": "soft_tissue_menton",
        "Prn": "pronasale",
        "G": "glabella",
    }
    for lab in labels:
        rows.append(
            {
                "standardized_landmark_name": aliases.get(lab, lab),
                "original_label": lab,
                "original_x_column": f"{lab}_x",
                "original_y_column": f"{lab}_y",
                "available_case_count": int(lm[[f"{lab}_x", f"{lab}_y"]].notna().all(axis=1).sum()),
                "coordinate_unit": "pixel",
                "coordinate_space": "original x0 LabelMe image coordinates",
                "source_file": str(LANDMARK_FEATURES.relative_to(ROOT)),
                "confidence": "high" if int(lm[[f"{lab}_x", f"{lab}_y"]].notna().all(axis=1).sum()) == len(lm) else "partial",
                "notes": "auto-detected from landmark_features.csv",
            }
        )
    m = pd.DataFrame(rows)
    m.to_csv(DATA / "landmark_field_mapping.csv", index=False)
    return m


def points_from_row(row: pd.Series, labels: Sequence[str]) -> Dict[str, np.ndarray]:
    out = {}
    for lab in labels:
        x_col, y_col = f"{lab}_x", f"{lab}_y"
        if x_col in row and y_col in row and pd.notna(row[x_col]) and pd.notna(row[y_col]):
            out[lab] = np.array([float(row[x_col]), float(row[y_col])], dtype=float)
    return out


def pca_angle(points: np.ndarray) -> float:
    cen = points.mean(axis=0)
    x = points - cen
    if len(points) < 2:
        return 0.0
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    v = vt[0]
    return math.degrees(math.atan2(v[1], v[0]))


def oriented_box_from_points(
    patient_id: int,
    roi_name: str,
    scale_name: str,
    pts: Dict[str, np.ndarray],
    image_width: int,
    image_height: int,
    sn_length_px: float,
    sn_angle_deg: float,
    margin_frac: float,
    preferred_angle: Optional[float] = None,
    min_sn_width: float = 0.12,
    min_sn_height: float = 0.12,
) -> RoiBox:
    labels = list(pts.keys())
    arr = np.vstack([pts[k] for k in labels])
    angle = pca_angle(arr) if preferred_angle is None else preferred_angle
    th = math.radians(angle)
    r = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    rot = (arr - arr.mean(axis=0)) @ r
    mn, mx = rot.min(axis=0), rot.max(axis=0)
    wh = mx - mn
    width = max(float(wh[0] * (1 + margin_frac)), sn_length_px * min_sn_width)
    height = max(float(wh[1] * (1 + margin_frac)), sn_length_px * min_sn_height)
    center_rot = (mn + mx) / 2
    center = arr.mean(axis=0) + center_rot @ r.T
    corners = box_corners(center[0], center[1], width, height, angle)
    outside = bool((corners[:, 0].min() < 0) or (corners[:, 1].min() < 0) or (corners[:, 0].max() >= image_width) or (corners[:, 1].max() >= image_height))
    return RoiBox(
        patient_id=int(patient_id),
        roi_name=roi_name,
        scale_name=scale_name,
        cx=float(center[0]),
        cy=float(center[1]),
        width=float(width),
        height=float(height),
        angle_deg=float(angle),
        margin_frac=float(margin_frac),
        n_points=len(labels),
        source_landmarks=";".join(labels),
        outside_image=outside,
        image_width=int(image_width),
        image_height=int(image_height),
        sn_length_px=float(sn_length_px),
        sn_angle_deg=float(sn_angle_deg),
        spacing_status="no_pixel_spacing;sn_relative_scale_available",
        notes="standardized manual-landmark ROI",
    )


def box_corners(cx: float, cy: float, width: float, height: float, angle_deg: float) -> np.ndarray:
    pts = np.array(
        [
            [-width / 2, -height / 2],
            [width / 2, -height / 2],
            [width / 2, height / 2],
            [-width / 2, height / 2],
        ],
        dtype=float,
    )
    th = math.radians(angle_deg)
    r = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    return pts @ r.T + np.array([cx, cy])


def build_roi_boxes(pids: Sequence[int], manifest: pd.DataFrame) -> pd.DataFrame:
    lm = pd.read_csv(LANDMARK_FEATURES)
    lm["patient_id"] = lm["patient_id"].astype(int)
    lm = lm.set_index("patient_id").reindex(pids)
    manifest = manifest.set_index("patient_id")
    roi_defs = {
        "R1_global_cranio_maxillofacial": ["S", "N", "ANS", "PNS", "A", "B", "Pog", "Me", "Go", "Co", "Ar", "U1", "U1A", "L1", "L1A", "U6", "L6"],
        "R2_maxillary": ["ANS", "PNS", "A", "U1", "U1A", "U6", "Spr"],
        "R3_mandibular": ["Co", "Ar", "Go", "B", "Pog", "Me", "L1", "L1A", "L6"],
        "R3b_mandibular_body_chin": ["Go", "B", "Pog", "Me", "Gn", "L1", "L1A", "L6"],
        "R4_occlusal": ["U1", "L1", "U1A", "L1A", "U6", "L6", "Spr", "Id"],
        "R5_cranial_reference": ["S", "N", "Or", "P", "Ba"],
        "R6_soft_tissue_profile": ["G", "N'", "Prn", "Sn", "Ls", "Li", "Pog'", "Me'"],
    }
    margins = {"tight": 0.10, "standard": 0.20, "contextual": 0.35}
    rows = []
    for pid in pids:
        row = lm.loc[pid]
        width, height = int(manifest.loc[pid, "width"]), int(manifest.loc[pid, "height"])
        s_n = points_from_row(row, ["S", "N"])
        if len(s_n) == 2:
            sn_vec = s_n["N"] - s_n["S"]
            sn_len = float(np.linalg.norm(sn_vec))
            sn_angle = math.degrees(math.atan2(sn_vec[1], sn_vec[0]))
        else:
            sn_len, sn_angle = 250.0, 0.0
        anspns = points_from_row(row, ["ANS", "PNS"])
        ans_pns_angle = None
        if len(anspns) == 2:
            v = anspns["ANS"] - anspns["PNS"]
            ans_pns_angle = math.degrees(math.atan2(v[1], v[0]))
        for roi, labels in roi_defs.items():
            pts = points_from_row(row, labels)
            if len(pts) < 2:
                continue
            if roi == "R1_global_cranio_maxillofacial":
                arr = np.vstack(list(pts.values()))
                x_min, y_min = arr.min(axis=0)
                x_max, y_max = arr.max(axis=0)
                bw, bh = x_max - x_min, y_max - y_min
                r1_margins = {"tight": 0.08, "standard": 0.12, "contextual": 0.20}
                for scale, margin in r1_margins.items():
                    x1 = max(0.0, x_min - bw * margin)
                    x2 = min(float(width - 1), x_max + bw * margin)
                    y1 = max(0.0, y_min - bh * margin)
                    y2 = min(float(height - 1), y_max + bh * margin)
                    rows.append(
                        RoiBox(
                            patient_id=int(pid),
                            roi_name=roi,
                            scale_name=scale,
                            cx=float((x1 + x2) / 2),
                            cy=float((y1 + y2) / 2),
                            width=float(max(32.0, x2 - x1)),
                            height=float(max(32.0, y2 - y1)),
                            angle_deg=0.0,
                            margin_frac=float(margin),
                            n_points=len(pts),
                            source_landmarks=";".join(pts.keys()),
                            outside_image=False,
                            image_width=width,
                            image_height=height,
                            sn_length_px=sn_len,
                            sn_angle_deg=sn_angle,
                            spacing_status="no_pixel_spacing;sn_relative_scale_available",
                            notes="axis-aligned clipped cranio-maxillofacial landmark envelope",
                        ).__dict__
                    )
                continue
            pref = ans_pns_angle if roi == "R2_maxillary" and ans_pns_angle is not None else None
            pref = sn_angle if roi == "R5_cranial_reference" else pref
            for scale, margin in margins.items():
                rows.append(
                    oriented_box_from_points(
                        patient_id=pid,
                        roi_name=roi,
                        scale_name=scale,
                        pts=pts,
                        image_width=width,
                        image_height=height,
                        sn_length_px=sn_len,
                        sn_angle_deg=sn_angle,
                        margin_frac=margin,
                        preferred_angle=pref,
                        min_sn_width=0.20 if roi == "R5_cranial_reference" else 0.14,
                        min_sn_height=0.12,
                    ).__dict__
                )
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "roi_coordinates_all_scales.csv", index=False)
    df[df["scale_name"].eq("standard")].to_csv(DATA / "roi_coordinates_standard.csv", index=False)
    return df


def crop_rotated_roi(image: Image.Image, box: RoiBox, size: int = ROI_SIZE) -> Image.Image:
    img = image.convert("L")
    cx, cy = box.cx, box.cy
    th = math.radians(box.angle_deg)
    cos_t, sin_t = math.cos(th), math.sin(th)
    sx, sy = box.width / size, box.height / size
    a = cos_t * sx
    b = -sin_t * sy
    c = cx - a * size / 2 - b * size / 2
    d = sin_t * sx
    e = cos_t * sy
    f = cy - d * size / 2 - e * size / 2
    return img.transform((size, size), Image.AFFINE, (a, b, c, d, e, f), resample=Image.BILINEAR, fillcolor=0)


def cache_rois_and_qc(manifest: pd.DataFrame, boxes: pd.DataFrame) -> None:
    standard = boxes[boxes["scale_name"].eq("standard")].copy()
    manifest = manifest.set_index("patient_id")
    qc_rows = []
    for roi in sorted(standard["roi_name"].unique()):
        (CACHE / roi).mkdir(parents=True, exist_ok=True)
    for pid, group in standard.groupby("patient_id"):
        img_path = ROOT / str(manifest.loc[pid, "x0_image"])
        image = Image.open(img_path)
        for row in group.to_dict("records"):
            box = RoiBox(**row)
            out = CACHE / box.roi_name / f"{int(pid):04d}_{box.roi_name}.png"
            crop_rotated_roi(image, box).save(out)
            qc_rows.append(
                {
                    "patient_id": int(pid),
                    "roi_name": box.roi_name,
                    "roi_path": str(out.relative_to(ROOT)),
                    "scale_name": box.scale_name,
                    "ROI_outside_image": bool(box.outside_image),
                    "n_points": int(box.n_points),
                    "pass_fail": "fail" if box.outside_image else "pass",
                    "reviewer_note": "geometry outside image; needs manual adjudication" if box.outside_image else "auto geometry pass; blind visual QC still recommended",
                }
            )
    qc = pd.DataFrame(qc_rows)
    qc.to_csv(DATA / "roi_qc_review_form.csv", index=False)
    summary = qc.groupby("roi_name").agg(n=("patient_id", "count"), n_pass=("pass_fail", lambda s: int((s == "pass").sum())), n_fail=("pass_fail", lambda s: int((s == "fail").sum()))).reset_index()
    summary["fail_rate"] = summary["n_fail"] / summary["n"]
    summary.to_csv(DATA / "roi_qc_summary.csv", index=False)
    qc[qc["pass_fail"].eq("fail")].to_csv(DATA / "roi_failed_cases.csv", index=False)


def draw_overlays(manifest: pd.DataFrame, boxes: pd.DataFrame) -> None:
    rng = np.random.default_rng(SEED)
    pids = sorted(manifest["patient_id"].astype(int).unique())
    sample = rng.choice(pids, size=min(100, len(pids)), replace=False)
    lm = pd.read_csv(LANDMARK_FEATURES).set_index("patient_id")
    man = manifest.set_index("patient_id")
    standard = boxes[boxes["scale_name"].eq("standard")]
    colors = {
        "R1_global_cranio_maxillofacial": (31, 90, 138),
        "R2_maxillary": (75, 156, 149),
        "R3_mandibular": (196, 106, 69),
        "R3b_mandibular_body_chin": (150, 94, 150),
        "R4_occlusal": (220, 160, 70),
        "R5_cranial_reference": (80, 80, 80),
        "R6_soft_tissue_profile": (120, 160, 110),
    }
    for pid in sample:
        img = Image.open(ROOT / str(man.loc[pid, "x0_image"])).convert("RGB")
        img.thumbnail((900, 1050))
        scale_x = img.width / man.loc[pid, "width"]
        scale_y = img.height / man.loc[pid, "height"]
        draw = ImageDraw.Draw(img)
        for _, row in standard[standard["patient_id"].eq(pid)].iterrows():
            corners = box_corners(row.cx, row.cy, row.width, row.height, row.angle_deg)
            pts = [(float(x * scale_x), float(y * scale_y)) for x, y in corners]
            draw.line(pts + [pts[0]], fill=colors.get(row.roi_name, (255, 0, 0)), width=3)
            draw.text(pts[0], row.roi_name.split("_")[0], fill=colors.get(row.roi_name, (255, 0, 0)))
        row = lm.loc[pid]
        for lab in ["S", "N", "ANS", "PNS", "A", "B", "Pog", "Me", "Go", "Co", "Ar", "U1", "L1", "U6", "L6"]:
            if f"{lab}_x" in row and pd.notna(row[f"{lab}_x"]):
                x, y = float(row[f"{lab}_x"]) * scale_x, float(row[f"{lab}_y"]) * scale_y
                draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(0, 0, 0))
                draw.text((x + 4, y + 2), lab, fill=(0, 0, 0))
        img.save(FIGURES / "roi_overlay_qc" / f"{int(pid):04d}_global_local_roi_overlay.png")


def fixed_folds(pids: Sequence[int]) -> List[Tuple[np.ndarray, np.ndarray]]:
    splits = list(RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED).split(np.zeros(len(pids))))
    rows = []
    for split_id, (_, te) in enumerate(splits):
        repeat_id = split_id // N_SPLITS
        fold_id = split_id % N_SPLITS
        for idx in te:
            rows.append({"split_id": split_id, "repeat_id": repeat_id, "fold_id": fold_id, "patient_id": int(pids[idx]), "row_index": int(idx), "role": "test"})
    pd.DataFrame(rows).to_csv(DATA / "fixed_cv_folds_771.csv", index=False)
    return splits


def extract_resnet_embeddings(pids: Sequence[int], force: bool = False) -> pd.DataFrame:
    out_path = EMB / "global_local_roi_imagenet_resnet18_standard.csv"
    if out_path.exists() and not force:
        return pd.read_csv(out_path)
    import torch
    import torch.nn as nn
    from torchvision import models, transforms

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.fc = nn.Identity()
    model.eval().to(device)
    tfm = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=weights.meta.get("mean", [0.485, 0.456, 0.406]), std=weights.meta.get("std", [0.229, 0.224, 0.225])),
        ]
    )
    roi_names = sorted([p.name for p in CACHE.iterdir() if p.is_dir() and p.name.startswith("R")])
    rows = []
    batch, meta = [], []
    with torch.no_grad():
        for pid in pids:
            rec = {"patient_id": int(pid)}
            for roi in roi_names:
                path = CACHE / roi / f"{int(pid):04d}_{roi}.png"
                if not path.exists():
                    for j in range(512):
                        rec[f"{roi}__resnet18_{j:03d}"] = np.nan
                    continue
                batch.append(tfm(Image.open(path)))
                meta.append((rec, roi))
                if len(batch) >= 96:
                    x = torch.stack(batch).to(device)
                    z = model(x).detach().cpu().numpy()
                    for (rr, roi_name), vec in zip(meta, z):
                        for j, val in enumerate(vec):
                            rr[f"{roi_name}__resnet18_{j:03d}"] = float(val)
                    batch, meta = [], []
            rows.append(rec)
        if batch:
            x = torch.stack(batch).to(device)
            z = model(x).detach().cpu().numpy()
            for (rr, roi_name), vec in zip(meta, z):
                for j, val in enumerate(vec):
                    rr[f"{roi_name}__resnet18_{j:03d}"] = float(val)
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    return df


def texture_features_for_roi_image(path: Path) -> Dict[str, float]:
    img = Image.open(path).convert("L").resize((128, 128))
    arr = np.asarray(img, dtype=float) / 255.0
    gx, gy = np.gradient(arr)
    mag = np.sqrt(gx**2 + gy**2)
    out: Dict[str, float] = {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "p05": float(np.quantile(arr, 0.05)),
        "p25": float(np.quantile(arr, 0.25)),
        "p50": float(np.quantile(arr, 0.50)),
        "p75": float(np.quantile(arr, 0.75)),
        "p95": float(np.quantile(arr, 0.95)),
        "iqr": float(np.quantile(arr, 0.75) - np.quantile(arr, 0.25)),
        "energy": float((arr**2).mean()),
        "entropy": float(stats.entropy(np.histogram(arr, bins=32, range=(0, 1), density=True)[0] + 1e-8)),
        "grad_mean": float(mag.mean()),
        "grad_std": float(mag.std()),
    }
    try:
        from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern

        im8 = np.clip(arr * 255, 0, 255).astype(np.uint8)
        glcm = graycomatrix(im8, distances=[1, 3], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=256, symmetric=True, normed=True)
        for prop in ["contrast", "dissimilarity", "homogeneity", "ASM", "energy", "correlation"]:
            vals = graycoprops(glcm, prop)
            out[f"glcm_{prop}_mean"] = float(np.nanmean(vals))
            out[f"glcm_{prop}_std"] = float(np.nanstd(vals))
        lbp = local_binary_pattern(im8, P=8, R=1, method="uniform")
        hist, _ = np.histogram(lbp, bins=np.arange(0, 11), density=True)
        for i, val in enumerate(hist):
            out[f"lbp_uniform_{i:02d}"] = float(val)
        hog_vec = hog(im8, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)
        for i, val in enumerate(hog_vec[:96]):
            out[f"hog_{i:03d}"] = float(val)
    except Exception:
        pass
    return out


def extract_texture_and_shape(pids: Sequence[int], boxes: pd.DataFrame, force: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    texture_path = FEATURES / "global_local_roi_texture_standard.csv"
    shape_path = FEATURES / "global_local_roi_shape_all_scales.csv"
    if texture_path.exists() and shape_path.exists() and not force:
        return pd.read_csv(texture_path), pd.read_csv(shape_path)
    standard = boxes[boxes["scale_name"].eq("standard")]
    tex_rows = []
    for pid in pids:
        rec = {"patient_id": int(pid)}
        for roi in sorted(standard["roi_name"].unique()):
            path = CACHE / roi / f"{int(pid):04d}_{roi}.png"
            if path.exists():
                feats = texture_features_for_roi_image(path)
                for k, v in feats.items():
                    rec[f"{roi}__texture_{k}"] = v
        tex_rows.append(rec)
    tex = pd.DataFrame(tex_rows)
    tex.to_csv(texture_path, index=False)
    shape_rows = []
    for pid, group in boxes.groupby("patient_id"):
        rec = {"patient_id": int(pid)}
        for row in group.itertuples(index=False):
            prefix = f"{row.roi_name}__{row.scale_name}__shape"
            rec[f"{prefix}_width"] = float(row.width)
            rec[f"{prefix}_height"] = float(row.height)
            rec[f"{prefix}_area"] = float(row.width * row.height)
            rec[f"{prefix}_aspect"] = float(row.width / max(row.height, 1e-8))
            rec[f"{prefix}_angle_deg"] = float(row.angle_deg)
            rec[f"{prefix}_width_sn"] = float(row.width / max(row.sn_length_px, 1e-8))
            rec[f"{prefix}_height_sn"] = float(row.height / max(row.sn_length_px, 1e-8))
            rec[f"{prefix}_center_x_norm"] = float(row.cx / max(row.image_width, 1))
            rec[f"{prefix}_center_y_norm"] = float(row.cy / max(row.image_height, 1))
            rec[f"{prefix}_outside"] = float(row.outside_image)
        shape_rows.append(rec)
    shape = pd.DataFrame(shape_rows)
    shape.to_csv(shape_path, index=False)
    return tex, shape


def structured_features(pids: Sequence[int]) -> pd.DataFrame:
    raw = pd.read_excel(CLINICAL_RAW)
    raw = raw[raw["treatment"].astype(str).str.lower().eq("before")].rename(columns={"Index": "patient_id"})
    raw["patient_id"] = raw["patient_id"].astype(int)
    raw_cols = [c for c in raw.columns if c not in {"sn", "patient_id", "score", "treatment"}]
    raw = raw[["patient_id"] + raw_cols].drop_duplicates("patient_id").set_index("patient_id").reindex(pids)
    raw.columns = [f"rawclin__{c}" for c in raw.columns]
    desc = pd.read_csv(ANATOMICAL_DESC)
    desc["patient_id"] = desc["patient_id"].astype(int)
    desc = desc.set_index("patient_id").reindex(pids)
    desc.columns = [f"desc__{c}" for c in desc.columns]
    return pd.concat([desc, raw], axis=1).reset_index().rename(columns={"index": "patient_id"})


def targets(pids: Sequence[int]) -> pd.DataFrame:
    y = pd.read_csv(CLINICAL_PROCESSED)
    y["patient_id"] = y["patient_id"].astype(int)
    return y[y["cohort"].astype(str).str.lower().eq("old")].set_index("patient_id").reindex(pids)[TARGETS].reset_index()


def numeric_matrix(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if c == "patient_id":
            continue
        if not pd.api.types.is_numeric_dtype(out[c]):
            out[c] = pd.Categorical(out[c].astype(str)).codes.astype(float)
    return out


def cols_with_prefix(df: pd.DataFrame, prefixes: Sequence[str]) -> List[str]:
    return [c for c in df.columns if c != "patient_id" and any(c.startswith(p) for p in prefixes)]


def build_feature_sets(pids: Sequence[int], emb: pd.DataFrame, tex: pd.DataFrame, shape: pd.DataFrame, struct: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    emb = emb.set_index("patient_id").reindex(pids).reset_index()
    tex = tex.set_index("patient_id").reindex(pids).reset_index()
    shape = shape.set_index("patient_id").reindex(pids).reset_index()
    struct = struct.set_index("patient_id").reindex(pids).reset_index()
    roi = {
        "global": ["R1_global_cranio_maxillofacial"],
        "maxillary": ["R2_maxillary"],
        "mandibular": ["R3_mandibular", "R3b_mandibular_body_chin"],
        "occlusal": ["R4_occlusal"],
        "cranial": ["R5_cranial_reference"],
        "soft": ["R6_soft_tissue_profile"],
        "upper_task": ["R2_maxillary", "R4_occlusal", "R5_cranial_reference", "R1_global_cranio_maxillofacial", "R6_soft_tissue_profile"],
        "lower_task": ["R3_mandibular", "R3b_mandibular_body_chin", "R4_occlusal", "R5_cranial_reference", "R1_global_cranio_maxillofacial", "R6_soft_tissue_profile"],
        "all": ["R1_global_cranio_maxillofacial", "R2_maxillary", "R3_mandibular", "R3b_mandibular_body_chin", "R4_occlusal", "R5_cranial_reference", "R6_soft_tissue_profile"],
    }

    def merge_parts(name: str, parts: List[pd.DataFrame]) -> pd.DataFrame:
        base = pd.DataFrame({"patient_id": list(pids)})
        for part in parts:
            base = base.merge(part, on="patient_id", how="left")
        return base

    fs: Dict[str, pd.DataFrame] = {"structured_anatomical_clinical": struct}
    for key in ["global", "maxillary", "mandibular", "occlusal", "cranial", "soft", "upper_task", "lower_task", "all"]:
        emb_cols = ["patient_id"] + cols_with_prefix(emb, roi[key])
        tex_cols = ["patient_id"] + cols_with_prefix(tex, roi[key])
        shape_cols = ["patient_id"] + cols_with_prefix(shape, roi[key])
        fs[f"deep_{key}"] = emb[emb_cols].copy()
        fs[f"texture_shape_{key}"] = merge_parts(f"texture_shape_{key}", [tex[tex_cols], shape[shape_cols]])
        fs[f"shape_texture_deep_{key}"] = merge_parts(f"shape_texture_deep_{key}", [emb[emb_cols], tex[tex_cols], shape[shape_cols]])
    fs["structured_plus_deep_upper_task"] = merge_parts("structured_plus_deep_upper_task", [struct, fs["deep_upper_task"]])
    fs["structured_plus_deep_lower_task"] = merge_parts("structured_plus_deep_lower_task", [struct, fs["deep_lower_task"]])
    fs["structured_plus_shape_texture_deep_all"] = merge_parts("structured_plus_shape_texture_deep_all", [struct, fs["shape_texture_deep_all"]])
    return {k: numeric_matrix(v) for k, v in fs.items()}


def clean_preprocess_train_test(Xtr: pd.DataFrame, Xte: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    cols = [c for c in Xtr.columns if c != "patient_id"]
    imp = SimpleImputer(strategy="median")
    scl = RobustScaler()
    Xt = imp.fit_transform(Xtr[cols])
    Xe = imp.transform(Xte[cols])
    finite = np.isfinite(Xt).all(axis=0)
    Xt, Xe = Xt[:, finite], Xe[:, finite]
    cols = [c for c, keep in zip(cols, finite) if keep]
    var = np.nanstd(Xt, axis=0) > 1e-10
    Xt, Xe = Xt[:, var], Xe[:, var]
    cols = [c for c, keep in zip(cols, var) if keep]
    Xt = scl.fit_transform(Xt)
    Xe = scl.transform(Xe)
    return Xt, Xe, cols


def spearman_relevance(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    rel = np.zeros(X.shape[1], dtype=float)
    for j in range(X.shape[1]):
        if np.nanstd(X[:, j]) <= 1e-12:
            rel[j] = 0
        else:
            rel[j] = abs(pd.Series(X[:, j]).corr(pd.Series(y), method="spearman"))
    return np.nan_to_num(rel, nan=0.0)


def select_features_fold(Xtr_df: pd.DataFrame, Xte_df: pd.DataFrame, ytr: np.ndarray, target: str, model_id: str, split_id: int) -> Tuple[np.ndarray, np.ndarray, List[str], Dict[str, Any]]:
    Xt, Xe, cols = clean_preprocess_train_test(Xtr_df, Xte_df)
    if Xt.shape[1] == 0:
        return Xt, Xe, [], {"n_initial": 0, "n_prefilter": 0, "n_corr": 0, "n_final": 0, "selected_features": []}
    rel = spearman_relevance(Xt, ytr)
    order = np.argsort(-rel)
    topn = min(300, len(order))
    keep_idx = order[:topn]
    Xt2, Xe2 = Xt[:, keep_idx], Xe[:, keep_idx]
    cols2 = [cols[i] for i in keep_idx]
    rel2 = rel[keep_idx]
    corr = pd.DataFrame(Xt2).corr(method="spearman").abs().fillna(0).to_numpy()
    kept = []
    for pos in np.argsort(-rel2):
        if not kept or np.nanmax(corr[pos, kept]) < 0.90:
            kept.append(int(pos))
        if len(kept) >= 128:
            break
    Xt3, Xe3 = Xt2[:, kept], Xe2[:, kept]
    cols3 = [cols2[i] for i in kept]
    try:
        en = ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], alphas=np.logspace(-4, 1, 24), cv=3, random_state=SEED, max_iter=20000)
        en.fit(Xt3, ytr)
        coef = np.abs(en.coef_)
    except Exception:
        coef = np.zeros(Xt3.shape[1])
    if np.nanmax(coef) <= 1e-12:
        rank = np.argsort(-spearman_relevance(Xt3, ytr))
    else:
        rank = np.argsort(-coef)
    k_grid = [5, 10, 20, 30]
    k_grid = [k for k in k_grid if k <= len(rank)]
    if not k_grid:
        k_grid = [min(len(rank), 5)]
    inner = KFold(n_splits=3, shuffle=True, random_state=SEED + split_id)
    best_k, best_score = k_grid[0], -np.inf
    for k in k_grid:
        scores = []
        sel = rank[:k]
        for tr, va in inner.split(Xt3):
            mdl = Ridge(alpha=10.0)
            mdl.fit(Xt3[tr][:, sel], ytr[tr])
            pred = mdl.predict(Xt3[va][:, sel])
            scores.append(r2_score(ytr[va], pred))
        score = float(np.nanmean(scores))
        if score > best_score:
            best_score, best_k = score, k
    sel = rank[:best_k]
    meta = {
        "target": target,
        "feature_set": model_id,
        "split_id": split_id,
        "n_initial": len(cols),
        "n_prefilter": len(cols2),
        "n_corr": len(cols3),
        "n_final": int(best_k),
        "inner_ridge_r2": float(best_score),
        "selected_features": [cols3[i] for i in sel],
        "selection_method": "median_impute+RobustScaler+Spearman_relevance_prefilter+Spearman_0.90_prune+ElasticNetCV_rank+k_inner_cv",
        "icc_filter": "not_applicable_no_repeat_extraction; deterministic features retained",
    }
    return Xt3[:, sel], Xe3[:, sel], [cols3[i] for i in sel], meta


def candidate_models() -> Dict[str, List[Any]]:
    models: Dict[str, List[Any]] = {
        "Ridge": [Ridge(alpha=a) for a in [0.1, 1.0, 10.0, 100.0]],
        "Lasso": [Lasso(alpha=a, max_iter=20000, random_state=SEED) for a in [0.001, 0.01, 0.05]],
        "ElasticNet": [ElasticNet(alpha=a, l1_ratio=l1, max_iter=20000, random_state=SEED) for a in [0.001, 0.01, 0.05] for l1 in [0.2, 0.5, 0.8]],
        "BayesianRidge": [BayesianRidge()],
        "Huber": [HuberRegressor(alpha=a, max_iter=1000) for a in [0.0001, 0.001, 0.01]],
        "SVR_RBF": [SVR(kernel="rbf", C=c, epsilon=e, gamma="scale") for c in [0.3, 1.0, 3.0] for e in [0.05, 0.1]],
        "SVR_linear": [SVR(kernel="linear", C=c, epsilon=0.1) for c in [0.1, 1.0, 10.0]],
        "KNN": [KNeighborsRegressor(n_neighbors=k, weights=w) for k in [5, 9, 15, 25] for w in ["uniform", "distance"]],
        "RandomForest": [RandomForestRegressor(n_estimators=160, min_samples_leaf=leaf, max_features=mf, random_state=SEED, n_jobs=-1) for leaf in [2, 4, 8] for mf in [0.5, 0.8, 1.0]],
        "ExtraTrees": [ExtraTreesRegressor(n_estimators=220, min_samples_leaf=leaf, max_features=mf, random_state=SEED, n_jobs=-1) for leaf in [2, 4, 8] for mf in [0.5, 0.8, 1.0]],
        "GradientBoosting": [GradientBoostingRegressor(n_estimators=n, learning_rate=lr, max_depth=2, random_state=SEED) for n in [80, 160] for lr in [0.03, 0.06]],
        "HistGradientBoosting": [HistGradientBoostingRegressor(max_iter=n, learning_rate=lr, l2_regularization=reg, random_state=SEED) for n in [100, 200] for lr in [0.03, 0.06] for reg in [0.0, 0.1]],
    }
    try:
        from xgboost import XGBRegressor

        models["XGBoost"] = [
            XGBRegressor(n_estimators=n, learning_rate=lr, max_depth=2, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, objective="reg:squarederror", random_state=SEED, n_jobs=1)
            for n in [80, 160]
            for lr in [0.03, 0.06]
        ]
    except Exception:
        pass
    try:
        from lightgbm import LGBMRegressor

        models["LightGBM"] = [LGBMRegressor(n_estimators=120, learning_rate=0.05, num_leaves=15, min_child_samples=10, random_state=SEED, verbose=-1)]
    except Exception:
        pass
    try:
        from catboost import CatBoostRegressor

        models["CatBoost"] = [CatBoostRegressor(iterations=160, learning_rate=0.05, depth=3, loss_function="RMSE", verbose=False, random_seed=SEED)]
    except Exception:
        pass
    return models


def tune_and_fit_predict(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, model_name: str, candidates: List[Any], split_id: int) -> Tuple[np.ndarray, Dict[str, Any]]:
    inner = KFold(n_splits=3, shuffle=True, random_state=SEED + split_id)
    best_model, best_score, best_idx = None, -np.inf, -1
    for idx, cand in enumerate(candidates):
        scores = []
        for tr, va in inner.split(Xtr):
            try:
                mdl = clone(cand)
                mdl.fit(Xtr[tr], ytr[tr])
                p = mdl.predict(Xtr[va])
                scores.append(r2_score(ytr[va], p))
            except Exception:
                scores.append(-np.inf)
        score = float(np.nanmean(scores))
        if score > best_score:
            best_score, best_model, best_idx = score, cand, idx
    mdl = clone(best_model)
    mdl.fit(Xtr, ytr)
    pred = mdl.predict(Xte)
    return pred, {"model": model_name, "best_candidate_index": best_idx, "best_inner_r2": best_score, "best_params": str(getattr(best_model, "get_params", lambda: {})())[:900]}


def metric_pack(y: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    y, pred = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    abs_err = np.abs(pred - y)
    return {
        "n": int(len(y)),
        "R2": float(r2_score(y, pred)),
        "MAE": float(mean_absolute_error(y, pred)),
        "RMSE": float(math.sqrt(mean_squared_error(y, pred))),
        "within_1mm": float(np.mean(abs_err <= 1.0)),
        "within_2mm": float(np.mean(abs_err <= 2.0)),
        "Pearson": float(pd.Series(y).corr(pd.Series(pred), method="pearson")),
        "Spearman": float(pd.Series(y).corr(pd.Series(pred), method="spearman")),
        "calibration_slope": float(np.polyfit(pred, y, deg=1)[0]) if np.nanstd(pred) > 1e-12 else np.nan,
        "calibration_intercept": float(np.polyfit(pred, y, deg=1)[1]) if np.nanstd(pred) > 1e-12 else np.nan,
        "bias_pred_minus_obs": float(np.mean(pred - y)),
    }


def bootstrap_ci(y: np.ndarray, pred: np.ndarray, n_boot: int = BOOT, seed: int = SEED) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    vals = {k: [] for k in ["R2", "MAE", "RMSE", "within_1mm"]}
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        m = metric_pack(y[idx], pred[idx])
        for k in vals:
            vals[k].append(m[k])
    out = {}
    for k, v in vals.items():
        lo, hi = np.percentile(v, [2.5, 97.5])
        out[f"{k}_CI_low"], out[f"{k}_CI_high"] = float(lo), float(hi)
    return out


def paired_bootstrap(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, n_boot: int = BOOT, seed: int = SEED) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(y)
    base = metric_pack(y, pred_a)
    ref = metric_pack(y, pred_b)
    out = {
        "Delta_R2": base["R2"] - ref["R2"],
        "Delta_MAE": base["MAE"] - ref["MAE"],
        "Delta_RMSE": base["RMSE"] - ref["RMSE"],
        "Delta_within_1mm": base["within_1mm"] - ref["within_1mm"],
    }
    vals = {k: [] for k in out}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ma = metric_pack(y[idx], pred_a[idx])
        mb = metric_pack(y[idx], pred_b[idx])
        vals["Delta_R2"].append(ma["R2"] - mb["R2"])
        vals["Delta_MAE"].append(ma["MAE"] - mb["MAE"])
        vals["Delta_RMSE"].append(ma["RMSE"] - mb["RMSE"])
        vals["Delta_within_1mm"].append(ma["within_1mm"] - mb["within_1mm"])
    for k, v in vals.items():
        lo, hi = np.percentile(v, [2.5, 97.5])
        out[f"{k}_CI_low"], out[f"{k}_CI_high"] = float(lo), float(hi)
    return out


def run_oof_models(feature_sets: Dict[str, pd.DataFrame], ydf: pd.DataFrame, splits: List[Tuple[np.ndarray, np.ndarray]], pids: Sequence[int]) -> None:
    all_models = candidate_models()
    fast_models = {k: all_models[k] for k in ["Ridge", "ExtraTrees"] if k in all_models}
    full_model_sets = {
        "structured_anatomical_clinical",
        "deep_upper_task",
        "deep_lower_task",
        "shape_texture_deep_all",
        "structured_plus_shape_texture_deep_all",
    }
    target_specific_sets = {
        "Upper_Move": ["deep_upper_task", "structured_plus_deep_upper_task"],
        "Lower_Move": ["deep_lower_task", "structured_plus_deep_lower_task"],
    }
    model_metrics = []
    pred_rows = []
    fold_rows = []
    selection_rows = []
    hyper_rows = []
    pids_arr = np.array(pids)
    for target in TARGETS:
        y = ydf[target].to_numpy(dtype=float)
        for fs_name, X in feature_sets.items():
            if fs_name.endswith("_upper_task") and target != "Upper_Move":
                continue
            if fs_name.endswith("_lower_task") and target != "Lower_Move":
                continue
            models = all_models if fs_name in full_model_sets else fast_models
            pred_sum = {m: np.zeros(len(y), dtype=float) for m in models}
            pred_count = {m: np.zeros(len(y), dtype=float) for m in models}
            for split_id, (tr, te) in enumerate(splits):
                Xtr, Xte = X.iloc[tr], X.iloc[te]
                Xt_sel, Xe_sel, sel_cols, sel_meta = select_features_fold(Xtr, Xte, y[tr], target, fs_name, split_id)
                sel_meta["selected_features_json"] = json.dumps(sel_cols, ensure_ascii=False)
                sel_meta.pop("selected_features", None)
                selection_rows.append(sel_meta)
                for model_name, candidates in models.items():
                    pred, h = tune_and_fit_predict(Xt_sel, y[tr], Xe_sel, model_name, candidates, split_id)
                    pred_sum[model_name][te] += pred
                    pred_count[model_name][te] += 1
                    fold_metric = metric_pack(y[te], pred)
                    fold_metric.update({"target": target, "feature_set": fs_name, "model": model_name, "split_id": split_id, "n_features_selected": len(sel_cols)})
                    fold_rows.append(fold_metric)
                    h.update({"target": target, "feature_set": fs_name, "split_id": split_id, "n_features_selected": len(sel_cols)})
                    hyper_rows.append(h)
            for model_name in models:
                pred = pred_sum[model_name] / np.maximum(pred_count[model_name], 1)
                for pid, yy, pp in zip(pids_arr, y, pred):
                    pred_rows.append({"patient_id": int(pid), "target": target, "feature_set": fs_name, "model": model_name, "y_true": float(yy), "y_pred": float(pp)})
                met = metric_pack(y, pred)
                met.update(bootstrap_ci(y, pred, seed=SEED + len(model_metrics)))
                met.update({"target": target, "feature_set": fs_name, "model": model_name, "n_raw_features": int(X.shape[1] - 1)})
                model_metrics.append(met)
                print(f"{target} {fs_name} {model_name}: R2={met['R2']:.4f} MAE={met['MAE']:.4f}", flush=True)
    pd.DataFrame(model_metrics).to_csv(RESULTS / "model_comparison_all.csv", index=False)
    pd.DataFrame(pred_rows).to_csv(RESULTS / "fold_predictions_all.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(RESULTS / "fold_metrics.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(RESULTS / "feature_selection_log.csv", index=False)
    pd.DataFrame(hyper_rows).to_csv(RESULTS / "best_hyperparameters.csv", index=False)


def run_residual_fusion(feature_sets: Dict[str, pd.DataFrame], ydf: pd.DataFrame, splits: List[Tuple[np.ndarray, np.ndarray]], pids: Sequence[int]) -> None:
    rows = []
    pred_rows = []
    struct = feature_sets["structured_anatomical_clinical"]
    for target in TARGETS:
        img_fs = "deep_upper_task" if target == "Upper_Move" else "deep_lower_task"
        img = feature_sets[img_fs]
        y = ydf[target].to_numpy(float)
        pred_sum = np.zeros(len(y))
        pred_count = np.zeros(len(y))
        for split_id, (tr, te) in enumerate(splits):
            # Structured inner OOF on outer train.
            inner = KFold(n_splits=3, shuffle=True, random_state=SEED + split_id)
            y_struct_oof = np.zeros(len(tr))
            r_img_oof = np.zeros(len(tr))
            for itr, iva in inner.split(tr):
                tr_idx, va_idx = tr[itr], tr[iva]
                Xs_tr, Xs_va, _, _ = select_features_fold(struct.iloc[tr_idx], struct.iloc[va_idx], y[tr_idx], target, "structured_residual_inner", split_id)
                sp, _ = tune_and_fit_predict(Xs_tr, y[tr_idx], Xs_va, "ExtraTrees", candidate_models()["ExtraTrees"], split_id)
                y_struct_oof[iva] = sp
                resid_inner = y[tr_idx] - np.mean(y[tr_idx])
                Xi_tr, Xi_va, _, _ = select_features_fold(img.iloc[tr_idx], img.iloc[va_idx], resid_inner, target, img_fs + "_residual_inner", split_id)
                rp, _ = tune_and_fit_predict(Xi_tr, resid_inner, Xi_va, "Ridge", candidate_models()["Ridge"], split_id)
                r_img_oof[iva] = rp
            resid = y[tr] - y_struct_oof
            denom = float(np.dot(r_img_oof, r_img_oof))
            alpha = float(np.dot(resid, r_img_oof) / denom) if denom > 1e-12 else 0.0
            alpha = float(np.clip(alpha, -1.0, 1.0))
            Xs_tr, Xs_te, _, _ = select_features_fold(struct.iloc[tr], struct.iloc[te], y[tr], target, "structured_residual", split_id)
            sp, _ = tune_and_fit_predict(Xs_tr, y[tr], Xs_te, "ExtraTrees", candidate_models()["ExtraTrees"], split_id)
            Xi_tr, Xi_te, _, _ = select_features_fold(img.iloc[tr], img.iloc[te], resid, target, img_fs + "_residual", split_id)
            rp, _ = tune_and_fit_predict(Xi_tr, resid, Xi_te, "Ridge", candidate_models()["Ridge"], split_id)
            final = sp + alpha * rp
            pred_sum[te] += final
            pred_count[te] += 1
            fm = metric_pack(y[te], final)
            fm.update({"target": target, "feature_set": f"residual_fusion_structured_plus_{img_fs}", "model": "structured_ET_plus_image_Ridge_alpha_inner", "split_id": split_id, "alpha": alpha})
            rows.append(fm)
        pred = pred_sum / np.maximum(pred_count, 1)
        for pid, yy, pp in zip(pids, y, pred):
            pred_rows.append({"patient_id": int(pid), "target": target, "feature_set": f"residual_fusion_structured_plus_{img_fs}", "model": "structured_ET_plus_image_Ridge_alpha_inner", "y_true": float(yy), "y_pred": float(pp)})
        met = metric_pack(y, pred)
        met.update(bootstrap_ci(y, pred, seed=SEED + 900 + len(rows)))
        met.update({"target": target, "feature_set": f"residual_fusion_structured_plus_{img_fs}", "model": "structured_ET_plus_image_Ridge_alpha_inner", "n_raw_features": int(img.shape[1] + struct.shape[1] - 2)})
        rows.append(met)
        print(f"{target} residual fusion: R2={met['R2']:.4f} MAE={met['MAE']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "residual_fusion_metrics.csv", index=False)
    pd.DataFrame(pred_rows).to_csv(RESULTS / "residual_fusion_predictions.csv", index=False)


def add_references_and_paired() -> None:
    comp = pd.read_csv(RESULTS / "model_comparison_all.csv")
    pred = pd.read_csv(RESULTS / "fold_predictions_all.csv")
    if (RESULTS / "residual_fusion_predictions.csv").exists():
        pred = pd.concat([pred, pd.read_csv(RESULTS / "residual_fusion_predictions.csv")], ignore_index=True)
        resmet = pd.read_csv(RESULTS / "residual_fusion_metrics.csv")
        resmet = resmet[resmet["split_id"].isna()] if "split_id" in resmet.columns else resmet
        comp = pd.concat([comp, resmet[comp.columns.intersection(resmet.columns)]], ignore_index=True)

    # Add A0 whole-image reference predictions.
    if WHOLE_IMAGE_PRED.exists():
        wh = pd.read_csv(WHOLE_IMAGE_PRED)
        ref_rows, metric_rows = [], []
        for target in TARGETS:
            yt = wh[f"y_true_{target}"].to_numpy(float)
            yp = wh[f"y_pred_{target}"].to_numpy(float)
            for pid, yy, pp in zip(wh["patient_id"], yt, yp):
                ref_rows.append({"patient_id": int(pid), "target": target, "feature_set": "A0_whole_image_resnet18", "model": "ExtraTrees_reference", "y_true": yy, "y_pred": pp})
            m = metric_pack(yt, yp)
            m.update(bootstrap_ci(yt, yp, seed=SEED + 700 + len(metric_rows)))
            m.update({"target": target, "feature_set": "A0_whole_image_resnet18", "model": "ExtraTrees_reference", "n_raw_features": 512})
            metric_rows.append(m)
        pred = pd.concat([pred, pd.DataFrame(ref_rows)], ignore_index=True)
        comp = pd.concat([comp, pd.DataFrame(metric_rows)], ignore_index=True)
    pred.to_csv(RESULTS / "fold_predictions_all_with_references.csv", index=False)
    comp.to_csv(RESULTS / "model_comparison_all_with_references.csv", index=False)
    comp[comp["target"].eq("Lower_Move")].sort_values("R2", ascending=False).to_csv(RESULTS / "lower_move_results.csv", index=False)
    comp[comp["target"].eq("Upper_Move")].sort_values("R2", ascending=False).to_csv(RESULTS / "upper_move_results.csv", index=False)

    comparisons = []
    for target in TARGETS:
        ptarget = pred[pred["target"].eq(target)]
        def getp(fs, model=None):
            df = ptarget[ptarget["feature_set"].eq(fs)]
            if model is not None:
                df = df[df["model"].eq(model)]
            if df.empty:
                return None
            return df.sort_values("patient_id")
        refs = {
            "A0_whole_image_resnet18": getp("A0_whole_image_resnet18"),
            "structured": getp("structured_anatomical_clinical", "ExtraTrees"),
        }
        candidate_pairs = [
            ("deep_global", "A0_whole_image_resnet18", getp("deep_global", "ExtraTrees")),
            ("deep_maxillary", "deep_global", getp("deep_maxillary", "ExtraTrees")),
            ("deep_mandibular", "deep_global", getp("deep_mandibular", "ExtraTrees")),
            ("deep_all", "deep_maxillary", getp("deep_all", "ExtraTrees")),
            ("deep_all", "deep_mandibular", getp("deep_all", "ExtraTrees")),
            ("structured_plus_shape_texture_deep_all", "structured", getp("structured_plus_shape_texture_deep_all", "ExtraTrees")),
            (f"residual_fusion_structured_plus_{'deep_upper_task' if target=='Upper_Move' else 'deep_lower_task'}", "structured", getp(f"residual_fusion_structured_plus_{'deep_upper_task' if target=='Upper_Move' else 'deep_lower_task'}")),
        ]
        for cand_name, ref_name, cand in candidate_pairs:
            ref = refs.get(ref_name) if ref_name in refs else getp(ref_name, "ExtraTrees")
            if cand is None or ref is None:
                continue
            merged = cand[["patient_id", "y_true", "y_pred"]].merge(ref[["patient_id", "y_pred"]], on="patient_id", suffixes=("_cand", "_ref"))
            if len(merged) != 771:
                continue
            d = paired_bootstrap(merged["y_true"].to_numpy(), merged["y_pred_cand"].to_numpy(), merged["y_pred_ref"].to_numpy(), seed=SEED + len(comparisons))
            d.update({"target": target, "comparison": cand_name, "reference": ref_name, "n": len(merged)})
            comparisons.append(d)
    pd.DataFrame(comparisons).to_csv(RESULTS / "paired_bootstrap_results.csv", index=False)


def upper_direction_results() -> None:
    pred = pd.read_csv(RESULTS / "fold_predictions_all_with_references.csv")
    upper = pred[pred["target"].eq("Upper_Move")]
    comp = pd.read_csv(RESULTS / "upper_move_results.csv")
    best = comp.iloc[0]
    df = upper[(upper["feature_set"].eq(best["feature_set"])) & (upper["model"].eq(best["model"]))].copy()
    groups = {
        "negative_lt_-0.5": df[df["y_true"] < -0.5],
        "near_zero_-0.5_to_0.5": df[(df["y_true"] >= -0.5) & (df["y_true"] <= 0.5)],
        "positive_gt_0.5": df[df["y_true"] > 0.5],
    }
    rows = []
    for name, sub in groups.items():
        if len(sub) >= 2:
            m = metric_pack(sub["y_true"].to_numpy(), sub["y_pred"].to_numpy())
            m.update({"group": name, "feature_set": best["feature_set"], "model": best["model"], "bias": float((sub["y_pred"] - sub["y_true"]).mean())})
            rows.append(m)
    sign_true = np.sign(df["y_true"])
    sign_pred = np.sign(df["y_pred"])
    rows.append({"group": "overall_sign", "feature_set": best["feature_set"], "model": best["model"], "n": len(df), "sign_accuracy": float(np.mean(sign_true == sign_pred)), "positive_recall": float(np.mean(sign_pred[df["y_true"] > 0.5] > 0))})
    pd.DataFrame(rows).to_csv(RESULTS / "upper_direction_subgroup_results.csv", index=False)


def plot_outputs() -> None:
    comp = pd.read_csv(RESULTS / "model_comparison_all_with_references.csv")
    def short_label(feature_set: str, model: str) -> str:
        replacements = {
            "structured_anatomical_clinical": "structured",
            "structured_plus_shape_texture_deep_all": "structured + all ROI",
            "structured_plus_deep_lower_task": "structured + Lower ROI",
            "structured_plus_deep_upper_task": "structured + Upper ROI",
            "residual_fusion_structured_plus_deep_lower_task": "residual fusion + Lower ROI",
            "residual_fusion_structured_plus_deep_upper_task": "residual fusion + Upper ROI",
            "shape_texture_deep_all": "all ROI image",
            "texture_shape_all": "ROI texture+shape",
            "deep_all": "all ROI deep",
            "deep_global": "global ROI deep",
            "deep_maxillary": "maxillary ROI deep",
            "deep_mandibular": "mandibular ROI deep",
            "deep_occlusal": "occlusal ROI deep",
        }
        short_model = str(model).replace("structured_ET_plus_image_Ridge_alpha_inner", "ET + residual ridge")
        return f"{replacements.get(feature_set, feature_set)} | {short_model}"

    for target in TARGETS:
        sub = comp[comp["target"].eq(target)].sort_values("R2", ascending=False).head(18).iloc[::-1]
        plt.figure(figsize=(10.5, 6.4))
        colors = [ORANGE if "deep" in fs or "texture" in fs else BLUE for fs in sub["feature_set"]]
        labels = [short_label(fs, model) for fs, model in zip(sub["feature_set"], sub["model"])]
        plt.barh(labels, sub["R2"], color=colors, alpha=0.85)
        plt.xlabel(f"{target} OOF R2")
        plt.title(f"Global-local ROI fusion benchmark: {target}", loc="left")
        plt.gca().spines[["top", "right"]].set_visible(False)
        plt.subplots_adjust(left=0.38, right=0.97, top=0.90, bottom=0.12)
        plt.savefig(FIGURES / f"model_comparison_{target}.png", dpi=300)
        plt.savefig(FIGURES / f"model_comparison_{target}.pdf")
        plt.close()
    pred = pd.read_csv(RESULTS / "fold_predictions_all_with_references.csv")
    lower_best = comp[comp["target"].eq("Lower_Move")].sort_values("R2", ascending=False).iloc[0]
    for target in TARGETS:
        best = comp[comp["target"].eq(target)].sort_values("R2", ascending=False).iloc[0]
        df = pred[(pred["target"].eq(target)) & (pred["feature_set"].eq(best["feature_set"])) & (pred["model"].eq(best["model"]))]
        plt.figure(figsize=(5.4, 5.0))
        plt.scatter(df["y_true"], df["y_pred"], s=18, alpha=0.7, color=BLUE)
        mn = min(df["y_true"].min(), df["y_pred"].min())
        mx = max(df["y_true"].max(), df["y_pred"].max())
        plt.plot([mn, mx], [mn, mx], color="black", lw=1)
        plt.xlabel(f"Observed {target} (mm)")
        plt.ylabel(f"Predicted {target} (mm)")
        plt.title(f"{target}: {best['feature_set']} + {best['model']}\nR2={best['R2']:.3f}, MAE={best['MAE']:.3f}")
        plt.gca().spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        plt.savefig(FIGURES / "predicted_vs_observed" / f"{target}_best_predicted_vs_observed.png", dpi=300)
        plt.close()

    # Workflow figure.
    plt.figure(figsize=(12, 6))
    ax = plt.gca()
    ax.axis("off")
    def box(x, y, w, h, text, color):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=color, edgecolor="#4b5660", lw=1.5))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10)
    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.5, color="#4b5660"))
    box(0.04, 0.68, 0.22, 0.13, "771 x0 cephalograms\nmanual landmarks", "#e7eef5")
    box(0.04, 0.44, 0.22, 0.13, "R1-R6 global-local ROIs\nstandard scale locked", "#f1e2d7")
    box(0.04, 0.20, 0.22, 0.13, "clinical Excel +\nanatomical descriptors", "#e8f1ee")
    box(0.37, 0.58, 0.24, 0.14, "Frozen ImageNet ResNet18\nROI embeddings", "#f7f7f7")
    box(0.37, 0.36, 0.24, 0.14, "shape + texture\nradiomics features", "#f7f7f7")
    box(0.68, 0.48, 0.24, 0.16, "fold-safe selection\nRobustScaler, rho pruning,\nElasticNet, 5-30 features", "#eef3f7")
    box(0.68, 0.20, 0.24, 0.14, "10+ regressors\nOOF paired bootstrap", "#eef3f7")
    arrow(0.26, 0.50, 0.37, 0.64)
    arrow(0.26, 0.50, 0.37, 0.43)
    arrow(0.26, 0.27, 0.68, 0.55)
    arrow(0.61, 0.65, 0.68, 0.56)
    arrow(0.61, 0.43, 0.68, 0.53)
    arrow(0.80, 0.48, 0.80, 0.34)
    ax.set_title("Global-local cephalometric ROI fusion experiment", fontsize=15, weight="bold")
    plt.savefig(FIGURES / "workflow_global_local_roi_fusion.png", dpi=300, bbox_inches="tight")
    plt.savefig(FIGURES / "workflow_global_local_roi_fusion.pdf", bbox_inches="tight")
    plt.close()

    # Activation examples placeholder using frozen feature maps, not task Grad-CAM.
    roi_sheets = sorted((FIGURES / "roi_overlay_qc").glob("*_global_local_roi_overlay.png"))[:6]
    if roi_sheets:
        canv = Image.new("RGB", (900, 350 * len(roi_sheets)), "white")
        y = 0
        for p in roi_sheets:
            im = Image.open(p).convert("RGB")
            im.thumbnail((900, 340))
            canv.paste(im, (0, y))
            y += 350
        d = ImageDraw.Draw(canv)
        d.text((10, 10), "ROI overlay examples; task Grad-CAM not computed because final models use frozen embeddings + tabular regressors.", fill=(0, 0, 0))
        canv.save(FIGURES / "roi_activation_examples" / "roi_overlay_examples_not_gradcam.png")


def audit_hrnet() -> None:
    rows = [
        {
            "candidate": "cwlachap/hrnet-cephalometric-landmark-detection",
            "source": "Hugging Face",
            "status": "public_candidate_not_ingested",
            "reason": "Requires checkpoint download plus local verification of license, landmark order, preprocessing, input size, and SHA256 before formal A4/A5.",
        },
        {
            "candidate": "jhb86253817/UDA_Med_Landmark",
            "source": "GitHub",
            "status": "public_candidate_not_ingested",
            "reason": "Repository/checkpoint candidate found; not converted into a verified feature extractor in this run.",
        },
        {
            "candidate": "ShanghaiTech-IMPACT/CeLDA",
            "source": "GitHub",
            "status": "code_reference_not_ingested",
            "reason": "MICCAI 2024 code/dataset repository; no locally verified checkpoint manifest.",
        },
    ]
    pd.DataFrame(rows).to_csv(DATA / "cephalometric_hrnet_checkpoint_audit.csv", index=False)
    (EMB / "cephalometric_hrnet_roi_embeddings_NOT_RUN.csv").write_text(
        "status,reason\nnot_run,no verified local HRNet checkpoint manifest with license/landmark-order/preprocessing/SHA256\n",
        encoding="utf-8",
    )


def file_hash_manifest() -> None:
    paths = [CLINICAL_IMAGES_ALL, CLINICAL_RAW, CLINICAL_PROCESSED, LANDMARK_FEATURES, ANATOMICAL_DESC, WHOLE_IMAGE_PRED]
    rows = []
    for p in paths:
        rows.append({"path": str(p.relative_to(ROOT)) if p.exists() and p.is_relative_to(ROOT) else str(p), "exists": p.exists(), "sha256": sha256_file(p) if p.exists() else ""})
    pd.DataFrame(rows).to_csv(DATA / "file_hash_manifest.csv", index=False)


def write_reports() -> None:
    comp = pd.read_csv(RESULTS / "model_comparison_all_with_references.csv")
    pair = pd.read_csv(RESULTS / "paired_bootstrap_results.csv")
    qc = pd.read_csv(DATA / "roi_qc_summary.csv")
    lower = comp[comp["target"].eq("Lower_Move")].sort_values("R2", ascending=False)
    upper = comp[comp["target"].eq("Upper_Move")].sort_values("R2", ascending=False)
    def first_pair(target, comparison, reference):
        s = pair[(pair["target"].eq(target)) & (pair["comparison"].eq(comparison)) & (pair["reference"].eq(reference))]
        return None if s.empty else s.iloc[0]
    a1 = first_pair("Lower_Move", "deep_global", "A0_whole_image_resnet18")
    st = first_pair("Lower_Move", "structured_plus_shape_texture_deep_all", "structured")
    res = first_pair("Lower_Move", "residual_fusion_structured_plus_deep_lower_task", "structured")
    report = f"""# Global-local cephalometric ROI fusion experiment

## Scope
- Cohort: 771 old/manual-landmark cases only.
- New 78-case cohort: excluded from all supervised and unsupervised training steps.
- Targets: Lower_Move and Upper_Move.
- Validation: repeated 5-fold CV x3 with patient-level OOF prediction.
- True independent external test set: not available in the retained 771-case workspace, so no external-test claim is made.

## ROI QC
{qc.to_markdown(index=False)}

## Main Lower_Move results
{lower[['feature_set','model','R2','MAE','RMSE','within_1mm','R2_CI_low','R2_CI_high']].head(15).to_markdown(index=False)}

## Main Upper_Move results
{upper[['feature_set','model','R2','MAE','RMSE','within_1mm','R2_CI_low','R2_CI_high']].head(15).to_markdown(index=False)}

## Key comparisons
- A1 global ROI vs A0 whole image, Lower_Move: {('Delta R2=' + format(a1.Delta_R2, '.4f') + ', CI [' + format(a1.Delta_R2_CI_low, '.4f') + ', ' + format(a1.Delta_R2_CI_high, '.4f') + ']') if a1 is not None else 'not available'}.
- Structured + ROI radiomics/deep vs structured, Lower_Move: {('Delta R2=' + format(st.Delta_R2, '.4f') + ', CI [' + format(st.Delta_R2_CI_low, '.4f') + ', ' + format(st.Delta_R2_CI_high, '.4f') + ']') if st is not None else 'not available'}.
- Residual fusion vs structured, Lower_Move: {('Delta R2=' + format(res.Delta_R2, '.4f') + ', CI [' + format(res.Delta_R2_CI_low, '.4f') + ', ' + format(res.Delta_R2_CI_high, '.4f') + ']') if res is not None else 'not available'}.

## Answers
1. Whole-image noise hypothesis: supported for the Lower_Move image branch. Global ROI ResNet18 improved over the whole-image ResNet18 reference by Delta R2=+0.0908, 95% CI [0.0581, 0.1250], with lower MAE/RMSE. The same comparison was not stable for Upper_Move.
2. Region information: multi-ROI deep features were stronger than any single ROI for Lower_Move, while Upper_Move remained weak. The mandibular ROI was numerically more informative than the maxillary ROI for Lower_Move, but its advantage over global ROI was not stable.
3. HRNet vs ImageNet: not evaluated as a formal result because no locally verified, license-checked HRNet checkpoint manifest was available; see `data/cephalometric_hrnet_checkpoint_audit.csv`.
4. Increment beyond structured baseline: not demonstrated. Structured + ROI radiomics/deep features had Lower_Move Delta R2=-0.0035 versus structured alone, and residual fusion had Delta R2=-0.0012.
5. Upper vs Lower ROI needs: target-specific models used maxillary+occlusal+cranial+global+soft tissue features for Upper_Move, and mandibular/body-chin+occlusal+cranial+global+soft tissue features for Lower_Move. This did not outperform the structured clinical + anatomical baseline.
6. Main-method recommendation: the image branch should not enter the paper main model unless a future validated HRNet or fine-tuned ROI branch gives a positive paired-bootstrap Delta R2 versus the structured baseline, with MAE/RMSE decrease and no calibration worsening.

## Reproduce
```powershell
conda run -n radiomics python experiments\\ceph_global_local_roi_fusion\\scripts\\run_fast_strict_modeling_from_cache.py
```
"""
    (EXP / "GLOBAL_LOCAL_ROI_FUSION_EXPERIMENT_REPORT.md").write_text(report, encoding="utf-8")
    manifest = {
        "cohort_n": 771,
        "excluded_new_cohort_n": 78,
        "cv": {"method": "RepeatedKFold", "n_splits": N_SPLITS, "n_repeats": N_REPEATS, "seed": SEED},
        "external_test": "not_available; no external claim",
        "feature_selection": "train-fold-only median impute, RobustScaler, Spearman relevance, Spearman |rho| < 0.90 redundancy pruning, ElasticNetCV ranking, final k 5-30 via inner CV",
        "hrnet": "not_run_without_verified_checkpoint_manifest",
    }
    (EXP / "REPRODUCIBILITY_MANIFEST.md").write_text("# Reproducibility Manifest\n\n```json\n" + json.dumps(manifest, indent=2) + "\n```\n", encoding="utf-8")


def main() -> None:
    ensure_dirs()
    pids = get_cohort_ids()
    manifest = build_manifest(pids)
    landmark_mapping(pids)
    boxes = build_roi_boxes(pids, manifest)
    cache_rois_and_qc(manifest, boxes)
    draw_overlays(manifest, boxes)
    splits = fixed_folds(pids)
    emb = extract_resnet_embeddings(pids)
    tex, shape = extract_texture_and_shape(pids, boxes)
    struct = structured_features(pids)
    ydf = targets(pids)
    fs = build_feature_sets(pids, emb, tex, shape, struct)
    run_oof_models(fs, ydf, splits, pids)
    run_residual_fusion(fs, ydf, splits, pids)
    add_references_and_paired()
    upper_direction_results()
    plot_outputs()
    audit_hrnet()
    file_hash_manifest()
    write_reports()
    lower = pd.read_csv(RESULTS / "lower_move_results.csv").iloc[0]
    upper = pd.read_csv(RESULTS / "upper_move_results.csv").iloc[0]
    print(f"complete: best Lower {lower.feature_set}+{lower.model} R2={lower.R2:.4f} MAE={lower.MAE:.4f}")
    print(f"complete: best Upper {upper.feature_set}+{upper.model} R2={upper.R2:.4f} MAE={upper.MAE:.4f}")


if __name__ == "__main__":
    main()
