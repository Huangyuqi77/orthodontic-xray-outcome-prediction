"""Landmark JSON parsing utilities.

The final JTM scripts only need a small stable interface:
``parse_landmark_json(path)`` returns a dictionary containing ``coords_px``.
The parser accepts LabelMe point/circle/polygon annotations and averages
duplicate labels deterministically.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError:
        return json.loads(path.read_text(encoding="gbk", errors="ignore"))


def _point_from_shape(shape: dict) -> Tuple[float, float] | None:
    pts = shape.get("points") or []
    if not pts:
        return None
    arr = np.asarray(pts, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 2:
        return None
    return float(np.nanmean(arr[:, 0])), float(np.nanmean(arr[:, 1]))


def parse_landmark_json(path: str | Path | None) -> dict:
    if path is None:
        return {"coords_px": {}, "records": [], "image_width": None, "image_height": None}
    p = Path(path)
    if not p.exists():
        return {"coords_px": {}, "records": [], "image_width": None, "image_height": None}

    data = _read_json(p)
    grouped: Dict[str, list[Tuple[float, float]]] = defaultdict(list)
    records = []
    for shape in data.get("shapes", []):
        label = str(shape.get("label", "")).strip()
        pt = _point_from_shape(shape)
        if not label or pt is None:
            continue
        grouped[label].append(pt)
        records.append({"label": label, "x": pt[0], "y": pt[1]})

    coords = {
        label: (float(np.mean([v[0] for v in vals])), float(np.mean([v[1] for v in vals])))
        for label, vals in grouped.items()
    }
    return {
        "coords_px": coords,
        "records": records,
        "image_width": data.get("imageWidth"),
        "image_height": data.get("imageHeight"),
        "image_path": data.get("imagePath"),
        "duplicate_labels": {k: len(v) for k, v in grouped.items() if len(v) > 1},
    }


def compute_geometric_features(coords: Dict[str, Tuple[float, float]]) -> dict:
    """Compatibility helper for older pipeline modules."""
    from pipeline.anatomical_descriptors import compute_descriptors

    return compute_descriptors(coords)

