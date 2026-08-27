"""Landmark-derived anatomical descriptor encoder used by the JTM scripts."""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np


Point = Tuple[float, float]


def _pt(coords: Dict[str, Point], name: str) -> np.ndarray | None:
    if name not in coords:
        return None
    arr = np.asarray(coords[name], dtype=float)
    if arr.shape[0] < 2 or not np.isfinite(arr[:2]).all():
        return None
    return arr[:2]


def _dist(coords: Dict[str, Point], a: str, b: str) -> float:
    pa, pb = _pt(coords, a), _pt(coords, b)
    if pa is None or pb is None:
        return float("nan")
    return float(np.linalg.norm(pa - pb))


def _signed_line_distance(coords: Dict[str, Point], p: str, a: str, b: str) -> float:
    pp, pa, pb = _pt(coords, p), _pt(coords, a), _pt(coords, b)
    if pp is None or pa is None or pb is None:
        return float("nan")
    v = pb - pa
    denom = float(np.linalg.norm(v))
    if denom <= 1e-12:
        return float("nan")
    return float(np.cross(v, pp - pa) / denom)


def _angle(coords: Dict[str, Point], a: str, b: str, c: str) -> float:
    pa, pb, pc = _pt(coords, a), _pt(coords, b), _pt(coords, c)
    if pa is None or pb is None or pc is None:
        return float("nan")
    v1 = pa - pb
    v2 = pc - pb
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 <= 1e-12 or n2 <= 1e-12:
        return float("nan")
    cosv = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(math.degrees(math.acos(cosv)))


def _axis_angle(coords: Dict[str, Point], tip: str, apex: str) -> float:
    p_tip, p_apex = _pt(coords, tip), _pt(coords, apex)
    if p_tip is None or p_apex is None:
        return float("nan")
    v = p_tip - p_apex
    return float(math.degrees(math.atan2(float(v[1]), float(v[0]))))


def _line_angle(coords: Dict[str, Point], a: str, b: str, c: str, d: str) -> float:
    pa, pb, pc, pd = _pt(coords, a), _pt(coords, b), _pt(coords, c), _pt(coords, d)
    if pa is None or pb is None or pc is None or pd is None:
        return float("nan")
    v1 = pb - pa
    v2 = pd - pc
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 <= 1e-12 or n2 <= 1e-12:
        return float("nan")
    cosv = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(math.degrees(math.acos(cosv)))


def _norm_by_sn(coords: Dict[str, Point], value: float) -> float:
    sn = _dist(coords, "S", "N")
    if not np.isfinite(value) or not np.isfinite(sn) or sn <= 1e-12:
        return float("nan")
    return float(value / sn)


def compute_descriptors(coords: Dict[str, Point]) -> dict:
    """Return the locked 33D anatomical descriptor vector."""
    sn_ul = _dist(coords, "Sn", "UL")
    stms_stmi = _dist(coords, "Stms", "Stmi")
    ul_stms = _dist(coords, "UL", "Stms")
    ll_pog = _dist(coords, "LL", "Pog'")
    sn_pog = _dist(coords, "Sn", "Pog'")

    return {
        "desc_ul_to_eline": _signed_line_distance(coords, "UL", "Prn", "Pog'"),
        "desc_ll_to_eline": _signed_line_distance(coords, "LL", "Prn", "Pog'"),
        "desc_sn_to_eline": _signed_line_distance(coords, "Sn", "Prn", "Pog'"),
        "desc_nasolabial_angle_deg": _angle(coords, "Cm", "Sn", "UL"),
        "desc_facial_convexity_g_sn_pog": _angle(coords, "G", "Sn", "Pog'"),
        "desc_soft_tissue_convexity": _angle(coords, "N'", "Sn", "Pog'"),
        "desc_facial_convexity_n_a_pog": _angle(coords, "N", "A", "Pog"),
        "desc_upper_incisor_axis_angle": _axis_angle(coords, "U1", "U1A"),
        "desc_lower_incisor_axis_angle": _axis_angle(coords, "L1", "L1A"),
        "desc_sn_ul_distance": sn_ul,
        "desc_ul_stms_distance": ul_stms,
        "desc_stmi_ll_distance": _dist(coords, "Stmi", "LL"),
        "desc_ll_pog_distance": ll_pog,
        "desc_stms_stmi_distance": stms_stmi,
        "desc_sn_pog_distance": sn_pog,
        "desc_ul_protrusion_vs_sn_pog": _signed_line_distance(coords, "UL", "Sn", "Pog'"),
        "desc_ll_protrusion_vs_sn_pog": _signed_line_distance(coords, "LL", "Sn", "Pog'"),
        "desc_chin_prominence_pog_me_go": _signed_line_distance(coords, "Pog", "Me", "Go"),
        "desc_mandibular_plane_length": _dist(coords, "Go", "Me"),
        "desc_mandibular_plane_sgo_angle": _angle(coords, "S", "Go", "Me"),
        "desc_fh_to_mandibular_angle": _line_angle(coords, "Or", "P", "Go", "Me"),
        "desc_sn_length": _dist(coords, "S", "N"),
        "desc_sn_ul_distance_norm_sn": _norm_by_sn(coords, sn_ul),
        "desc_stms_stmi_distance_norm_sn": _norm_by_sn(coords, stms_stmi),
        "desc_ul_stms_distance_norm_sn": _norm_by_sn(coords, ul_stms),
        "desc_ll_pog_distance_norm_sn": _norm_by_sn(coords, ll_pog),
        "desc_sn_pog_distance_norm_sn": _norm_by_sn(coords, sn_pog),
        "desc_sna_proxy": _angle(coords, "S", "N", "A"),
        "desc_snb_proxy": _angle(coords, "S", "N", "B"),
        "desc_anb_proxy": _angle(coords, "A", "N", "B"),
        "desc_overjet_proxy": _coord_delta(coords, "U1", "L1", 0),
        "desc_overbite_proxy": _coord_delta(coords, "U1", "L1", 1),
        "desc_y_axis_angle": _line_angle(coords, "S", "N", "S", "Pog"),
    }


def _coord_delta(coords: Dict[str, Point], a: str, b: str, axis: int) -> float:
    pa, pb = _pt(coords, a), _pt(coords, b)
    if pa is None or pb is None:
        return float("nan")
    return float(pa[axis] - pb[axis])


def compute_mask_descriptors(coords: Dict[str, Point]) -> dict:
    """Compatibility alias used by older archived scripts."""
    return compute_descriptors(coords)

