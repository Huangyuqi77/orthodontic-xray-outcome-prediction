"""Preflight for the raw after-row three-endpoint protocol."""
from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parent


def main() -> int:
    raw = pd.read_excel(ROOT / "clinical_data.xlsx")
    manifest = pd.read_excel(ROOT / "clinical_data_images_all.xlsx")
    manifest["patient_id"] = manifest["patient_id"].astype(int)
    before = raw[raw["treatment"].astype(str).str.lower().eq("before")].copy()
    after = raw[raw["treatment"].astype(str).str.lower().eq("after")].copy()
    before_ids, after_ids = set(before["Index"].astype(int)), set(after["Index"].astype(int))
    manual = manifest[
        manifest["manual_landmarks_available"].astype(bool)
        & manifest["cohort"].astype(str).str.lower().eq("old")
    ]
    ids = set(manual["patient_id"]) & before_ids & after_ids
    x0 = {int(m.group(1)) for p in (ROOT / "images_all").glob("*-x0.json") if (m := re.fullmatch(r"(\d+)-x0", p.stem))}
    x1 = {int(m.group(1)) for p in (ROOT / "images_all").glob("*-x1.json") if (m := re.fullmatch(r"(\d+)-x1", p.stem))}
    checks = {
        "before_rows": len(before) == 771,
        "after_rows": len(after) == 771,
        "manual_old_n": len(manual) == 771,
        "paired_old_n": len(ids) == 771,
        "x0_json_complete": len(ids & x0) == 771,
        "x1_json_complete": len(ids & x1) == 771,
        "after_labels_complete": bool(after[["Dis_UL_EP", "Dis_LL_EP", "score"]].notna().all().all()),
    }
    print("RAW_AFTER_LABEL_RELOCK_PREFLIGHT")
    for k, v in checks.items():
        print(f"{'OK' if v else 'FAIL'}\t{k}")
    failures = sum(not v for v in checks.values())
    print(f"failures={failures}")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
