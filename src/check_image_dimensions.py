"""Read-only audit of the active pretreatment image manifest.

The script intentionally reads data from the parent workspace and does not copy
or modify any restricted image or patient-level file.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--workspace-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="parent analysis workspace containing the restricted inputs",
    )
    args = parser.parse_args()
    root = args.workspace_root.resolve()
    manifest = root / "experiments" / "ceph_global_local_roi_fusion" / "data" / "image_manifest_771.csv"
    if not manifest.exists():
        raise FileNotFoundError(manifest)

    rows = list(csv.DictReader(manifest.open("r", encoding="utf-8-sig", newline="")))
    dimensions = Counter((row["width"], row["height"]) for row in rows)
    modes = Counter(row.get("mode", "") for row in rows)
    qc = Counter(row.get("qc_flag", "") for row in rows)

    print(f"manifest={manifest}")
    print(f"rows={len(rows)}")
    print(f"modes={dict(modes)}")
    print(f"qc={dict(qc)}")
    print("native_dimensions:")
    for (width, height), count in dimensions.most_common():
        print(f"  {width}x{height}: {count}")


if __name__ == "__main__":
    main()
