#!/usr/bin/env python3
"""Recompute Figure 4 correction gains and sensitivity statistics from predictions."""

import argparse
import hashlib
import json
from pathlib import Path

from geneperc.cross_cohort import analyze_cross_cohort, load_cohort


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geuvadis", type=Path,
                        default=ROOT / "results/predictions/geuvadis_regulatory_correction.npz")
    parser.add_argument("--mage", type=Path,
                        default=ROOT / "results/predictions/mage_regulatory_correction.npz")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/cross_cohort")
    args = parser.parse_args()
    geuvadis = load_cohort(args.geuvadis)
    mage = load_cohort(args.mage, require_populations=True)
    wide, gains, statistics, metadata = analyze_cross_cohort(geuvadis, mage)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in (("regulatory_correction_gains.csv", wide),
                        ("correction_gains.csv", gains),
                        ("cross_cohort_gain_consistency.csv", statistics)):
        frame.to_csv(args.output_dir / name, index=False, float_format="%.17g")
    metadata["inputs"] = {
        cohort: {"filename": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for cohort, path in (("GEUVADIS", args.geuvadis), ("MAGE", args.mage))
    }
    metadata["statistics"] = statistics.to_dict(orient="records")
    (args.output_dir / "analysis.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    print(statistics.to_string(index=False))
    print(f"Analysis saved to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
