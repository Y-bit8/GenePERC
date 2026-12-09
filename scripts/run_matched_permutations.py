#!/usr/bin/env python3
"""Recompute the three matched annotation-permutation controls in Figure 3F."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

# Small matrix products otherwise oversubscribe shared CPU hosts. These defaults
# can be overridden before invoking the script.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

from geneperc.permutation import FAMILIES, run_permutations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--panel", type=Path, default=root / "release_assets" / "data" / "geuvadis",
                        help="Extracted geuvadis_processed panel directory or metadata.json")
    parser.add_argument("--gene-metadata", type=Path,
                        default=root / "assets" / "gene_metadata_hg19.tsv",
                        help="TSV/CSV containing region_id/gene_id and tss_hg19")
    parser.add_argument("--output-dir", "--output", dest="output_dir", type=Path,
                        default=root / "runs" / "matched_permutations")
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    parser.add_argument("--repeats", type=int, default=20,
                        help="First N prespecified seeds, 1..20; use a smaller number for a smoke run, not configuration selection")
    parser.add_argument("--batch-size", type=int, default=5,
                        help="Mappings pooled together; default needs about 250 MB of raw features")
    args = parser.parse_args()
    run_permutations(args.panel, args.gene_metadata, args.output_dir, families=args.families,
                     repeats=args.repeats, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
