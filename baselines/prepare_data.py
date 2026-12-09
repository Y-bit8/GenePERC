#!/usr/bin/env python3
"""Connect the released baseline panel to indexed hg19 FASTA and GEUVADIS VCFs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def prepare(fasta, vcf_pattern, output_dir, panel_data=None):
    panel = Path(panel_data or Path(__file__).resolve().parent / "data").resolve()
    fasta = Path(fasta).expanduser().resolve()
    if "{chrom}" not in vcf_pattern:
        raise ValueError("--vcf-pattern must contain {chrom}, for example /data/chr{chrom}.vcf.gz")
    pattern = str(Path(vcf_pattern).expanduser().absolute())
    paths = {name: panel / filename for name, filename in (
        ("gene_metadata", "gene_metadata_hg19.tsv"), ("expression", "expression.npz"),
        ("splits", "splits.json"), ("sage_reference", "rsage_reference.npz"))}
    for path in (fasta, Path(str(fasta) + ".fai"), *paths.values()):
        if not path.is_file():
            raise FileNotFoundError(path)
    metadata = pd.read_csv(paths["gene_metadata"], sep="\t", dtype={"chr": str})
    if metadata.region_id.duplicated().any():
        raise ValueError("Gene metadata contains duplicate IDs")
    with np.load(paths["expression"], allow_pickle=False) as z:
        genes = z["gene_ids"].astype(str).tolist()
        samples = z["sample_ids"].astype(str).tolist()
        for name in ("corrected_log_tpm", "train_zscore"):
            if z[name].shape != (len(genes), len(samples)) or not np.isfinite(z[name]).all():
                raise ValueError(f"Invalid {name} expression array")
    splits = json.loads(paths["splits"].read_text())
    for key, expected in (("gene_splits", genes), ("individual_splits", samples)):
        groups = splits[key]
        ids = [value for split in ("train", "validation", "test") for value in groups[split]]
        if len(ids) != len(set(ids)) or set(ids) != set(expected):
            raise ValueError(f"{key} must partition the expression IDs without overlap")
    if set(metadata.region_id) != set(genes):
        raise ValueError("Gene metadata differs from the expression panel")
    with np.load(paths["sage_reference"], allow_pickle=False) as z:
        if z["train_sample_ids"].astype(str).tolist() != splits["individual_splits"]["train"]:
            raise ValueError("R-SAGE expression means use a different training donor order")
        chromosomes = set(metadata.chr) | set(z["chromosomes"].astype(str))
    import pysam
    with pysam.FastaFile(str(fasta)) as genome:
        for chromosome in sorted(chromosomes, key=lambda value: int(value.removeprefix("chr"))):
            chrom = chromosome.removeprefix("chr")
            if "chr" + chrom not in genome.references:
                raise ValueError(f"FASTA must contain chr{chrom}")
            path = Path(pattern.format(chrom=chrom))
            if not path.is_file() or not any(Path(str(path) + suffix).is_file() for suffix in (".tbi", ".csi")):
                raise FileNotFoundError(f"Missing indexed VCF: {path}")
            with pysam.VariantFile(str(path)) as vcf:
                if chrom not in vcf.header.contigs:
                    raise ValueError(f"VCF must contain contig {chrom}: {path}")
                missing = set(samples) - set(vcf.header.samples)
                if missing:
                    raise ValueError(f"VCF lacks {len(missing)} panel donors: {path}")
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"schema_version": 1, "reference_assembly": "GRCh37/hg19",
                "fasta": str(fasta), "vcf_pattern": pattern,
                **{name: str(path) for name, path in paths.items()}}
    destination = output / "manifest.json"
    destination.write_text(json.dumps(manifest, indent=2) + "\n")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", required=True, type=Path)
    parser.add_argument("--vcf-pattern", required=True,
                        help="Indexed chromosome VCF pattern, e.g. '/data/chr{chrom}.vcf.gz'")
    parser.add_argument("--output-dir", default="runs/baseline_data", type=Path)
    parser.add_argument("--panel-data", type=Path, help="Override the included baselines/data panel")
    args = parser.parse_args()
    print(prepare(args.fasta, args.vcf_pattern, args.output_dir, args.panel_data))


if __name__ == "__main__":
    main()
