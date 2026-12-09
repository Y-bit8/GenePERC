#!/usr/bin/env python3
"""Export the fixed REF annotation resource; no EAGLE model code is required.

This preparation utility reads existing variant-aligned caches. The exported
schema deliberately contains only five reference scores and availability/keys.
It does not export EAGLE ALT differences, permutations, code, or checkpoints.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


REF_NAMES = ["ref_promoter_tissue_invariant", "ref_promoter_tissue_specific",
             "ref_enhancer_tissue_invariant", "ref_enhancer_tissue_specific",
             "ref_CTCF_bound"]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def export_annotations(eagle_dir, gene_ids, output):
    source, output = Path(eagle_dir), Path(output)
    genes_dir = output / "genes"
    genes_dir.mkdir(parents=True, exist_ok=True)
    records, n_rows, n_missing = [], 0, 0
    for index, gene in enumerate(gene_ids):
        with np.load(source / f"{gene}.npz", allow_pickle=False) as z:
            ref = np.asarray(z["eagle_features"][:, :5], dtype=np.float32)
            available = z["availability"].astype(bool)
            keys = z["variant_keys"].astype(str)
            if ref.shape != (len(keys), 5) or available.shape != (len(keys),):
                raise ValueError(f"Annotation shape mismatch for {gene}")
            if not np.isfinite(ref).all() or (ref < 0).any() or (ref > 1).any():
                raise ValueError(f"Expected finite REF probabilities for {gene}")
            path = genes_dir / f"{gene}.npz"
            np.savez_compressed(path, eagle_ref=ref, eagle_available=available,
                                variant_keys=keys)
        n_rows += len(keys)
        n_missing += int((~available).sum())
        records.append({"gene_id": gene, "path": f"genes/{gene}.npz",
                        "sha256": sha256(path), "bytes": path.stat().st_size})
        if (index + 1) % 200 == 0:
            print(f"REF annotation export: {index + 1}/{len(gene_ids)} genes", flush=True)
    metadata = {"schema_version": 1, "resource": "fixed_reference_regulatory_annotations",
                "reference_assembly": "GRCh37/hg19", "gene_ids": list(gene_ids),
                "feature_names": REF_NAMES, "variant_rows": n_rows,
                "available_variant_rows": n_rows - n_missing,
                "missing_variant_rows": n_missing,
                "input_length_bp": 49152, "readout_width_bp": 257,
                "contains_expression_labels": False,
                "contains_model_weights_or_code": False,
                "contains_alt_predictions_or_permutations": False,
                "publication_status": "prepared", "public_url": None,
                "files": records}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eagle-dir", required=True, type=Path)
    parser.add_argument("--gene-list", required=True, type=Path,
                        help="One gene ID per line, or a JSON file with gene_ids/genes")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.gene_list.suffix == ".json":
        document = json.loads(args.gene_list.read_text())
        genes = document.get("gene_ids", document.get("genes"))
    else:
        genes = [line.strip() for line in args.gene_list.read_text().splitlines() if line.strip()]
    if not genes:
        raise ValueError("Empty gene list")
    result = export_annotations(args.eagle_dir, genes, args.output)
    print(json.dumps({key: result[key] for key in ("variant_rows", "missing_variant_rows", "publication_status")}))


if __name__ == "__main__":
    main()
