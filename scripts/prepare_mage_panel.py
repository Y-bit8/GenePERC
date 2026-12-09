#!/usr/bin/env python
"""Convert a supplied frozen MAGE deployment into portable per-gene inputs.

This local preparation utility takes an explicitly supplied source directory;
the resulting panel has no dependency on that directory or on EAGLE inference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def load(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.source, args.output
    output.mkdir(parents=True, exist_ok=True)
    (output / "genes").mkdir(exist_ok=True)
    reference = load(source / "FROZEN_MAGE_PREDICTIONS.npz")
    phenotype = load(source / "MAGE_PHENOTYPE.npz")
    genes = reference["gene_ids"].astype(str)
    samples = reference["sample_ids"].astype(str)
    rows = {gene: index for index, gene in enumerate(phenotype["gene_ids"].astype(str))}
    columns = {sample: index for index, sample in enumerate(phenotype["sample_ids"].astype(str))}
    target = phenotype["target"][np.ix_([rows[g] for g in genes], [columns[s] for s in samples])]
    np.savez_compressed(output / "labels.npz", target=target, gene_ids=genes,
                        sample_ids=samples, populations=reference["populations"])
    manifest = {"schema_version": 1, "cohort": "MAGE", "genes": [],
                "sample_count": len(samples), "labels": "labels.npz",
                "graph_scope": "all 638 independent donors; ancestry labels support within-group centering",
                "model_refit": False, "annotation_publication_status": "prepared"}
    for index, gene in enumerate(genes):
        catalog = load(source / "catalog_features" / f"{gene}.npz")
        hidden = load(source / "hidden" / f"{gene}.npz")
        prediction = load(source / "predictions" / f"{gene}.npz")
        count = len(samples)
        assert np.array_equal(catalog["sample_ids"][:count].astype(str), samples)
        assert np.array_equal(hidden["sample_ids"][:count].astype(str), samples)
        payload = {key: catalog[key] for key in ("variant_keys", "context")}
        payload.update(variant_features=catalog["features"], train_dosage_mean=catalog["TRAIN_dosage_mean"],
                       allele_annotations=catalog["phi44"])
        payload.update(dosage=catalog["dosage"][:count], personal=hidden["personal"][:count],
                       regulatory_scaled=catalog["B44_scaled"][:count], edge_index_external=prediction["edge_index"].astype(np.int64),
                       gene_id=np.asarray(gene), sample_ids=samples)
        path = output / "genes" / f"{gene}.npz"
        np.savez_compressed(path, **payload)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest["genes"].append({"gene_id": gene, "path": f"genes/{gene}.npz", "sha256": digest})
        if (index + 1) % 20 == 0:
            print(f"Prepared {index + 1}/{len(genes)} genes", flush=True)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    metadata = {"schema_version": 1, "cohort": "MAGE", "gene_ids": genes.tolist(),
                "sample_ids": samples.tolist(), "gene_directory": "genes",
                "gene_splits": {"external": genes.tolist()},
                "individual_splits": {"external": samples.tolist()},
                "label_tables": [{"gene_split": "external", "individual_split": "external", "path": "labels.npz"}],
                "graph_scope": manifest["graph_scope"], "model_refit": False,
                "annotation_publication_status": "prepared",
                "missing_dosage": "Original TRAIN mean for unknown/no-call catalog alleles; called non-target ALT is zero"}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Prepared {len(genes)} genes and {len(samples)} donors: {output}")


if __name__ == "__main__":
    main()
