#!/usr/bin/env python3
"""Build a standalone GEUVADIS panel from existing, locked paper inputs.

All research-directory paths are explicit preparation arguments. The resulting
panel and runtime loader contain only paths relative to the exported resource.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geneperc.features import allele_annotations, aggregate_regulatory
from export_eagle_annotations import export_annotations, sha256


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def _ordered(z, keys, gene, source):
    if not np.array_equal(z["variant_keys"].astype(str), keys):
        raise ValueError(f"Variant order mismatch for {gene}: {source}")


def build_panel(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for subdir in ("genes", "labels", "parent_predictions", "reference_predictions"):
        (output / subdir).mkdir(exist_ok=True)
    lock = json.loads(Path(args.lock).read_text())
    genes, people = lock["genes"], lock["people"]
    gene_splits, people_splits = lock["gene_groups"], lock["person_groups"]
    scaling = json.loads((Path(args.selected_model) / "B44_FEATURE_SCALING.json").read_text())
    rms = np.asarray(scaling["TRAIN_RMS"], dtype=np.float64)
    legacy = np.load(args.legacy_features, mmap_mode="r") if args.legacy_features else None
    context = np.load(Path(args.pca_dir) / "gene_context_features.npy", allow_pickle=False)
    if np.load(Path(args.pca_dir) / "gene_ids.npy", allow_pickle=False).astype(str).tolist() != genes:
        raise ValueError("PCA context gene order differs from the locked gene order")
    ntrain = len(people_splits["train"])
    train_indices = [people.index(person) for person in people_splits["train"]]
    maxima = {"scaled_cache_max_abs_error": 0.,
              "scaled_cache_max_relative_error": 0., "training_center_max_abs_error": 0.}
    records, rows, chrom_missing, eagle_missing = [], 0, 0, 0
    for index, gene in enumerate(genes):
        with np.load(Path(args.catalog_dir) / f"{gene}.npz", allow_pickle=False) as catalog, \
             np.load(Path(args.chrom_dir) / f"{gene}.npz", allow_pickle=False) as chrom, \
             np.load(Path(args.annotation_dir) / "genes" / f"{gene}.npz", allow_pickle=False) as eagle, \
             np.load(Path(args.links_dir) / f"{gene}.npz", allow_pickle=False) as links:
            keys = catalog["variant_keys"].astype(str)
            for source, name in ((chrom, "ChromBPNet"), (eagle, "REF annotations"), (links, "target links")):
                _ordered(source, keys, gene, name)
            if catalog["sample_ids"].astype(str).tolist() != people:
                raise ValueError(f"Individual order mismatch for {gene}")
            dosage = catalog["dosage"]
            mean = dosage[train_indices].mean(axis=0, dtype=np.float64)
            phi = allele_annotations(chrom["function_features"], eagle["eagle_ref"],
                                      chrom["availability"], eagle["eagle_available"],
                                      links["promoter_weight"], links["enhancer_weight"])
            scaled = aggregate_regulatory(dosage, phi, mean, rms)
            # Preserve the exact historical float32 feature cache for the input
            # panel; independent reconstruction is validated against it below.
            if legacy is not None:
                expected = np.asarray(legacy[index, :, :44])
                difference = np.abs(scaled.astype(np.float64) - expected)
                maxima["scaled_cache_max_abs_error"] = max(maxima["scaled_cache_max_abs_error"], float(difference.max()))
                maxima["scaled_cache_max_relative_error"] = max(maxima["scaled_cache_max_relative_error"],
                    float((difference / np.maximum(np.abs(expected), 1e-6)).max()))
                if not np.allclose(scaled, expected, atol=4e-6, rtol=3e-6):
                    raise ValueError(f"Regulatory reconstruction differs from locked features for {gene}: {difference.max()}")
                scaled = expected.copy()
            maximum_mean = float(np.abs(((dosage.astype(np.float64) - mean) @ phi)[train_indices].mean(0)).max())
            maxima["training_center_max_abs_error"] = max(maxima["training_center_max_abs_error"], maximum_mean)
            personal = np.load(Path(args.pca_dir) / "personal_features" / f"{gene}.npy", allow_pickle=False)
            path = output / "genes" / f"{gene}.npz"
            np.savez_compressed(path, variant_features=catalog["features"], dosage=dosage,
                personal=personal, context=context[index],
                edge_index_train=catalog["edges_train"],
                edge_index_validation=catalog["edges_validation"],
                edge_index_test=catalog["edges_test"],
                regulatory_scaled=scaled, allele_annotations=phi,
                variant_keys=keys, train_dosage_mean=mean,
                eagle_ref=eagle["eagle_ref"], eagle_available=eagle["eagle_available"],
                chrom_features=chrom["function_features"], chrom_available=chrom["availability"],
                promoter_weight=links["promoter_weight"], enhancer_weight=links["enhancer_weight"])
            rows += len(keys)
            chrom_missing += int((~chrom["availability"]).sum())
            eagle_missing += int((~eagle["eagle_available"]).sum())
        records.append({"gene_id": gene, "path": f"genes/{gene}.npz",
                        "sha256": sha256(path), "bytes": path.stat().st_size})
        if (index + 1) % 50 == 0:
            print(f"Processed GEUVADIS: {index + 1}/{len(genes)} genes", flush=True)
    maxima["reconstructed_gene_count"] = len(genes)
    maxima["exact_match_to_locked_cache"] = (legacy is not None and maxima["scaled_cache_max_abs_error"] == 0.)
    label_tables, parent_tables, reference_tables = [], [], []
    with np.load(args.labels, allow_pickle=False) as labels:
        for gs, ins, key in (("train", "train", "TRAIN"), ("validation", "validation", "VV")):
            path = output / "labels" / f"{gs}.npz"
            if labels[f"{key}_gene_ids"].astype(str).tolist() != gene_splits[gs] or labels[f"{key}_sample_ids"].astype(str).tolist() != people_splits[ins]:
                raise ValueError(f"Locked expression order mismatch: {key}")
            np.savez_compressed(path, target=labels[key], gene_ids=labels[f"{key}_gene_ids"],
                                sample_ids=labels[f"{key}_sample_ids"])
            label_tables.append({"gene_split": gs, "individual_split": ins, "path": f"labels/{gs}.npz"})
    for gs, ins, filename in (("test", "test", "test_test_PREDICTIONS.npz"),
                              ("validation", "validation", "validation_validation_PREDICTIONS.npz")):
        with np.load(Path(args.reference_dir) / filename, allow_pickle=False) as source:
            if source["gene_ids"].astype(str).tolist() != gene_splits[gs] or source["sample_ids"].astype(str).tolist() != people_splits[ins]:
                raise ValueError(f"Reference prediction order mismatch: {filename}")
            tag = f"{gs}_{ins}"
            path = output / "reference_predictions" / f"{tag}.npz"
            np.savez_compressed(path, base_member_prediction=source["prediction"][:, 0],
                member_prediction=source["prediction"][:, 2],
                ensemble_prediction=source["ensemble_prediction"][2],
                base_ensemble_prediction=source["ensemble_prediction"][0],
                target=source["target"], gene_ids=source["gene_ids"],
                sample_ids=source["sample_ids"], seeds=source["seeds"])
            reference_tables.append({"gene_split": gs, "individual_split": ins,
                                     "path": f"reference_predictions/{tag}.npz"})
            if gs != "validation":
                path = output / "labels" / f"{tag}.npz"
                np.savez_compressed(path, target=source["target"], gene_ids=source["gene_ids"], sample_ids=source["sample_ids"])
                label_tables.append({"gene_split": gs, "individual_split": ins, "path": f"labels/{tag}.npz"})
            path = output / "parent_predictions" / f"{tag}.npz"
            np.savez_compressed(path, prediction=source["prediction"][:, 0],
                gene_ids=source["gene_ids"], sample_ids=source["sample_ids"], seeds=source["seeds"])
            parent_tables.append({"gene_split": gs, "individual_split": ins, "path": f"parent_predictions/{tag}.npz"})
    parents = []
    for seed in (41, 42, 43):
        with np.load(Path(args.parents_dir) / f"seed{seed}_TRAIN.npz", allow_pickle=False) as parent:
            if parent["gene_ids"].astype(str).tolist() != gene_splits["train"] or parent["sample_ids"].astype(str).tolist() != people_splits["train"]:
                raise ValueError(f"Parent TRAIN prediction order mismatch for seed {seed}")
            parents.append(parent["prediction"].copy())
    path = output / "parent_predictions" / "train_train.npz"
    with np.load(output / "labels" / "train.npz", allow_pickle=False) as labels:
        train_target = labels["target"].copy()
    np.savez_compressed(path, prediction=np.stack(parents), gene_ids=gene_splits["train"],
                        sample_ids=people_splits["train"], seeds=np.array([41, 42, 43]),
                        target=train_target)
    parent_tables.append({"gene_split": "train", "individual_split": "train", "path": "parent_predictions/train_train.npz"})
    # Metadata is deliberately free from private absolute paths.
    metadata = {"schema_version": 1, "dataset": "GEUVADIS", "reference_assembly": "GRCh37/hg19",
        "gene_ids": genes, "sample_ids": people, "gene_splits": gene_splits,
        "individual_splits": people_splits, "gene_directory": "genes",
        "label_tables": label_tables, "parent_prediction_tables": parent_tables,
        "reference_prediction_tables": reference_tables,
        "dimensions": {"variant_features": 18, "personal": 128, "context": 128, "regulatory": 44},
        "pretrained_sequence_features": {"model": "Enformer-FT", "training_seed": 42, "frozen": True},
        "regulatory_feature_names": scaling["feature_names"], "train_rms": rms.tolist(),
        "variant_rows": rows, "missing_chrom_rows": chrom_missing, "missing_eagle_rows": eagle_missing,
        "centering_scope": "per-variant mean dosage over 369 training individuals",
        "scaling_scope": "per-channel RMS over 765 training genes x 369 training individuals",
        "feature_precision": "float64 ALT aggregation; raw and scaled cache stored as float32",
        "publication_status": "prepared", "public_url": None,
        "annotation_publication_status": "prepared", "verification": maxima,
        "files": records}
    write_json(output / "metadata.json", metadata)
    if args.split_output:
        for kind, groups in (("genes", gene_splits), ("individuals", people_splits)):
            for split, ids in groups.items():
                path = Path(args.split_output) / f"{split}_{kind}.txt"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("\n".join(ids) + "\n")
        write_json(Path(args.split_output) / "splits.json", {"gene_splits": gene_splits, "individual_splits": people_splits})
    if args.example_dir:
        export_example(output, Path(args.example_dir), args.reference_dir, rms)
    print(json.dumps({"genes": len(genes), "individuals": len(people), "verification": maxima}), flush=True)
    return metadata


def export_example(panel, example_dir, reference_dir, rms):
    example_dir.mkdir(parents=True, exist_ok=True)
    with np.load(Path(reference_dir) / "test_test_PREDICTIONS.npz", allow_pickle=False) as reference:
        gene = str(reference["gene_ids"][0])
        sample_ids = reference["sample_ids"].copy()
        metadata = json.loads((panel / "metadata.json").read_text())
        indices = [metadata["sample_ids"].index(str(s)) for s in sample_ids]
        with np.load(panel / "genes" / f"{gene}.npz", allow_pickle=False) as full:
            values = {"variant_features": full["variant_features"], "features": full["variant_features"],
                "dosage": full["dosage"][indices], "personal": full["personal"][indices],
                "context": full["context"], "edge_index": full["edge_index_test"],
                "regulatory_scaled": full["regulatory_scaled"][indices],
                "B44_scaled": full["regulatory_scaled"][indices],
                "gene_id": np.asarray(gene), "sample_ids": sample_ids}
            for key in ("eagle_ref", "eagle_available", "chrom_features", "chrom_available",
                        "promoter_weight", "enhancer_weight", "variant_keys", "train_dosage_mean"):
                values[key] = full[key].copy()
            values["train_rms"] = rms
            np.savez_compressed(example_dir / "example_input.npz", **values)
        np.savez_compressed(example_dir / "example_prediction.npz",
            parent_prediction=reference["prediction"][:, 0, 0],
            member_prediction=reference["prediction"][:, 2, 0],
            ensemble_prediction=reference["ensemble_prediction"][2, 0],
            target=reference["target"][0], gene_id=np.asarray(gene), sample_ids=sample_ids)
    write_json(example_dir / "metadata.json", {"gene_id": gene, "individual_partition": "test",
        "individual_count": len(sample_ids), "publication_status": "prepared",
        "description": "Complete frozen-model example with annotation-to-44-feature reconstruction and expected predictions"})


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog-dir", "pca-dir", "annotation-dir", "chrom-dir", "links-dir", "lock", "labels",
                 "selected-model", "parents-dir", "reference-dir", "output"):
        p.add_argument(f"--{name}", required=True, type=Path)
    p.add_argument("--legacy-features", type=Path,
                   help="Optional locked feature cache used only to verify/export exact historical float32 values")
    p.add_argument("--split-output", type=Path)
    p.add_argument("--example-dir", type=Path)
    return p


if __name__ == "__main__":
    # Avoid oversubscribing CPU threads for thousands of small matrix products.
    build_panel(parser().parse_args())
