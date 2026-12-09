"""Portable loaders for the processed GenePERC panel resource."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def panel_metadata(panel):
    """Read a panel directory or its metadata JSON file."""
    p = Path(panel)
    path = p / "metadata.json" if p.is_dir() else p
    metadata = json.loads(path.read_text())
    metadata["_root"] = path.parent
    return metadata


def _metadata(panel):
    return panel if isinstance(panel, dict) and "_root" in panel else panel_metadata(panel)


def _ids(metadata, category, split):
    if split == "all":
        return metadata["gene_ids" if category == "gene" else "sample_ids"]
    key = "gene_splits" if category == "gene" else "individual_splits"
    try:
        return metadata[key][split]
    except KeyError as exc:
        raise ValueError(f"Unknown {category} split: {split}") from exc


def load_gene(panel, gene_id, individual_split="test", *, include_target=True):
    """Load one gene and select a named set of individuals.

    Graph endpoints are local to the selected individual partition. Expression
    is read only when ``include_target=True`` and the requested gene/individual
    combination has an explicitly exported label table.
    """
    m = _metadata(panel)
    gene_id = str(gene_id)
    if gene_id not in m["gene_ids"]:
        raise KeyError(f"Unknown gene: {gene_id}")
    sample_ids = _ids(m, "individual", individual_split)
    sample_lookup = {s: i for i, s in enumerate(m["sample_ids"])}
    indices = np.asarray([sample_lookup[s] for s in sample_ids], dtype=np.int64)
    with np.load(m["_root"] / m.get("gene_directory", "genes") / f"{gene_id}.npz",
                 allow_pickle=False) as z:
        result = {"gene_id": gene_id, "sample_ids": np.asarray(sample_ids),
                  "variant_features": z["variant_features"].copy(),
                  "dosage": z["dosage"][indices],
                  "personal": z["personal"][indices], "context": z["context"].copy(),
                  "regulatory_scaled": z["regulatory_scaled"][indices]}
        edge_key = f"edge_index_{individual_split}"
        if edge_key not in z.files:
            raise ValueError(f"No saved graph for individual split {individual_split!r}")
        result["edge_index"] = z[edge_key].copy()
        for key in ("variant_keys", "train_dosage_mean", "allele_annotations"):
            if key in z.files:
                result[key] = z[key].copy()
    if include_target:
        candidates = [x for x in m.get("label_tables", [])
                      if x["individual_split"] == individual_split and gene_id in _ids(m, "gene", x["gene_split"])]
        if len(candidates) != 1:
            raise ValueError(f"No exported expression table for {gene_id}/{individual_split}; "
                             "use include_target=False for inference")
        label_path = candidates[0]["path"]
        cache = m.setdefault("_label_cache", {})
        if label_path not in cache:
            with np.load(m["_root"] / label_path, allow_pickle=False) as labels:
                cache[label_path] = {key: labels[key].copy() for key in labels.files}
        labels = cache[label_path]
        row = labels["gene_ids"].astype(str).tolist().index(gene_id)
        if labels["sample_ids"].astype(str).tolist() != sample_ids:
            raise ValueError("Expression and feature sample orders differ")
        result["target"] = labels["target"][row].copy()
    return result


def iter_gene_batches(panel, gene_split, individual_split=None, *, include_target=True):
    """Yield gene dictionaries in the saved split order, one gene per batch."""
    m = _metadata(panel)
    if individual_split is None:
        individual_split = gene_split
    for gene in _ids(m, "gene", gene_split):
        yield load_gene(m, gene, individual_split, include_target=include_target)


def load_parent_predictions(panel, gene_split="train", individual_split="train"):
    """Read the frozen three-member GenePERC-base prediction table, if present."""
    m = _metadata(panel)
    records = [r for r in m.get("parent_prediction_tables", [])
               if r["gene_split"] == gene_split and r["individual_split"] == individual_split]
    if len(records) != 1:
        raise ValueError("No frozen parent prediction table for the requested partitions")
    with np.load(m["_root"] / records[0]["path"], allow_pickle=False) as z:
        return {key: z[key].copy() for key in z.files}
