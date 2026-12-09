"""Matched annotation permutations and TRAIN-only residual refitting (Fig. 3F).

The inputs are the released processed panel, fixed base predictions, and hg19
gene coordinates. Annotation inference and sequence-model training are not run.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .data import load_parent_predictions, panel_metadata
from .inference import gene_pearson
from .training import fit_correction


PRIMARY_CUTOFFS = np.array([.01, .05, .1, .2, .5, .8, .9, .95, .99])
TIGHT_CUTOFFS = np.array(sorted({.01, .02, .98, .99, *[i / 20 for i in range(1, 20)]}))
FAMILIES = ("primary", "tight", "identity_only")


def family_seeds(family):
    if family not in FAMILIES:
        raise ValueError(f"Unknown permutation family: {family}")
    start = 2026111521 if family == "identity_only" else 2026111501
    return list(range(start, start + 20))


def read_gene_tss(path):
    """Read region_id (or gene_id) and integer tss_hg19 columns from TSV/CSV."""
    with Path(path).open() as stream:
        delimiter = "\t" if "\t" in stream.readline() else ","
        stream.seek(0)
        reader = csv.DictReader(stream, delimiter=delimiter)
        fields = reader.fieldnames or []
        key = "region_id" if "region_id" in fields else "gene_id"
        if key not in fields or "tss_hg19" not in fields:
            raise ValueError("Gene metadata requires region_id/gene_id and tss_hg19 columns")
        result = {}
        for row in reader:
            gene, coordinate = str(row[key]), float(row["tss_hg19"])
            if gene in result or not np.isfinite(coordinate) or coordinate != int(coordinate):
                raise ValueError(f"Duplicate gene or invalid hg19 TSS: {gene}")
            result[gene] = int(coordinate)
    return result


def matching_strata(variant_keys, dosage_train, tss_hg19, chrom_available,
                    eagle_available, family="primary"):
    """Match class, TRAIN ALT frequency, signed 2-kb distance and availability.

    Variant rows retain their catalog order; frequency bins use NumPy digitize's
    default right=False, as in the original experiment.
    """
    if family not in FAMILIES:
        raise ValueError(f"Unknown permutation family: {family}")
    dose = np.asarray(dosage_train)
    keys = np.asarray(variant_keys).astype(str)
    if dose.ndim != 2 or dose.shape[1] != len(keys) or not len(dose):
        raise ValueError("Expected TRAIN dosage [people, variants] aligned with variant keys")
    if not np.isfinite(dose).all() or not np.isin(dose, [0, 1, 2]).all():
        raise ValueError("Concrete-ALT dosage must contain only 0, 1 and 2")
    ca, ea = np.asarray(chrom_available, bool), np.asarray(eagle_available, bool)
    if ca.shape != keys.shape or ea.shape != keys.shape:
        raise ValueError("Availability masks must align with the variant keys")
    parts = [key.rsplit(":", 2) for key in keys]
    try:
        positions = np.array([int(part[0].rsplit(":", 1)[-1]) for part in parts])
        classes = np.array([0 if len(ref) == len(alt) == 1 else 1 if len(alt) > len(ref)
                            else 2 if len(alt) < len(ref) else 3 for _, ref, alt in parts])
    except (ValueError, IndexError) as exc:
        raise ValueError("Variant keys must end in position:REF:ALT") from exc
    frequency = dose.mean(axis=0, dtype=np.float64) / 2
    cutoffs = PRIMARY_CUTOFFS if family == "primary" else TIGHT_CUTOFFS
    polymorphic = dose.max(axis=0) != dose.min(axis=0)
    return np.column_stack((classes, np.digitize(frequency, cutoffs),
                            (positions - int(tss_hg19)) // 2000, ca, ea,
                            polymorphic)).astype(np.int32)


def matched_mapping(strata, seed, gene_id):
    """Deterministic cycle within each stratum; singletons retain their row."""
    strata = np.asarray(strata)
    if strata.ndim != 2 or strata.shape[1] != 6:
        raise ValueError("Expected six matching columns")
    seed64 = int.from_bytes(hashlib.sha256(f"{int(seed)}:{gene_id}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed64)
    mapping = np.arange(len(strata))
    bins = {}
    for index, row in enumerate(strata):
        bins.setdefault(tuple(row), []).append(index)
    for indices in bins.values():
        if len(indices) > 1:
            order = rng.permutation(indices)
            mapping[order] = np.roll(order, 1)
    return mapping


def permuted_annotations(phi, eagle_ref, mapping, family):
    """Move complete B44 rows or EAGLE5 only, preserving the other blocks."""
    phi = np.asarray(phi, dtype=np.float64)
    mapping = np.asarray(mapping)
    if phi.ndim != 2 or phi.shape[1] != 44 or mapping.shape != (len(phi),):
        raise ValueError("Expected annotations [variants,44] and an aligned mapping")
    if not np.array_equal(np.sort(mapping), np.arange(len(phi))):
        raise ValueError("Mapping must be a permutation of variant row indices")
    if family in ("primary", "tight"):
        return phi[mapping]
    if family != "identity_only":
        raise ValueError(f"Unknown permutation family: {family}")
    eagle = np.asarray(eagle_ref, dtype=np.float64)
    if eagle.shape != (len(phi), 5):
        raise ValueError("Expected EAGLE scores [variants,5]")
    result = phi.copy()
    result[:, 6:36] = (eagle[mapping, :, None] * phi[:, None, :6]).reshape(len(phi), 30)
    return result


def _normalize(raw, rms):
    # Both float32 storage boundaries are part of the original feature pipeline.
    return (np.asarray(raw, np.float32).astype(np.float64) / rms).astype(np.float32)


def _load_annotations(metadata, gene, train_indices):
    path = metadata["_root"] / metadata.get("gene_directory", "genes") / f"{gene}.npz"
    with np.load(path, allow_pickle=False) as source:
        values = {key: source[key].copy() for key in
                  ("variant_keys", "dosage", "allele_annotations", "eagle_ref",
                   "chrom_available", "eagle_available", "train_dosage_mean",
                   "regulatory_scaled")}
    dose = values["dosage"]
    mean = dose[train_indices].mean(axis=0, dtype=np.float64)
    if not np.array_equal(mean, values["train_dosage_mean"]):
        raise ValueError(f"Saved TRAIN dosage mean differs for {gene}")
    if values["allele_annotations"].shape != (dose.shape[1], 44):
        raise ValueError(f"Annotation and dosage alignment differs for {gene}")
    values["centered_dosage"] = dose.astype(np.float64) - mean
    values["eagle_ref"] = np.where(values["eagle_available"][:, None], values["eagle_ref"], 0.)
    return values


def _ordered_prediction(metadata, split):
    table = load_parent_predictions(metadata, split, split)
    genes, people = metadata["gene_splits"][split], metadata["individual_splits"][split]
    if table["gene_ids"].astype(str).tolist() != genes or table["sample_ids"].astype(str).tolist() != people:
        raise ValueError(f"Frozen base prediction order differs from {split} features")
    prediction = table["prediction"].astype(np.float64)
    if prediction.shape != (len(table["seeds"]), len(genes), len(people)) or not np.isfinite(prediction).all():
        raise ValueError(f"Invalid frozen base predictions for {split}")
    records = [row for row in metadata["label_tables"]
               if row["gene_split"] == split and row["individual_split"] == split]
    if len(records) != 1:
        raise ValueError(f"Expected one {split}/{split} expression table")
    with np.load(metadata["_root"] / records[0]["path"], allow_pickle=False) as labels:
        if labels["gene_ids"].astype(str).tolist() != genes or labels["sample_ids"].astype(str).tolist() != people:
            raise ValueError(f"Expression order differs from {split} features")
        target = labels["target"].copy()
    if target.shape != prediction.shape[1:] or not np.isfinite(target).all():
        raise ValueError(f"Invalid expression labels for {split}")
    return prediction, target, table["seeds"].astype(int)


def run_permutations(panel, gene_metadata, output_dir, *, families=FAMILIES,
                     repeats=20, batch_size=5):
    """Recompute Fig. 3F from fixed variant annotations and TRAIN residuals.

    Default: three prespecified families, 20 seeds each. ``repeats`` can be
    reduced for a smoke run; no mappings or hyperparameters are selected using
    test performance. Memory is roughly batch_size*genes*TRAIN_people*44*4 bytes.
    """
    families = tuple(families)
    if not families or len(set(families)) != len(families) or any(f not in FAMILIES for f in families):
        raise ValueError(f"Choose unique families from {FAMILIES}")
    if isinstance(repeats, bool) or not 1 <= repeats <= 20 or batch_size < 1:
        raise ValueError("repeats must be 1..20 and batch_size must be positive")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "permutations.csv").exists():
        raise FileExistsError("Output already contains permutations.csv; choose a new output directory")
    (output / "models").mkdir(exist_ok=True)
    metadata, tss = panel_metadata(panel), read_gene_tss(gene_metadata)
    train_genes, test_genes = (metadata["gene_splits"][s] for s in ("train", "test"))
    missing = set(train_genes + test_genes) - tss.keys()
    if missing:
        raise ValueError(f"Missing hg19 TSS for {len(missing)} genes: {sorted(missing)[:3]}")
    people = metadata["sample_ids"]
    train_indices, test_indices = [np.array([people.index(p) for p in metadata["individual_splits"][s]])
                                    for s in ("train", "test")]
    parents, target, member_seeds = _ordered_prediction(metadata, "train")
    if not np.array_equal(member_seeds, [41, 42, 43]):
        raise ValueError("The paper permutation analysis requires base member seeds 41, 42, 43")
    original_rms = np.asarray(metadata["train_rms"], np.float64)
    if original_rms.shape != (44,) or not np.isfinite(original_rms).all() or (original_rms <= 0).any():
        raise ValueError("Expected 44 positive TRAIN RMS values")
    began, rows, summaries = time.monotonic(), [], []
    for family in families:
        seeds = family_seeds(family)[:repeats]
        for offset in range(0, len(seeds), batch_size):
            batch_seeds = seeds[offset:offset + batch_size]
            raw = np.empty((len(batch_seeds), len(train_genes), len(train_indices), 44), np.float32)
            squares = np.zeros((len(batch_seeds), 44), np.float64)
            unchanged = np.empty(raw.shape[1:], np.float32) if family == "identity_only" else None
            moved, possible = np.zeros(len(batch_seeds), np.int64), 0
            for gi, gene in enumerate(train_genes):
                values = _load_annotations(metadata, gene, train_indices)
                strata = matching_strata(values["variant_keys"], values["dosage"][train_indices], tss[gene],
                                         values["chrom_available"], values["eagle_available"], family)
                mappings = [matched_mapping(strata, seed, gene) for seed in batch_seeds]
                phi = np.concatenate([permuted_annotations(values["allele_annotations"], values["eagle_ref"],
                                                          mapping, family) for mapping in mappings], axis=1)
                pooled = (values["centered_dosage"][train_indices] @ phi).reshape(len(train_indices), len(batch_seeds), 44)
                raw[:, gi] = pooled.transpose(1, 0, 2)
                squares += np.square(pooled).sum(axis=0)
                moved += [np.count_nonzero(mapping != np.arange(len(mapping))) for mapping in mappings]
                possible += len(strata)
                if unchanged is not None:
                    unchanged[gi] = values["regulatory_scaled"][train_indices]
                if (gi + 1) % 100 == 0:
                    print(f"{family} seeds {batch_seeds[0]}..{batch_seeds[-1]} TRAIN {gi + 1}/{len(train_genes)}", flush=True)
            rms = np.sqrt(squares / (len(train_genes) * len(train_indices)))
            rms = np.where(rms > 1e-12, rms, 1.)
            fitted = []
            for index, seed in enumerate(batch_seeds):
                if unchanged is None:
                    features = _normalize(raw[index], rms[index])
                else:
                    rms[index, :6], rms[index, 36:] = original_rms[:6], original_rms[36:]
                    features = unchanged.copy()
                    features[:, :, 6:36] = _normalize(raw[index, :, :, 6:36], rms[index, 6:36])
                result = fit_correction(features, target, parents, penalties=(.01, 0., 0.))
                fitted.append(result["beta_members"])
                np.savez_compressed(output / "models" / f"{family}_{seed}.npz", **result,
                                    rms=rms[index], seeds=member_seeds, permutation_seed=np.asarray(seed),
                                    null_family=np.asarray(family))
            del raw, unchanged, features
            # Test RNA is first opened after all mappings in this batch have been fitted.
            test_parent, test_target, test_seeds = _ordered_prediction(metadata, "test")
            if not np.array_equal(test_seeds, member_seeds):
                raise ValueError("TRAIN and test base member seeds differ")
            prediction = np.empty((len(batch_seeds), len(test_genes), len(test_indices)))
            for gi, gene in enumerate(test_genes):
                values = _load_annotations(metadata, gene, train_indices)
                strata = matching_strata(values["variant_keys"], values["dosage"][train_indices], tss[gene],
                                         values["chrom_available"], values["eagle_available"], family)
                for index, seed in enumerate(batch_seeds):
                    mapping = matched_mapping(strata, seed, gene)
                    phi = permuted_annotations(values["allele_annotations"], values["eagle_ref"], mapping, family)
                    x = _normalize(values["centered_dosage"][test_indices] @ phi, rms[index])
                    if family == "identity_only":
                        x[:, :6] = values["regulatory_scaled"][test_indices, :6]
                        x[:, 36:] = values["regulatory_scaled"][test_indices, 36:]
                    prediction[index, gi] = (test_parent[:, gi] + (x.astype(np.float64) @ fitted[index].T).T).mean(axis=0)
            correlations = gene_pearson(prediction, np.broadcast_to(test_target, prediction.shape))
            if not np.isfinite(correlations).all():
                raise ValueError("At least one test gene has an undefined Pearson correlation")
            for index, seed in enumerate(batch_seeds):
                median = float(np.median(correlations[index]))
                rows.append({"panel": "F", "group": family, "permutation_seed": seed, "median_gene_Pearson": median})
                np.savez_compressed(output / "models" / f"{family}_{seed}_predictions.npz",
                                    ensemble_prediction=prediction[index], gene_pearson=correlations[index],
                                    gene_ids=np.asarray(test_genes), sample_ids=np.asarray(metadata["individual_splits"]["test"]))
                print(f"{family} seed={seed} median_Pearson={median:.12g}", flush=True)
            summaries.append({"family": family, "seeds": batch_seeds, "TRAIN_variant_rows": possible,
                              "TRAIN_moved_rows": moved.tolist()})
    with (output / "permutations.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {"complete": True, "families": families, "repeats_per_family": repeats,
              "training_genes": len(train_genes), "training_individuals": len(train_indices),
              "test_genes": len(test_genes), "test_individuals": len(test_indices),
              "member_seeds": member_seeds.tolist(), "penalties": [.01, 0., 0.],
              "distance_bin_bp": 2000, "fit_scope": "TRAIN genes and TRAIN individuals only",
              "test_used_for_selection": False, "mapping_diagnostics": summaries,
              "seconds": time.monotonic() - began,
              "family_summary": {family: {"mean": float(np.mean([r["median_gene_Pearson"] for r in rows if r["group"] == family])),
                    "sample_sd": float(np.std([r["median_gene_Pearson"] for r in rows if r["group"] == family], ddof=1)) if repeats > 1 else None}
                    for family in families}}
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
