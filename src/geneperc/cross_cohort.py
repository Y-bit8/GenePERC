"""Gene-level regulatory correction gains across GEUVADIS and MAGE."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


MODEL_IDS = ("GenePERC-base", "GenePERC")


@dataclass(frozen=True)
class CohortPredictions:
    """Aligned predictions in model x gene x donor order."""

    gene_ids: np.ndarray
    sample_ids: np.ndarray
    prediction: np.ndarray
    target: np.ndarray
    populations: np.ndarray | None = None


def _identifiers(values, name):
    values = np.asarray(values).astype(str)
    if values.ndim != 1 or len(values) != len(set(values)):
        raise ValueError(f"{name} must be a one-dimensional array of unique IDs")
    if not len(values) or np.any(np.char.str_len(values) == 0):
        raise ValueError(f"{name} cannot be empty")
    return values


def load_cohort(path: Path, *, require_populations=False) -> CohortPredictions:
    """Load published prediction arrays, selecting named models rather than positions."""
    with np.load(path, allow_pickle=False) as arrays:
        genes = _identifiers(arrays["gene_ids"], "gene_ids")
        samples = _identifiers(arrays["sample_ids"], "sample_ids")
        models = _identifiers(arrays["model_ids"], "model_ids")
        prediction = np.asarray(arrays["prediction"], dtype=np.float64)
        target = np.asarray(arrays["target"], dtype=np.float64)
        if prediction.shape != (len(models), len(genes), len(samples)):
            raise ValueError("prediction must have shape (models, genes, samples)")
        if target.shape != (len(genes), len(samples)):
            raise ValueError("target must have shape (genes, samples)")
        if not np.isfinite(prediction).all() or not np.isfinite(target).all():
            raise ValueError("prediction and target must contain only finite values")
        missing = set(MODEL_IDS) - set(models)
        if missing:
            raise ValueError(f"Missing required models: {sorted(missing)}")
        prediction = prediction[[list(models).index(model) for model in MODEL_IDS]]
        populations = None
        if "populations" in arrays:
            populations = np.asarray(arrays["populations"]).astype(str)
            if populations.shape != (len(samples),) or np.any(populations == ""):
                raise ValueError("populations must contain one nonempty label per sample")
        if require_populations and populations is None:
            raise ValueError("MAGE analysis requires populations aligned with sample_ids")
    return CohortPredictions(genes, samples, prediction, target, populations)


def gene_pearson(prediction, target):
    """Pearson correlation over donors, preserving leading model/gene axes."""
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if prediction.shape[-2:] != target.shape or target.ndim != 2 or target.shape[-1] < 2:
        raise ValueError("Pearson calculation requires matched gene x donor arrays")
    p = prediction - prediction.mean(axis=-1, keepdims=True)
    y = target - target.mean(axis=-1, keepdims=True)
    denominator = np.sqrt(np.sum(p * p, axis=-1) * np.sum(y * y, axis=-1))
    if np.any(denominator == 0):
        raise ValueError("Pearson correlation is undefined for a constant gene vector")
    return np.sum(p * y, axis=-1) / denominator


def within_population_center(values, populations):
    """Remove each ancestry mean separately for every model and gene."""
    values = np.asarray(values, dtype=np.float64)
    populations = np.asarray(populations).astype(str)
    if populations.shape != (values.shape[-1],):
        raise ValueError("Population labels must match the donor axis")
    centered = values.copy()
    for population in np.unique(populations):
        selected = populations == population
        centered[..., selected] -= values[..., selected].mean(axis=-1, keepdims=True)
    return centered


def sensitivity_rows(genes, geuvadis_gain, mage_gain, processing, exclusions=(0, 1, 5, 10)):
    """Exclude genes ranked by GEUVADIS gain alone; gene ID resolves exact ties."""
    genes = np.asarray(genes).astype(str)
    geuvadis_gain = np.asarray(geuvadis_gain, dtype=float)
    mage_gain = np.asarray(mage_gain, dtype=float)
    if genes.shape != geuvadis_gain.shape or genes.shape != mage_gain.shape:
        raise ValueError("Gene IDs and gain vectors must have matching shapes")
    ranked = np.lexsort((genes, -geuvadis_gain))
    rows, removed = [], {}
    for count in exclusions:
        if count < 0 or len(genes) - count < 3:
            raise ValueError("Each exclusion must leave at least three shared genes")
        kept = ranked[count:]
        rho = float(spearmanr(geuvadis_gain[kept], mage_gain[kept]).statistic)
        if not np.isfinite(rho):
            raise ValueError("Spearman correlation is undefined for the selected gains")
        rows.append({"MAGE_processing": processing,
                     "excluded_top_GEUVADIS_genes": int(count), "genes": len(kept),
                     "Spearman_rho": rho})
        removed[str(count)] = genes[ranked[:count]].tolist()
    return rows, removed


def analyze_cross_cohort(geuvadis: CohortPredictions, mage: CohortPredictions,
                         exclusions=(0, 1, 5, 10)):
    """Recompute Figure 4 from full/base predictions and measured expression.

    Cohorts have independent donor sets. Predictions and targets inside each
    archive share the explicit sample_ids order; shared genes are joined by ID.
    Ensemble predictions are supplied as averages, never averages of correlations.
    """
    if set(geuvadis.sample_ids) & set(mage.sample_ids):
        raise ValueError("GEUVADIS and independent MAGE donor IDs must not overlap")
    if mage.populations is None:
        raise ValueError("MAGE population labels are required")
    mage_index = {gene: index for index, gene in enumerate(mage.gene_ids)}
    gi = np.array([index for index, gene in enumerate(geuvadis.gene_ids) if gene in mage_index])
    if len(gi) < 3:
        raise ValueError("At least three shared genes are required")
    genes = geuvadis.gene_ids[gi]
    mi = np.array([mage_index[gene] for gene in genes])
    geu_r = gene_pearson(geuvadis.prediction[:, gi], geuvadis.target[gi])
    geu_gain = geu_r[1] - geu_r[0]
    wide = {"gene_id": genes, "GEUVADIS_base_Pearson": geu_r[0],
            "GEUVADIS_GenePERC_Pearson": geu_r[1], "GEUVADIS_correction_gain": geu_gain}
    summary, long_rows, group_metadata = [], [], {}
    pooled = (mage.prediction[:, mi], mage.target[mi])
    centered = tuple(within_population_center(values, mage.populations) for values in pooled)
    for letter, group, (prediction, target) in (
        ("A", "pooled", pooled), ("B", "pooled_population_demeaned", centered)
    ):
        mage_r = gene_pearson(prediction, target)
        mage_gain = mage_r[1] - mage_r[0]
        prefix = "MAGE" if group == "pooled" else "MAGE_within_ancestry_centered"
        wide[f"{prefix}_base_Pearson"] = mage_r[0]
        wide[f"{prefix}_GenePERC_Pearson"] = mage_r[1]
        wide[f"{prefix}_correction_gain"] = mage_gain
        long_rows.extend({"panel": letter, "gene_id": gene, "GEUVADIS_gain": float(x),
                          "MAGE_gain": float(y)} for gene, x, y in zip(genes, geu_gain, mage_gain))
        rows, removed = sensitivity_rows(genes, geu_gain, mage_gain, group, exclusions)
        summary.extend(rows)
        group_metadata[group] = {"excluded_gene_ids": removed}
    metadata = {
        "models": list(MODEL_IDS), "shared_genes": len(genes),
        "GEUVADIS_individuals": len(geuvadis.sample_ids), "MAGE_individuals": len(mage.sample_ids),
        "MAGE_population_counts": {group: int(np.sum(mage.populations == group))
                                   for group in np.unique(mage.populations)},
        "gain_definition": "Pearson(GenePERC, measured) - Pearson(GenePERC-base, measured)",
        "centering": "Subtract the within-population mean separately from each model prediction and measured expression before pooled Pearson calculation.",
        "exclusion_order": "Descending GEUVADIS correction gain; exact ties ordered by gene ID.",
        "groups": group_metadata,
    }
    return pd.DataFrame(wide), pd.DataFrame(long_rows), pd.DataFrame(summary), metadata
