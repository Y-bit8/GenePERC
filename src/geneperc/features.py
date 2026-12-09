"""Construction of the fixed 44-dimensional regulatory representation.

Inputs are variant-aligned annotation arrays, not an annotation-model checkpoint.
Only training genotype means and the saved training RMS are used at inference.
"""
from __future__ import annotations

import numpy as np


def allele_annotations(chrom_features, eagle_ref, chrom_available, eagle_available,
                       promoter_weight, enhancer_weight):
    """Return Chrom6, REF5 x Chrom6 and linked8 in that order (V x 44).

    ``chrom_features`` contains six REF descriptors followed by their six ALT
    changes. ``eagle_ref`` contains five REF regulatory-state probabilities.
    An unavailable annotation contributes zero to its corresponding block.
    """
    chrom = np.asarray(chrom_features, dtype=np.float64)
    ref = np.asarray(eagle_ref, dtype=np.float64)
    if chrom.ndim != 2 or chrom.shape[1] != 12:
        raise ValueError("chrom_features must have shape (variants, 12)")
    n = len(chrom)
    if ref.shape != (n, 5):
        raise ValueError("eagle_ref must have shape (variants, 5)")
    ca = np.asarray(chrom_available, dtype=bool)
    ea = np.asarray(eagle_available, dtype=bool)
    promoter = np.asarray(promoter_weight, dtype=np.float64)
    enhancer = np.asarray(enhancer_weight, dtype=np.float64)
    if any(x.shape != (n,) for x in (ca, ea, promoter, enhancer)):
        raise ValueError("Availability masks and link weights must have length variants")
    if not all(np.isfinite(x).all() for x in (chrom, ref, promoter, enhancer)):
        raise ValueError("Annotations must be finite, including masked entries")
    delta = np.where(ca[:, None], chrom[:, 6:], 0.)
    context = np.where((ca & ea)[:, None], ref, 0.)
    interaction = (context[:, :, None] * delta[:, None, :]).reshape(n, 30)
    linked_signal = np.stack((chrom[:, 6], np.abs(chrom[:, 6]),
                              chrom[:, 11], chrom[:, 0]), axis=1)
    linked_signal[~ca] = 0.
    return np.concatenate((delta, interaction, linked_signal * promoter[:, None],
                           linked_signal * enhancer[:, None]), axis=1)


def aggregate_regulatory(dosage, annotations, train_dosage_mean, train_rms,
                         *, storage_rounding=True):
    """Aggregate each ALT's centered dose, then apply the saved training RMS.

    The default reproduces the paper cache: raw burdens are stored as float32
    before RMS scaling, and scaled features are also stored as float32. Set
    ``storage_rounding=False`` for a float64 calculation without storage rounding.
    Neither operation fits means, RMS values or expression coefficients.
    """
    dose = np.asarray(dosage)
    phi = np.asarray(annotations, dtype=np.float64)
    mean = np.asarray(train_dosage_mean, dtype=np.float64)
    rms = np.asarray(train_rms, dtype=np.float64)
    if dose.ndim != 2 or phi.shape != (dose.shape[1], 44):
        raise ValueError("Expected dosage (people, variants) and annotations (variants, 44)")
    if mean.shape != (dose.shape[1],) or rms.shape != (44,):
        raise ValueError("Expected one training mean per variant and 44 training RMS values")
    if not np.isfinite(dose).all() or (dose < 0).any() or (dose > 2).any():
        raise ValueError("Concrete-ALT dosage must be finite and between 0 and 2")
    if not all(np.isfinite(x).all() for x in (phi, mean, rms)) or (rms <= 0).any():
        raise ValueError("Training statistics and annotations must be finite; RMS must be positive")
    raw = (dose.astype(np.float64) - mean[None, :]) @ phi
    if storage_rounding:
        return (raw.astype(np.float32).astype(np.float64) / rms).astype(np.float32)
    return raw / rms


def regulatory_features(chrom_features, eagle_ref, chrom_available, eagle_available,
                        promoter_weight, enhancer_weight, dosage,
                        train_dosage_mean, train_rms, *, storage_rounding=True):
    """Convenience composition of :func:`allele_annotations` and aggregation."""
    phi = allele_annotations(chrom_features, eagle_ref, chrom_available,
                             eagle_available, promoter_weight, enhancer_weight)
    return aggregate_regulatory(dosage, phi, train_dosage_mean, train_rms,
                                 storage_rounding=storage_rounding)


# Explicit aliases used by preparation code and external callers.
build_allele_features = allele_annotations
build_regulatory_annotations = allele_annotations
aggregate_regulatory_features = aggregate_regulatory
