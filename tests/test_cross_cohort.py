from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from geneperc.cross_cohort import (
    CohortPredictions, analyze_cross_cohort, load_cohort, sensitivity_rows,
    within_population_center,
)


ROOT = Path(__file__).resolve().parents[1]


def test_center_predictions_and_expression_separately_by_population():
    labels = np.array(["A", "B", "A", "B"])
    expression = np.array([[11., 101., 15., 107.], [21., 201., 23., 205.]])
    predictions = np.stack([expression + 100, expression * 2 - 30])
    original = predictions.copy()
    centered_y = within_population_center(expression, labels)
    centered_p = within_population_center(predictions, labels)
    np.testing.assert_array_equal(centered_y, [[-2, -3, 2, 3], [-1, -2, 1, 2]])
    np.testing.assert_array_equal(centered_p, np.stack([centered_y, centered_y * 2]))
    np.testing.assert_array_equal(predictions, original)


def test_exclusions_use_only_geuvadis_gain_with_gene_id_tie_break():
    genes = np.array(["C", "B", "A", "D", "E"])
    geu_gain = np.array([.2, .5, .5, -.1, 0.])
    mage_gain = np.array([100., -10., -20., 2., 1.])
    rows, excluded = sensitivity_rows(genes, geu_gain, mage_gain, "pooled", (0, 1, 2))
    assert excluded == {"0": [], "1": ["A"], "2": ["A", "B"]}
    assert [row["genes"] for row in rows] == [5, 4, 3]
    # C is largest in MAGE, but is never excluded by the GEUVADIS-only rule.
    assert all("C" not in values for values in excluded.values())


def test_loader_selects_models_by_id_and_rejects_duplicate_donors(tmp_path):
    prediction = np.arange(24, dtype=float).reshape(2, 3, 4)
    values = {"gene_ids": ["g1", "g2", "g3"], "sample_ids": ["s1", "s2", "s3", "s4"],
              "model_ids": ["GenePERC", "GenePERC-base"], "prediction": prediction,
              "target": prediction[0], "populations": ["A", "A", "B", "B"]}
    path = tmp_path / "predictions.npz"
    np.savez(path, **values)
    loaded = load_cohort(path, require_populations=True)
    np.testing.assert_array_equal(loaded.prediction, prediction[::-1])
    values["sample_ids"] = ["s1", "s1", "s3", "s4"]
    np.savez(path, **values)
    with pytest.raises(ValueError, match="unique IDs"):
        load_cohort(path)


def test_gene_and_donor_permutations_preserve_aligned_cross_cohort_results():
    geu = load_cohort(ROOT / "results/predictions/geuvadis_regulatory_correction.npz")
    mage = load_cohort(ROOT / "results/predictions/mage_regulatory_correction.npz",
                       require_populations=True)
    expected, _, expected_statistics, _ = analyze_cross_cohort(geu, mage)
    # Deliberately reorder all axes, maintaining each archive's ID-to-value links.
    permuted_geu = CohortPredictions(geu.gene_ids[::-1], geu.sample_ids[::-1],
                                    geu.prediction[:, ::-1, ::-1], geu.target[::-1, ::-1])
    permuted_mage = CohortPredictions(mage.gene_ids[::-1], mage.sample_ids[::-1],
                                     mage.prediction[:, ::-1, ::-1], mage.target[::-1, ::-1],
                                     mage.populations[::-1])
    actual, _, statistics, _ = analyze_cross_cohort(permuted_geu, permuted_mage)
    expected = expected.set_index("gene_id").sort_index()
    actual = actual.set_index("gene_id").sort_index()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(statistics.Spearman_rho,
                               expected_statistics.Spearman_rho, rtol=0, atol=1e-14)


def test_recomputes_all_published_figure4_gains_and_eight_statistics():
    geu = load_cohort(ROOT / "results/predictions/geuvadis_regulatory_correction.npz")
    mage = load_cohort(ROOT / "results/predictions/mage_regulatory_correction.npz",
                       require_populations=True)
    _, gains, statistics, metadata = analyze_cross_cohort(geu, mage)
    expected = pd.read_csv(ROOT / "paper/source_data/fig4/correction_gains.csv",
                           float_precision="round_trip")
    keys = ["panel", "gene_id"]
    expected = expected.set_index(keys).sort_index()
    gains = gains.set_index(keys).sort_index()
    assert gains.index.equals(expected.index)
    np.testing.assert_allclose(gains, expected, rtol=0, atol=1e-12)
    expected_statistics = pd.read_csv(ROOT / "results/metrics/cross_cohort_gain_consistency.csv",
                                      float_precision="round_trip")
    keys = ["MAGE_processing", "excluded_top_GEUVADIS_genes", "genes"]
    expected_statistics = expected_statistics.set_index(keys).sort_index()
    statistics = statistics.set_index(keys).sort_index()
    assert statistics.index.equals(expected_statistics.index)
    np.testing.assert_allclose(statistics, expected_statistics, rtol=0, atol=1e-14)
    assert metadata["shared_genes"] == 116
    assert metadata["MAGE_individuals"] == 638
