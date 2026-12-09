from pathlib import Path

import numpy as np
import pytest
import torch

from geneperc.inference import GenePERCEnsemble, canonical_inputs, gene_pearson
from geneperc.model import GenePERCModel

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)


def example():
    with np.load(ROOT / "examples/example_input.npz", allow_pickle=False) as z:
        return {key: z[key].copy() for key in z.files}


def test_locked_three_member_prediction():
    """Release heads must reproduce the independently locked test-gene output."""
    model = GenePERCEnsemble(ROOT / "models")
    actual = model.predict(example())
    with np.load(ROOT / "examples/example_prediction.npz", allow_pickle=False) as locked:
        for key in ("parent_prediction", "member_prediction", "ensemble_prediction"):
            np.testing.assert_allclose(actual[key], locked[key], atol=1e-5, rtol=0)
    assert model.seeds == [41, 42, 43]
    assert all(not parameter.requires_grad for member in model.models for parameter in member.parameters())


def test_zero_correction_degenerates_to_base_without_expression():
    values = example()
    values.pop("target", None)
    values["regulatory_scaled"] = np.zeros((len(values["dosage"]), 44))
    model = GenePERCEnsemble(ROOT / "models")
    result = model.predict(values)
    np.testing.assert_array_equal(result["member_prediction"], result["base_prediction"])
    np.testing.assert_array_equal(result["ensemble_prediction"], result["base_ensemble_prediction"])
    values.pop("regulatory_scaled")
    values.pop("B44_scaled", None)
    np.testing.assert_array_equal(model.predict(values, base_only=True)["ensemble_prediction"], result["ensemble_prediction"])
    with pytest.raises(ValueError, match="requires regulatory_scaled"):
        model.predict(values)


def test_node_prediction_and_edge_antisymmetry():
    batch = canonical_inputs(example())
    for architecture in ("node", "edge"):
        torch.manual_seed(42)
        model = GenePERCModel(architecture)
        assert sum(p.numel() for p in model.parameters()) == 42913
        out = model(batch)
        assert abs(float(out["node_scores"].mean())) < 1e-6
        reversed_batch = {**batch, "edge_index": batch["edge_index"].flip(0)}
        reversed_batch.pop("graph_sha256", None)
        reversed_out = model(reversed_batch)
        torch.testing.assert_close(reversed_out["edge_delta"], -out["edge_delta"], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(reversed_out["node_scores"], out["node_scores"], atol=1e-5, rtol=1e-5)


def test_fractional_mean_imputed_dosage_is_valid():
    values = example()
    values["dosage"] = values["dosage"].astype(np.float32)
    values["dosage"][0, 0] = 0.37
    canonical_inputs(values)
    values["dosage"][0, 0] = 2.1
    with pytest.raises(ValueError, match="dosage must lie"):
        canonical_inputs(values)


def test_gene_pearson_preserves_sign_and_handles_constants():
    result = gene_pearson(np.array([[1, 2, 3], [3, 2, 1], [1, 1, 1]]), np.array([[4, 5, 6]] * 3))
    np.testing.assert_allclose(result[:2], [1, -1])
    assert np.isnan(result[2])
