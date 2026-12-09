import json

import numpy as np
import pytest
import torch

import geneperc.training as training
from geneperc.inference import GenePERCEnsemble
from geneperc.model import GenePERCModel


def toy_batch(gene="train_gene", target_sign=1):
    rng = np.random.default_rng(42)
    return {"gene_id": gene, "variant_features": rng.normal(size=(3, 18)).astype(np.float32),
            "dosage": np.array([[0, 0, 1], [0, 1, 1], [1, 1, 0], [2, 1, 2]], dtype=np.uint8),
            "personal": rng.normal(size=(4, 128)).astype(np.float32),
            "context": rng.normal(size=128).astype(np.float32),
            "edge_index": np.array([[0, 0, 0, 1, 1, 2], [1, 2, 3, 2, 3, 3]], dtype=np.int64),
            "target": np.array([0.0, 1.0, -0.5, 2.0], dtype=np.float32) * target_sign}


def test_training_step_and_validation_selection_never_open_test(monkeypatch, tmp_path):
    """Run the actual optimizer/save path; loaders reject held-out access."""
    metadata = {"gene_splits": {"train": ["training_gene"], "validation": ["validation_gene"], "test": ["poison_test"]}}
    accesses = []
    monkeypatch.setattr(training, "panel_metadata", lambda _: metadata)

    def load_gene(panel, gene, split, include_target=True):
        assert gene == "training_gene" and split == "train"
        accesses.append((gene, split))
        return toy_batch(gene)

    def iter_batches(panel, gene_split, individual_split, include_target=True):
        assert gene_split == individual_split == "validation"
        accesses.append(("validation_gene", individual_split))
        yield toy_batch("validation_gene")

    monkeypatch.setattr(training, "load_gene", load_gene)
    monkeypatch.setattr(training, "iter_gene_batches", iter_batches)
    training.deterministic(41)
    initial = GenePERCModel().state_dict()["head.0.weight"].clone()
    report = training.train_base("unused", tmp_path, seeds=[41], max_epochs=2, patience=5)
    saved = torch.load(tmp_path / "edge_seed41.pt", weights_only=True)
    assert not torch.equal(initial, saved["state_dict"]["head.0.weight"])
    assert report["test_used_for_training_or_selection"] is False
    assert len(accesses) == 10  # four padded TRAIN genes and one validation gene per epoch
    assert all("test" not in gene and split != "test" for gene, split in accesses)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["regulatory_fitted"] is False
    model = GenePERCEnsemble(tmp_path)
    assert model.predict(toy_batch(), base_only=True)["ensemble_prediction"].shape == (4,)
    with pytest.raises(ValueError, match="has not been fitted"):
        model.predict(toy_batch())


def test_patience_is_chronological_with_earliest_ties():
    result = training.select_validation_epoch([0.1, 0.3, 0.3, 0.2, 0.1, 0.2, 0.1, 0.9])
    assert result["selected_epoch"] == 1
    assert result["stop_epoch"] == 6
    assert result["early_stopped"]
    with pytest.raises(ValueError):
        training.select_validation_epoch([np.nan])
    np.testing.assert_array_equal(training.epoch_gene_indices(5, 41, 0), [1, 0, 2, 3, 4, 1, 0, 2])


def test_correction_matches_centered_normal_equations():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(20, 6, 44))
    y = rng.normal(size=(20, 6))
    parent = rng.normal(size=(3, 20, 6))
    penalties = np.linspace(0.01, 0.1, 44)
    result = training.fit_correction(x, y, parent, penalties)
    centered = x - x.mean(axis=1, keepdims=True)
    flat = centered.reshape(-1, 44)
    residual = y[None] - parent
    residual -= residual.mean(axis=-1, keepdims=True)
    expected = np.linalg.solve(flat.T @ flat / len(flat) + np.diag(penalties),
                               (residual.reshape(3, -1) @ flat / len(flat)).T).T
    np.testing.assert_allclose(result["beta_members"], expected, atol=1e-12)
    # Per-gene expression offsets are irrelevant to difference supervision.
    shifted = training.fit_correction(x + rng.normal(size=(20, 1, 44)), y + np.arange(20)[:, None], parent, penalties)
    np.testing.assert_allclose(shifted["beta_members"], expected, atol=1e-12)
    assert int(result["fit_rows"]) == 120 and int(result["fit_genes"]) == 20
