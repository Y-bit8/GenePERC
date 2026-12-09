from pathlib import Path
import shutil

import numpy as np
import torch

from geneperc.checkpoint import export_geneperc_checkpoint, load_geneperc_checkpoint
from geneperc.inference import GenePERCEnsemble
from geneperc.sequence import project_features

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)


def test_single_file_roundtrip_without_model_directory(tmp_path):
    """The PT alone must preserve predictions after the source model tree is removed."""
    with np.load(ROOT / "examples/example_input.npz", allow_pickle=False) as archive:
        inputs = {key: archive[key].copy() for key in archive.files}
    original = GenePERCEnsemble(ROOT / "models")
    expected = original.predict(inputs)
    source = tmp_path / "source_models"
    shutil.copytree(ROOT / "models", source, ignore=shutil.ignore_patterns("geneperc.pt"))
    checkpoint = tmp_path / "portable" / "geneperc.pt"
    report = export_geneperc_checkpoint(source, checkpoint, ROOT / "configs/paper.json")
    shutil.rmtree(source)
    model = load_geneperc_checkpoint(checkpoint)
    assert model.seeds == [41, 42, 43]
    assert report["sequence_provider_included"] is False
    assert model.frozen_enformer_ft_seed == 42
    actual = model.predict(inputs)
    assert actual.keys() == expected.keys()
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])
    inputs.pop("regulatory_scaled", None)
    inputs.pop("B44_scaled", None)
    np.testing.assert_array_equal(model.predict(inputs, base_only=True)["ensemble_prediction"],
                                  original.predict(inputs, base_only=True)["ensemble_prediction"])


def test_single_file_preserves_preprocessing_transforms():
    model = load_geneperc_checkpoint(ROOT / "models/geneperc.pt")
    rng = np.random.default_rng(42)
    reference = rng.normal(size=3072).astype(np.float32)
    haplotypes = rng.normal(size=(4, 2, 3072)).astype(np.float32)
    expected = project_features(reference, haplotypes, ROOT / "models")
    actual = model.project_hidden(reference, haplotypes)
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])
    with np.load(ROOT / "models/regulatory_coefficients.npz", allow_pickle=False) as values:
        np.testing.assert_array_equal(model.beta, values["beta_members"])
    assert len(model.feature_names) == 44
    assert model.paper_config["graph"]["near_neighbors"] == 8
