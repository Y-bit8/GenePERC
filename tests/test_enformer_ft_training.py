"""Exercise the Enformer pair objective, sequence augmentation and fit/export."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

pytest.importorskip("lightning.pytorch")
from geneperc.enformer_ft_training import FineTunedEnformer, PairwiseTrainDataset, PreparedSequenceStore, pairwise_loss, train


class TinyBackbone(nn.Module):
    dim = 2
    use_tf_gamma = False

    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(4, 4)

    def forward(self, x, return_only_embeddings=True, target_length=3):
        return self.projection(x[:, :target_length])


def fixture(tmp_path):
    (tmp_path / "genes").mkdir()
    samples = ["train1", "train2", "train3", "val1", "val2", "val3", "test1"]
    genes = {"train": ["g_train"], "validation": ["g_val"], "test": ["g_test"]}
    people = {"train": samples[:3], "validation": samples[3:6], "test": samples[6:]}
    labels = {}
    for split in ("train", "validation"):
        gene = genes[split][0]
        values = np.empty((len(samples), 2, 10), dtype=np.uint8)
        for index in range(len(samples)):
            values[index] = (np.arange(10) + index) % 4
        np.save(tmp_path / "genes" / f"{gene}.npy", values)
        np.savez(tmp_path / f"{split}.npz", target=np.array([[-1., 0., 1.]], np.float32),
                 gene_ids=genes[split], sample_ids=people[split])
        labels[split] = {"path": f"{split}.npz"}
    # The test table/file intentionally does not exist. Training must not open it.
    labels["test"] = {"path": "DO_NOT_OPEN_TEST.npz"}
    manifest = {"gene_splits": genes, "individual_splits": people, "sample_ids": samples,
                "sequence_length": 8, "flank_margin": 1, "gene_directory": "genes",
                "strand_orientation": "gene", "gene_strands": {"g_train": "+", "g_val": "-", "g_test": "+"},
                "label_tables": labels}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    cfg = {"seed": 42, "sequence_length": 8, "target_length": 3, "central_bin_start": 0,
           "central_bins": 3, "train_pairs_per_gene": 4, "validation_inference_chunk": 2,
           "local_batch_size": 1, "effective_global_batch_size": 2, "learning_rate": .01,
           "weight_decay": .001, "warmup_steps": 1, "maximum_epochs": 2,
           "early_stopping_enabled": False, "early_stopping_patience": 5, "random_shift_max": 1,
           "reverse_complement_probability": .5, "gradient_checkpointing": False, "gradient_clip_norm": .2}
    return path, cfg


def test_pair_selection_and_gene_oriented_shifts(tmp_path):
    path, cfg = fixture(tmp_path)
    store = PreparedSequenceStore(path, "train", 1)
    dataset = PairwiseTrainDataset(store, cfg)
    first = dataset[0]
    np.testing.assert_array_equal(first["seq1"], dataset[0]["seq1"])
    rng = np.random.default_rng(42)
    a, b = rng.choice(3, size=2, replace=False)
    shift = int(rng.integers(-1, 2))
    reverse = bool(rng.random() < .5)
    np.testing.assert_array_equal(first["seq1"], store.haplotypes(0, a, shift, reverse))
    assert float(first["target_difference"]) == store.targets[0, a] - store.targets[0, b]
    negative = PreparedSequenceStore(path, "validation", 1)
    raw = np.load(tmp_path / "genes/g_val.npy")
    np.testing.assert_array_equal(negative.haplotypes(0, 0, shift=1), raw[3, :, :8])
    with pytest.raises(ValueError, match="training and validation"):
        PreparedSequenceStore(path, "test")


def test_pairwise_objective_and_real_fit(tmp_path):
    path, cfg = fixture(tmp_path)
    torch.set_num_threads(1)
    model = FineTunedEnformer(TinyBackbone(), target_length=3, central_bin_start=0,
                             central_bins=3, gradient_checkpointing=False)
    dataset = PairwiseTrainDataset(PreparedSequenceStore(path, "train", 1), cfg)
    raw = dataset[0]
    batch = {key: value[None] for key, value in raw.items()}
    expected = ((model(batch["seq1"]) - model(batch["seq2"]) - batch["target_difference"]) ** 2).mean()
    torch.testing.assert_close(pairwise_loss(model, batch), expected)
    before = {key: value.detach().clone() for key, value in model.state_dict().items()}
    result = train(path, tmp_path / "fit", cfg, {}, model=model, devices=1, accelerator="cpu", workers=0)
    assert result["epochs_completed"] == 2 and result["global_steps"] == 4
    assert result["test_expression_used"] is False
    state = torch.load(tmp_path / "fit/best.pt", map_location="cpu", weights_only=True)
    assert set(state) == set(before)
    assert any(not torch.equal(model.state_dict()[key], value) for key, value in before.items())
    assert len(list((tmp_path / "fit/epochs").glob("*.pt"))) == 2
    assert (tmp_path / "fit/checkpoints/last.ckpt").is_file()
