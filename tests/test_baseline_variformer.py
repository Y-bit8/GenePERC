"""Check the benchmark-specific diploid, pairwise and sampling semantics."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from geneperc.baselines.variformer import (
    DEFAULT_SETTINGS, EpochShardSampler, GroupedPersonalDataset,
    VariformerModel, load_model_checkpoint, make_training_module, variformer_loss,
)


class TinyStore:
    genes = ["g0", "g1"]
    samples = [f"p{i}" for i in range(32)]

    def haplotypes(self, gene_index, person_index, shift=0,
                   augment_reverse_complement=False):
        assert shift == 0 and not augment_reverse_complement
        return np.full((2, 16), (person_index + gene_index) % 4, np.uint8)


def test_pairwise_loss_matches_unordered_pairs_and_is_shift_invariant():
    prediction = torch.tensor([0.2, -1.1, 1.7, 0.8], requires_grad=True)
    target = torch.tensor([-0.2, -0.8, 1.2, 0.5])
    total, individual, pairwise = variformer_loss(prediction, target)
    expected_pair = torch.stack([
        ((prediction[i] - prediction[j]) - (target[i] - target[j])).square()
        for i in range(4) for j in range(i + 1, 4)
    ]).mean()
    torch.testing.assert_close(pairwise, expected_pair)
    torch.testing.assert_close(total, (individual + expected_pair) / 2)
    torch.testing.assert_close(variformer_loss(prediction + 3, target)[2], pairwise)
    total.backward()
    assert torch.isfinite(prediction.grad).all()


def test_epoch_sampling_preserves_one_gene_and_disjoint_people():
    dataset = GroupedPersonalDataset(TinyStore(), np.zeros((2, 32)),
                                     people_per_gene_per_epoch=32, micro_batch_size=4, seed=41)
    sampler0, sampler1 = EpochShardSampler(dataset, 0, 2), EpochShardSampler(dataset, 1, 2)
    order0, order1 = list(sampler0), list(sampler1)
    assert set(order0).isdisjoint(order1)
    assert set(order0 + order1) == {(0, i) for i in range(len(dataset))}
    batches = [dataset[item] for item in sorted(order0 + order1)]
    for start in (0, 8):
        assert len({b["gene_index"] for b in batches[start:start + 8]}) == 1
        assert len(torch.cat([b["sample_indices"] for b in batches[start:start + 8]]).unique()) == 32
    copy = GroupedPersonalDataset(TinyStore(), np.zeros((2, 32)), 32, 4, 41)
    for i in range(len(dataset)):
        torch.testing.assert_close(dataset[(2, i)]["sample_indices"], copy[(2, i)]["sample_indices"])
    assert not torch.equal(dataset[(0, 0)]["sample_indices"], dataset[(1, 0)]["sample_indices"])


def test_diploid_averaging_precedes_backbone_and_center_bin_readout():
    class CaptureWrapper(nn.Module):
        def forward(self, x):
            self.captured = x
            return x[..., :1]

    model = VariformerModel.__new__(VariformerModel)
    nn.Module.__init__(model)
    model.wrapper = CaptureWrapper()
    tokens = torch.tensor([[[0, 0, 4], [1, 2, 0]]])
    prediction = model(tokens)
    expected = torch.tensor([[[0.5, 0.5, 0., 0.],
                              [0.5, 0., 0.5, 0.],
                              [0.5, 0., 0., 0.]]])
    torch.testing.assert_close(model.wrapper.captured, expected)
    torch.testing.assert_close(prediction, expected[:, 1, 0])


def test_actual_tiny_enformer_keeps_bn_frozen_and_original_state_keys(tmp_path):
    pytest.importorskip("enformer_pytorch")
    from enformer_pytorch import Enformer
    backbone = Enformer.from_hparams(
        dim=24, depth=1, heads=2, attn_dim_key=8, num_downsamples=3,
        dim_divisible_by=8, target_length=-1,
        output_heads={"human": 2, "mouse": 1}, use_tf_gamma=False,
    )
    model = VariformerModel(backbone=backbone)
    model.train()
    assert all(not module.training for module in model.modules() if isinstance(module, nn.BatchNorm1d))
    assert all(not parameter.requires_grad for parameter in model.backbone.heads.parameters())
    tokens = torch.randint(0, 5, (4, 2, 128))
    prediction = model(tokens)
    assert prediction.shape == (4,)
    variformer_loss(prediction, torch.arange(4).float())[0].backward()
    assert model.wrapper.to_tracks[0].weight.grad is not None
    state = {f"model.{key}": value for key, value in model.state_dict().items()}
    checkpoint = tmp_path / "original_style.ckpt"
    torch.save({"state_dict": state}, checkpoint)
    loaded = load_model_checkpoint(model, checkpoint)
    assert set(loaded["state_dict"]) == set(state)


def test_training_module_uses_both_loss_terms_and_adamw():
    pytest.importorskip("lightning.pytorch")
    class SmallPredictor(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = nn.Linear(2, 1)

        def forward(self, x):
            return self.head(x.float()).squeeze(-1)

    settings = dict(DEFAULT_SETTINGS)
    module = make_training_module(settings, model=SmallPredictor())
    module.log = lambda *args, **kwargs: None
    optimizer = module.configure_optimizers()
    batch = {"sequences": torch.tensor([[0., 1.], [1., 0.], [1., 1.], [2., 1.]]),
             "target": torch.tensor([0., 1., 2., 3.])}
    before = module.model.head.weight.detach().clone()
    for step in range(2):
        optimizer.zero_grad()
        loss = module.training_step(batch, step)
        loss.backward()
        optimizer.step()
    assert not torch.equal(before, module.model.head.weight)
    assert optimizer.param_groups[0]["lr"] == 5e-6
    assert optimizer.param_groups[0]["weight_decay"] == 0.01


def test_public_config_matches_default_protocol():
    root = Path(__file__).resolve().parents[1]
    settings = json.loads((root / "baselines/configs/variformer.json").read_text())
    assert settings == DEFAULT_SETTINGS
