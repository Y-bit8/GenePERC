import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

pytest.importorskip("einops")
from geneperc.baselines.xdecoder import (IndividualDataset, XDecoderCNN,
    XDecoderEnformer, hybrid_loss, training_module_class)


class ToyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(4, 8)
        self.dropout = nn.Dropout(.9)

    def forward(self, x, **kwargs):
        return self.dropout(self.project(x.mean(1))).unsqueeze(1).expand(-1, 1536, -1)


def test_frozen_backbone_and_independent_decoder_training():
    torch.manual_seed(4)
    backbone = ToyBackbone()
    model = XDecoderEnformer(1536, 8, 4, backbone=backbone)
    model.train()
    assert not backbone.training
    assert not any(p.requires_grad for p in backbone.parameters())
    inputs = torch.randint(0, 5, (3, 2, 64))
    before = {name: p.detach().clone() for name, p in model.decoder.named_parameters()}
    optimizer = torch.optim.Adam(model.decoder.parameters(), lr=.01)
    loss = hybrid_loss(model(inputs), torch.tensor([-.5, .3, 1.2]))
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)
    assert all(p.grad is None for p in backbone.parameters())
    assert any(not torch.equal(before[name], p) for name, p in model.decoder.named_parameters())
    model.eval()
    with torch.no_grad():
        first = model(inputs[:, :1])
        second = model(inputs[:, 1:])
        assert torch.allclose(model(inputs), (first + second) / 2, atol=1e-7)


def test_hybrid_loss_uses_absolute_pairwise_difference():
    prediction = torch.tensor([1., 3., -1.])
    target = torch.tensor([3., 1., -1.])
    expected_individual = torch.nn.functional.smooth_l1_loss(prediction, target)
    expected_pair = torch.nn.functional.smooth_l1_loss(torch.tensor([2., 2., 4.]),
                                                      torch.tensor([2., 4., 2.]))
    assert torch.allclose(hybrid_loss(prediction, target), .7 * expected_individual + .3 * expected_pair)


def test_person_sampling_changes_by_epoch_and_covers_distinct_people():
    class Store:
        genes = ["g1"]
        samples = list(range(8))
        @staticmethod
        def haplotypes(gene, person):
            return np.full((2, 10), person, dtype=np.uint8)
    dataset = IndividualDataset(Store(), np.arange(8)[None], people_per_gene=5, seed=41)
    first = [dataset[i]["target"].item() for i in range(len(dataset))]
    assert len(set(first)) == 5
    dataset.set_epoch(1)
    second = [dataset[i]["target"].item() for i in range(len(dataset))]
    assert first != second


def test_reference_decoder_initializes_personal_phase(tmp_path):
    pl = pytest.importorskip("lightning.pytorch")
    config = json.loads((Path(__file__).parents[1] / "baselines/configs/xdecoder.json").read_text())
    config.update(decoder_input_dimension=8, decoder_hidden_dimension=4)
    reference = XDecoderCNN(8, 4)
    path = tmp_path / "reference.pt"
    torch.save(reference.state_dict(), path)
    model = XDecoderEnformer(1536, 8, 4, backbone=ToyBackbone())
    module = training_module_class()(config, "individual", str(path), model=model)
    for key, value in reference.state_dict().items():
        assert torch.equal(value, module.model.decoder.state_dict()[key])
    batches = [{"sequences": torch.randint(0, 4, (2, 64)), "target": torch.tensor(value)}
               for value in [.2, -.4]]
    trainer = pl.Trainer(accelerator="cpu", devices=1, max_steps=1, logger=False,
                         default_root_dir=tmp_path, enable_progress_bar=False,
                         enable_model_summary=False, num_sanity_val_steps=0)
    trainer.fit(module, torch.utils.data.DataLoader(batches, batch_size=2))
    assert trainer.global_step == 1
    assert any(not torch.equal(value, module.model.decoder.state_dict()[key])
               for key, value in reference.state_dict().items())
