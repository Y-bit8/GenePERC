"""SAGE adaptations used in GenePERC; upstream SAGEnet v1.0.0 is MIT licensed."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn.functional as F
from SAGEnet.models import pSAGEnet, rSAGEnet
from SAGEnet.nn import ConvBlock

UPSTREAM_COMMIT = "59fe0d120e9ea99bdeb98daf0796f448a105739b"
METRIC = "validation_gene_median_pearson"


def verify_upstream():
    """Require the same upstream implementation as the published comparisons."""
    import SAGEnet
    root = Path(SAGEnet.__file__).parent
    expected = {"models.py": "e26118a84ba8fa2a6b61911ef911bb00363e1c72a30c4209f8b5ae1fb93bf5a4",
                "nn.py": "845b571b3c489923e10519ebe44b161ba5010092453b2973a9d2c2dba491e0c7",
                "data.py": "fa5833bdac4c1747f0d79e3bda6d7ddda9eeb28b049130df35c30f42180e9ebc"}
    for name, checksum in expected.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != checksum:
            raise RuntimeError(f"Install SAGEnet at commit {UPSTREAM_COMMIT}; {name} differs")


def _gene_correlations(values):
    frame = pd.DataFrame(values, columns=["prediction", "observation", "gene", "sample"])
    frame[["gene", "sample"]] = frame[["gene", "sample"]].astype(np.int64)
    frame = frame.drop_duplicates(["gene", "sample"], keep="first")
    scores = []
    for _gene, group in frame.groupby("gene", sort=True):
        p, y = group["prediction"].to_numpy(np.float64), group["observation"].to_numpy(np.float64)
        scores.append(np.corrcoef(p, y)[0, 1] if len(p) > 1 and p.std() > 0 and y.std() > 0 else np.nan)
    return float(pd.Series(scores).median())


class _PersonalValidation:
    def on_validation_epoch_start(self):
        self.validation_rows = {}

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        sequence, target, gene, sample = batch
        if isinstance(self, PersonalSage):
            predicted = self(sequence)[:, 1]
            label = "train_gene" if dataloader_idx == 0 else "validation_gene"
        else:
            personal = sequence[:, 1]
            predicted = (self(personal[:, :4])[:, 0] + self(personal[:, 4:])[:, 0]) / 2
            label = "validation_gene"
        observed = target[:, 1]
        row = torch.stack([predicted.float(), observed.float(), gene.float(), sample.float()], dim=1)
        self.validation_rows.setdefault(label, []).append(row.detach().cpu())

    def on_validation_epoch_end(self):
        for label, rows in self.validation_rows.items():
            local = torch.cat(rows).numpy() if rows else np.empty((0, 4), np.float32)
            if dist.is_available() and dist.is_initialized():
                gathered = [None] * dist.get_world_size()
                dist.all_gather_object(gathered, local)
                values = np.concatenate(gathered) if dist.get_rank() == 0 else None
            else:
                values = local
            score = _gene_correlations(values) if values is not None else np.nan
            scalar = torch.tensor(score, dtype=torch.float32, device=self.device)
            if dist.is_available() and dist.is_initialized():
                dist.broadcast(scalar, src=0)
            if not torch.isfinite(scalar):
                raise RuntimeError(f"SAGE {label} validation Pearson is non-finite")
            self.log(f"{label}_median_pearson", scalar, on_step=False, on_epoch=True, sync_dist=True)
        self.validation_rows.clear()


class ReferenceSage(_PersonalValidation, rSAGEnet):
    """Reference training; checkpoint selection uses held-out personal genomes."""


class PersonalSage(_PersonalValidation, pSAGEnet):
    """Original personal model with the selected input BatchNorm setting."""
    def __init__(self, *args, exact_global_batch_size=48, **kwargs):
        super().__init__(*args, **kwargs)
        self.conv0 = ConvBlock(4, self.hparams.first_layer_kernel_number,
                              self.hparams.first_layer_kernel_size,
                              padding=self.hparams.padding, batch_norm=self.hparams.batch_norm)
        self.exact_global_batch_size = int(exact_global_batch_size)

    def training_step(self, batch, batch_idx):
        sequence, target, _gene, _sample, global_batch = batch
        predicted = self(sequence)
        loss = (self.hparams.lam_ref * F.mse_loss(predicted[:, 0], target[:, 0])
                + self.hparams.lam_diff * F.mse_loss(predicted[:, 1], target[:, 1]))
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite P-SAGE training loss")
        world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        self.log("train_loss", loss, on_step=False, on_epoch=True, sync_dist=True,
                 batch_size=len(sequence))
        return loss * (world * len(sequence) / int(global_batch[0].item()))


def load_model(method, checkpoint, device="cpu"):
    """Load original Lightning checkpoints with exactly matching state keys."""
    cls = ReferenceSage if method == "rsage" else PersonalSage
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = cls(**saved["hyper_parameters"])
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.to(device)


def initialize_from_reference(personal, reference_checkpoint):
    reference = load_model("rsage", reference_checkpoint)
    personal.conv0.load_state_dict(reference.conv0.state_dict(), strict=True)
    for name in ("convlayers", "dilated_convlayers"):
        targets, sources = getattr(personal, name), getattr(reference, name)
        if len(targets) != len(sources):
            raise ValueError("R-SAGE and P-SAGE backbones have different lengths")
        for target, source in zip(targets, sources):
            target.load_state_dict(source.state_dict(), strict=True)
