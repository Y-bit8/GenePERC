"""DNA-only Enformer xDecoder adaptation used in the GenePERC comparison.

CNN and attention pooling adapted from StatBiomed/xDecoder, commit
7f88af1797267ffdc42bff8221bdf2f3d7fca072 (MIT).
Copyright (c) 2025 Statistical learning for Biomedicine.
The accompanying license is baselines/licenses/xdecoder-LICENSE.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange
from torch.utils.data import DataLoader, Dataset

from .sequence import load_manifest, make_sequence_store, tokens_to_one_hot

ENFORMER_REPOSITORY = "EleutherAI/enformer-official-rough"

class AttentionPool1d(nn.Module):
    """Channel-wise attention pool used in the official xDecoder CNN."""

    def __init__(self, dimension: int, pool_size: int = 2) -> None:
        super().__init__()
        self.pool_size = int(pool_size)
        self.pool_fn = Rearrange("b d (n p) -> b d n p", p=self.pool_size)
        self.to_attention_logits = nn.Conv2d(dimension, dimension, 1, bias=False)
        nn.init.dirac_(self.to_attention_logits.weight)
        with torch.no_grad():
            self.to_attention_logits.weight.mul_(2)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        batch_size, _, original_length = values.shape
        remainder = original_length % self.pool_size
        mask: torch.Tensor | None = None
        if remainder:
            padding = self.pool_size - remainder
            values = F.pad(values, (0, padding), value=0)
            mask = torch.zeros(
                (batch_size, 1, original_length),
                dtype=torch.bool,
                device=values.device,
            )
            mask = F.pad(mask, (0, padding), value=True)
        grouped = self.pool_fn(values)
        logits = self.to_attention_logits(grouped)
        if mask is not None:
            logits = logits.masked_fill(
                self.pool_fn(mask), -torch.finfo(logits.dtype).max
            )
        attention = logits.softmax(dim=-1)
        return (grouped * attention).sum(dim=-1)


class XDecoderCNN(nn.Module):
    """The Enformer xDecoder architecture from StatBiomed/xDecoder."""

    def __init__(self, input_dimension: int = 3072, hidden_dimension: int = 512) -> None:
        super().__init__()
        specifications = (
            (16, 8, 7, 2),
            (8, 4, 3, 2),
            (4, 2, 1, 2),
            (3, 2, 1, 1),
        )
        self.blocks = nn.ModuleList(
            [
                self._depthwise_separable_block(
                    input_dimension,
                    kernel_size=kernel,
                    stride=stride,
                    padding=padding,
                    pool_size=pool_size,
                )
                for kernel, stride, padding, pool_size in specifications
            ]
        )
        self.project = nn.Sequential(
            nn.Conv1d(input_dimension, hidden_dimension, kernel_size=1),
            nn.BatchNorm1d(hidden_dimension),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dimension, 258),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(258, 1),
        )

    @staticmethod
    def _depthwise_separable_block(
        dimension: int,
        kernel_size: int,
        stride: int,
        padding: int,
        pool_size: int,
    ) -> nn.Sequential:
        modules: list[nn.Module] = [
            nn.Conv1d(
                dimension,
                dimension,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=dimension,
            ),
            nn.BatchNorm1d(dimension),
            nn.ReLU(),
            nn.Conv1d(dimension, dimension, kernel_size=1),
            nn.BatchNorm1d(dimension),
            nn.ReLU(),
        ]
        if pool_size > 1:
            modules.append(AttentionPool1d(dimension, pool_size=pool_size))
        return nn.Sequential(*modules)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        hidden = embeddings.permute(0, 2, 1)
        for block in self.blocks:
            hidden = block(hidden)
        hidden = self.project(hidden)
        hidden = self.pool(hidden).squeeze(-1)
        return self.classifier(hidden).squeeze(-1)


class XDecoderEnformer(nn.Module):
    """Frozen Enformer embeddings plus the paper's trainable convolutional decoder."""

    def __init__(
        self,
        target_length: int,
        input_dimension: int = 3072,
        hidden_dimension: int = 512,
        backbone: nn.Module | None = None,
        decoder: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if backbone is None:
            from enformer_pytorch import Enformer

            backbone = Enformer.from_pretrained(
                ENFORMER_REPOSITORY,
                target_length=int(target_length),
                use_tf_gamma=False,
            )
        self.backbone = backbone
        self.target_length = int(target_length)
        self.decoder = decoder or XDecoderCNN(input_dimension, hidden_dimension)
        self.backbone.requires_grad_(False)
        self.backbone.eval()

    def train(self, mode: bool = True) -> "XDecoderEnformer":
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        if sequences.ndim != 3 or sequences.shape[1] not in (1, 2):
            raise ValueError("Expected reference/personal tokens [sample, 1 or 2, length]")
        sample_count = sequences.shape[0]
        haplotype_count = sequences.shape[1]
        one_hot = tokens_to_one_hot(sequences.reshape(-1, sequences.shape[-1]))
        with torch.no_grad():
            embeddings = self.backbone(
                one_hot,
                return_only_embeddings=True,
                target_length=self.target_length,
            )
        predictions = self.decoder(embeddings)
        return predictions.reshape(sample_count, haplotype_count).mean(dim=1)


def hybrid_loss(predictions, targets, contrastive_weight=0.3):
    predictions, targets = predictions.reshape(-1).float(), targets.reshape(-1).float()
    individual = F.smooth_l1_loss(predictions, targets)
    if len(predictions) < 2 or contrastive_weight <= 0:
        return individual
    i, j = torch.triu_indices(len(predictions), len(predictions), offset=1, device=predictions.device)
    pairwise = F.smooth_l1_loss((predictions[i] - predictions[j]).abs(),
                              (targets[i] - targets[j]).abs())
    return (1 - contrastive_weight) * individual + contrastive_weight * pairwise


class IndividualDataset(Dataset):
    def __init__(self, store, targets, people_per_gene=50, seed=42):
        self.store, self.targets = store, np.asarray(targets, dtype=np.float32)
        self.people_per_gene = min(int(people_per_gene), len(store.samples))
        self.seed = int(seed)
        self._epoch = mp.Value("i", 0, lock=False)

    def set_epoch(self, epoch):
        self._epoch.value = int(epoch)

    def __len__(self):
        return len(self.store.genes) * self.people_per_gene

    def __getitem__(self, index):
        gene, slot = divmod(int(index), self.people_per_gene)
        seed = self.seed + 1_000_003 * self._epoch.value + 97_409 * gene + gene
        order = np.random.default_rng(seed % (2**63 - 1)).permutation(len(self.store.samples))
        person = int(order[slot])
        return {"sequences": torch.from_numpy(self.store.haplotypes(gene, person)),
                "target": torch.tensor(self.targets[gene, person], dtype=torch.float32)}


class ReferenceDataset(Dataset):
    def __init__(self, store, targets):
        self.store, self.targets = store, np.asarray(targets, dtype=np.float32)

    def __len__(self):
        return len(self.store.genes)

    def __getitem__(self, index):
        return {"sequences": torch.from_numpy(self.store.reference(int(index))[None, :]),
                "target": torch.tensor(self.targets[int(index)], dtype=torch.float32)}


class ValidationDataset(Dataset):
    def __init__(self, store, targets):
        self.store, self.targets = store, np.asarray(targets, dtype=np.float32)

    def __len__(self):
        return len(self.store.genes)

    def __getitem__(self, index):
        return {"gene_index": torch.tensor(int(index)),
                "sequences": torch.from_numpy(np.stack([self.store.haplotypes(int(index), j)
                                                         for j in range(len(self.store.samples))])),
                "targets": torch.from_numpy(self.targets[int(index)])}


def training_module_class():
    """Import Lightning only for training, leaving prediction independent of it."""
    import lightning.pytorch as pl

    class XDecoderTrainingModule(pl.LightningModule):
        def __init__(self, config, phase, pretrained_decoder=None, model=None):
            super().__init__()
            self.save_hyperparameters(ignore=["model"])
            self.config, self.phase = config, phase
            self.model = model or XDecoderEnformer(
                target_length=int(config["sequence_length"]) // 128,
                input_dimension=int(config["decoder_input_dimension"]),
                hidden_dimension=int(config["decoder_hidden_dimension"]))
            if pretrained_decoder:
                self.model.decoder.load_state_dict(torch.load(pretrained_decoder, map_location="cpu"), strict=True)
            self.validation_values = []

        def forward(self, sequences):
            return self.model(sequences)

        def training_step(self, batch, batch_idx):
            weight = 0.0 if self.phase == "reference" else float(self.config["contrastive_weight"])
            loss = hybrid_loss(self.model(batch["sequences"]), batch["target"], weight)
            self.log("train_loss", loss, on_step=True, on_epoch=True, sync_dist=True)
            return loss

        def on_train_epoch_start(self):
            dataset = self.trainer.train_dataloader.dataset
            if hasattr(dataset, "set_epoch"):
                dataset.set_epoch(self.current_epoch)

        def on_validation_epoch_start(self):
            self.validation_values.clear()

        def validation_step(self, batch, batch_idx):
            seq, target = batch["sequences"].squeeze(0), batch["targets"].squeeze(0)
            chunk = int(self.config["validation_inference_chunk"])
            value = torch.cat([self.model(seq[i:i + chunk]) for i in range(0, len(seq), chunk)]).float()
            value, target = value - value.mean(), target.float() - target.float().mean()
            denominator = value.norm() * target.norm()
            corr = (value @ target) / denominator if denominator > 0 else value.new_tensor(float("nan"))
            self.validation_values.append((batch["gene_index"].reshape(()), corr))

        def on_validation_epoch_end(self):
            indices = self.all_gather(torch.stack([v[0] for v in self.validation_values])).reshape(-1)
            correlations = self.all_gather(torch.stack([v[1] for v in self.validation_values])).reshape(-1)
            seen, selected = set(), []
            for index, value in zip(indices, correlations):
                if int(index) not in seen:
                    seen.add(int(index))
                    selected.append(value)
            values = torch.stack(selected)
            valid = torch.isfinite(values)
            median = torch.quantile(values[valid], 0.5) if valid.any() else values.new_tensor(float("nan"))
            self.log("validation_gene_validation_person", median, on_step=False, on_epoch=True, sync_dist=True)

        def configure_optimizers(self):
            world_size = max(1, int(getattr(self.trainer, "world_size", 1)))
            lr = float(self.config["learning_rate"])
            if self.config.get("scale_learning_rate_by_world_size", True):
                lr *= world_size
            optimizer = torch.optim.Adam((p for p in self.parameters() if p.requires_grad), lr=lr)
            epochs = int(self.config["reference_epochs" if self.phase == "reference" else "individual_epochs"])
            warmup_epochs = max(1, int(0.1 * epochs))
            warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=.01,
                                                       end_factor=1., total_iters=warmup_epochs)
            cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
                        T_max=max(1, epochs - warmup_epochs), eta_min=lr / 10)
            schedule = torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], [warmup_epochs])
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": schedule, "interval": "epoch"}}

    return XDecoderTrainingModule


def load_checkpoint(path, device="cpu"):
    """Load either an original Lightning checkpoint or the compact public bundle."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if "state_dict" in payload:
        hp = payload["hyper_parameters"]
        config = hp["config"]
        config = config.get("xdecoder", config)
        state = {key.removeprefix("model."): value for key, value in payload["state_dict"].items()
                 if key.startswith("model.")}
    else:
        config, state = payload["config"], payload["model_state_dict"]
    model = XDecoderEnformer(int(config["sequence_length"]) // 128,
                            int(config["decoder_input_dimension"]), int(config["decoder_hidden_dimension"]))
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False)


def train_phase(manifest, output_dir, config, seed, phase, devices=4, workers=2, max_steps=-1):
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger
    pl.seed_everything(int(seed), workers=True)
    torch.set_float32_matmul_precision("medium")
    data = load_manifest(manifest, label_mode="train_validation")
    root = Path(output_dir) / f"seed{seed}"
    run = root / phase
    run.mkdir(parents=True, exist_ok=True)
    if (run / "training_summary.json").exists():
        raise FileExistsError(f"Completed phase already exists: {run}")
    train_genes, train_people = data.gene_groups["train"], data.person_groups["train"]
    store = make_sequence_store(data, train_genes, train_people, config["sequence_length"])
    targets = data.expression.loc[train_genes, train_people].to_numpy(np.float32)
    reference_targets = data.expression.loc[train_genes, train_people].mean(axis=1).to_numpy(np.float32)
    dataset = (ReferenceDataset(store, reference_targets) if phase == "reference"
               else IndividualDataset(store, targets, config["people_per_gene_per_epoch"], seed))
    loader = DataLoader(dataset, batch_size=int(config["local_batch_size"]), shuffle=True,
                        num_workers=workers, pin_memory=True, persistent_workers=workers > 0)
    validation_store, validation_loader = None, None
    callbacks = []
    checkpoint = ModelCheckpoint(dirpath=run / "checkpoints", filename="best-{epoch:02d}-{step}",
                    monitor="validation_gene_validation_person" if phase == "individual" else None,
                    mode="max", save_top_k=1 if phase == "individual" else 0, save_last=True)
    callbacks.append(checkpoint)
    if phase == "individual":
        genes, people = data.gene_groups["validation"], data.person_groups["validation"]
        validation_store = make_sequence_store(data, genes, people, config["sequence_length"])
        validation = ValidationDataset(validation_store, data.expression.loc[genes, people].to_numpy(np.float32))
        validation_loader = DataLoader(validation, batch_size=1, shuffle=False, num_workers=workers,
                                       pin_memory=True, persistent_workers=workers > 0)
        callbacks.append(EarlyStopping(monitor="validation_gene_validation_person", mode="max",
                                       patience=int(config["early_stopping_patience"])))
    decoder_path = root / "reference" / "reference_decoder.pt" if phase == "individual" else None
    if decoder_path and not decoder_path.is_file():
        raise FileNotFoundError(decoder_path)
    module = training_module_class()(config, phase, str(decoder_path) if decoder_path else None)
    trainer = pl.Trainer(accelerator="gpu", devices=int(devices), strategy="ddp_find_unused_parameters_true",
                         precision=config["precision"], max_steps=max_steps,
                         max_epochs=int(config["reference_epochs" if phase == "reference" else "individual_epochs"]),
                         gradient_clip_val=float(config["gradient_clip"]), callbacks=callbacks,
                         logger=CSVLogger(run / "logs", name="training"), num_sanity_val_steps=0,
                         log_every_n_steps=10, default_root_dir=run)
    try:
        trainer.fit(module, loader, validation_loader)
        if trainer.is_global_zero:
            if phase == "reference":
                torch.save({key: value.detach().cpu() for key, value in module.model.decoder.state_dict().items()},
                           run / "reference_decoder.pt")
            else:
                payload = torch.load(checkpoint.best_model_path, map_location="cpu", weights_only=False)
                state = {key.removeprefix("model."): value for key, value in payload["state_dict"].items()
                         if key.startswith("model.")}
                torch.save({"config": config, "seed": int(seed), "model_state_dict": state,
                            "selected_epoch": int(payload["epoch"])}, run / "model.pt")
            summary = {"seed": int(seed), "phase": phase, "epochs_completed": trainer.current_epoch,
                       "selection": "validation genes and validation individuals" if phase == "individual" else "fixed epochs",
                       "reference_initialization": "../reference/reference_decoder.pt" if phase == "individual" else None,
                       "best_checkpoint": Path(checkpoint.best_model_path).name if checkpoint.best_model_path else None}
            (run / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    finally:
        store.close()
        if validation_store is not None:
            validation_store.close()


def predict(manifest, checkpoint, output, gene_split="test", individual_split="test",
            genes=None, sample_ids=None, device="cuda", batch_size=2):
    data = load_manifest(manifest)
    genes = list(genes) if genes is not None else data.gene_groups[gene_split].tolist()
    people = list(sample_ids) if sample_ids is not None else data.person_groups[individual_split].tolist()
    if not set(genes).issubset(set(data.gene_groups[gene_split])):
        raise ValueError("Requested genes are outside the selected partition")
    if not set(people).issubset(set(data.person_groups[individual_split])):
        raise ValueError("Requested sample IDs are outside the selected partition")
    model = load_checkpoint(checkpoint, device)
    # Match the original FP32/TF32 xDecoder inference protocol.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    store = make_sequence_store(data, genes, people, model.target_length * 128, cache_genes=1)
    prediction = np.empty((len(genes), len(people)), dtype=np.float64)
    try:
        with torch.inference_mode():
            for i in range(len(genes)):
                for first in range(0, len(people), batch_size):
                    tokens = np.stack([store.haplotypes(i, j) for j in range(first, min(first + batch_size, len(people)))])
                    values = model(torch.from_numpy(tokens).to(device)).cpu().numpy()
                    prediction[i, first:first + len(values)] = values
    finally:
        store.close()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, prediction=prediction,
                        target=data.zscores.loc[genes, people].to_numpy(np.float64),
                        gene_ids=np.asarray(genes), sample_ids=np.asarray(people), model_id="xDecoder")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "_train-phase", "predict"):
        p = sub.add_parser(command)
        p.add_argument("--manifest", required=True, type=Path)
        if command == "predict":
            p.add_argument("--checkpoint", required=True, type=Path)
            p.add_argument("--output", required=True, type=Path)
            p.add_argument("--gene-split", choices=["train", "validation", "test"], default="test")
            p.add_argument("--individual-split", choices=["train", "validation", "test"], default="test")
            p.add_argument("--genes", nargs="+")
            p.add_argument("--sample-ids", nargs="+")
            p.add_argument("--device", default="cuda")
            p.add_argument("--batch-size", type=int, default=2)
        else:
            p.add_argument("--output-dir", required=True, type=Path)
            p.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[3] / "baselines/configs/xdecoder.json")
            p.add_argument("--devices", type=int, default=4)
            p.add_argument("--workers", type=int, default=2)
            if command == "train":
                p.add_argument("--seeds", nargs="+", type=int, default=[41, 42, 43])
            else:
                p.add_argument("--seed", required=True, type=int)
                p.add_argument("--phase", required=True, choices=["reference", "individual"])
                p.add_argument("--max-steps", type=int, default=-1)
    args = parser.parse_args(argv)
    if args.command == "predict":
        predict(args.manifest, args.checkpoint, args.output, args.gene_split, args.individual_split,
                args.genes, args.sample_ids, args.device, args.batch_size)
    elif args.command == "_train-phase":
        train_phase(args.manifest, args.output_dir, json.loads(args.config.read_text()),
                    args.seed, args.phase, args.devices, args.workers, args.max_steps)
    else:
        for seed in args.seeds:
            for phase in ("reference", "individual"):
                subprocess.run([sys.executable, "-m", "geneperc.baselines.xdecoder", "_train-phase", "--manifest", str(args.manifest.resolve()),
                                "--output-dir", str(args.output_dir.resolve()), "--config", str(args.config.resolve()),
                                "--seed", str(seed), "--phase", phase, "--devices", str(args.devices),
                                "--workers", str(args.workers)], check=True)


if __name__ == "__main__":
    main()
