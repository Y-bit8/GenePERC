"""Variformer adaptation used for the GenePERC GEUVADIS comparison.

Method reference: https://github.com/shirondru/enformer_fine_tuning
commit 095ff4e0623fc124ffc4a4affb5c57cc2ff093b2. Enformer and its head
adapter are installed from enformer-pytorch rather than vendored here.

Personal haplotypes are averaged in one-hot input space before Enformer.  This
differs from averaging predictions made independently for the two haplotypes.
"""

from __future__ import annotations

from types import MethodType
from typing import Any, Iterator

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, Sampler

from .sequence import (
    non_reentrant_checkpointed_trunk as _non_reentrant_checkpointed_trunk,
    tokens_to_one_hot,
)


ENFORMER_REPOSITORY = "EleutherAI/enformer-official-rough"


class VariformerModel(nn.Module):
    """Fine-tuned Enformer with the official scalar Variformer readout.

    ``backbone`` may be a small Enformer instance for CPU checks.  Omitting it
    loads the pretrained full-size model.  Original output heads remain in the
    architecture and state dictionary but are frozen because they are unused.
    """

    def __init__(self, backbone: nn.Module | None = None,
                 pretrained_model: str = ENFORMER_REPOSITORY) -> None:
        super().__init__()
        from enformer_pytorch import Enformer
        from enformer_pytorch.finetune import HeadAdapterWrapper, freeze_batchnorms_

        if backbone is None:
            backbone = Enformer.from_pretrained(
                pretrained_model, target_length=-1
            )
        if not isinstance(backbone, Enformer):
            raise TypeError("backbone must be an enformer_pytorch.Enformer instance")
        backbone.set_target_length(-1)
        backbone.use_checkpointing = True
        backbone.trunk_checkpointed = MethodType(
            _non_reentrant_checkpointed_trunk, backbone
        )
        for parameter in backbone.parameters():
            parameter.requires_grad_(True)
        for parameter in backbone.heads.parameters():
            parameter.requires_grad_(False)
        freeze_batchnorms_(backbone)
        self.wrapper = HeadAdapterWrapper(
            enformer=backbone,
            num_tracks=1,
            post_transformer_embed=False,
            output_activation=nn.Identity(),
            auto_set_target_length=False,
        )

    @property
    def backbone(self) -> nn.Module:
        return self.wrapper.enformer

    def train(self, mode: bool = True) -> VariformerModel:
        from enformer_pytorch.finetune import freeze_batchnorms_

        super().train(mode)
        # ``Module.train`` re-enables child BN training; preserve the official
        # fine-tuning rule before any forward pass or optimizer construction.
        freeze_batchnorms_(self.backbone)
        return self

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        if sequences.ndim != 3 or sequences.shape[1] != 2:
            raise ValueError("Expected personal tokens with shape [people, 2, length]")
        if sequences.shape[0] < 1 or sequences.shape[2] < 1:
            raise ValueError("People and sequence length must be positive")
        # [people, 2, length, 4] -> [people, length, 4].  Heterozygous
        # positions retain their two fractional allele channels.
        diploid_input = tokens_to_one_hot(sequences).mean(dim=1)
        predictions = self.wrapper(diploid_input)
        if predictions.ndim != 3 or predictions.shape[-1] != 1:
            raise RuntimeError("Expected one output track with shape [people, bins, 1]")
        if predictions.shape[1] < 1:
            raise RuntimeError("Enformer returned no output bins")
        return predictions[:, predictions.shape[1] // 2, 0]


def variformer_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combine within-gene expression MSE and all unordered pair-difference MSE.

    ``alpha`` weights the expression term: ``alpha * mse + (1-alpha) * pair``.
    Both inputs must refer to at least two individuals of the same gene.
    """

    if predictions.ndim != 1 or targets.ndim != 1:
        raise ValueError("Predictions and targets must be one-dimensional within-gene vectors")
    if predictions.shape != targets.shape or predictions.numel() < 2:
        raise ValueError("Predictions and targets need the same shape and at least two people")
    if predictions.device != targets.device:
        raise ValueError("Predictions and targets must be on the same device")
    if not 0.0 <= float(alpha) <= 1.0:
        raise ValueError("alpha must be finite and between zero and one")
    if not torch.isfinite(predictions).all() or not torch.isfinite(targets).all():
        raise ValueError("Predictions and targets must be finite")
    prediction_values = predictions.float()
    target_values = targets.float()
    mse = F.mse_loss(prediction_values, target_values)
    left, right = torch.triu_indices(
        predictions.numel(), predictions.numel(), offset=1, device=predictions.device
    )
    pair_loss = F.mse_loss(
        prediction_values[left] - prediction_values[right],
        target_values[left] - target_values[right],
    )
    total = float(alpha) * mse + (1.0 - float(alpha)) * pair_loss
    if not all(torch.isfinite(value) for value in (total, mse, pair_loss)):
        raise FloatingPointError("Variformer loss is not finite")
    return total, mse, pair_loss


class GroupedPersonalDataset(Dataset):
    """Deterministic same-gene microbatches without sequence augmentation.

    An epoch-index pair is carried by each sampler item, so persistent loader
    workers do not depend on a mutable epoch value in the parent process.
    """

    def __init__(
        self,
        store: Any,
        targets: np.ndarray | torch.Tensor,
        people_per_gene_per_epoch: int = 256,
        micro_batch_size: int = 4,
        seed: int = 42,
    ) -> None:
        self.store = store
        self.targets = np.asarray(targets, dtype=np.float32)
        self.people_per_gene_per_epoch = int(people_per_gene_per_epoch)
        self.micro_batch_size = int(micro_batch_size)
        self.seed = int(seed)
        self.gene_count = len(store.genes)
        self.person_count = len(store.samples)
        if self.targets.shape != (self.gene_count, self.person_count):
            raise ValueError("targets must align with store genes and samples")
        if not np.isfinite(self.targets).all():
            raise ValueError("Training targets must be finite")
        if self.seed < 0 or self.gene_count < 1:
            raise ValueError("A nonnegative seed and at least one gene are required")
        if self.micro_batch_size < 2:
            raise ValueError("A microbatch needs at least two people for pair loss")
        if not self.micro_batch_size <= self.people_per_gene_per_epoch <= self.person_count:
            raise ValueError("Per-epoch people must fit within the available distinct people")
        if self.people_per_gene_per_epoch % self.micro_batch_size:
            raise ValueError("Per-epoch people must be divisible by microbatch size")
        self.items_per_gene = self.people_per_gene_per_epoch // self.micro_batch_size
        self._cached_epoch: int | None = None
        self._gene_order = np.empty(0, dtype=np.int64)
        self._person_orders: dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return self.gene_count * self.items_per_gene

    def _prepare_epoch(self, epoch: int) -> None:
        if epoch == self._cached_epoch:
            return
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, epoch, 0]))
        self._gene_order = rng.permutation(self.gene_count)
        self._person_orders.clear()
        self._cached_epoch = epoch

    def __getitem__(self, item: int | tuple[int, int]) -> dict[str, Any]:
        epoch, index = item if isinstance(item, tuple) else (0, item)
        epoch, index = int(epoch), int(index)
        if epoch < 0 or not 0 <= index < len(self):
            raise IndexError("Invalid nonnegative epoch or dataset index")
        self._prepare_epoch(epoch)
        gene_index = int(self._gene_order[index // self.items_per_gene])
        if gene_index not in self._person_orders:
            rng = np.random.default_rng(
                np.random.SeedSequence([self.seed, epoch, 1, gene_index])
            )
            self._person_orders[gene_index] = rng.permutation(self.person_count)[
                : self.people_per_gene_per_epoch
            ]
        start = (index % self.items_per_gene) * self.micro_batch_size
        sample_indices = self._person_orders[gene_index][
            start : start + self.micro_batch_size
        ].astype(np.int64, copy=True)
        sequences = np.stack(
            [
                self.store.haplotypes(
                    gene_index,
                    int(sample_index),
                    shift=0,
                    augment_reverse_complement=False,
                )
                for sample_index in sample_indices
            ]
        )
        return {
            "sequences": torch.from_numpy(sequences),
            "target": torch.from_numpy(self.targets[gene_index, sample_indices].copy()),
            "gene_index": gene_index,
            "sample_indices": torch.from_numpy(sample_indices),
        }


class EpochShardSampler(Sampler[tuple[int, int]]):
    """Shard ordered microbatches while retaining same-gene accumulation groups."""

    def __init__(
        self, dataset: GroupedPersonalDataset, rank: int, world_size: int
    ) -> None:
        self.dataset = dataset
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.epoch = 0
        if self.world_size < 1 or not 0 <= self.rank < self.world_size:
            raise ValueError("Invalid rank or world_size")
        if dataset.items_per_gene % (4 * self.world_size):
            raise ValueError("Each rank needs a multiple of four microbatches per gene")
        if len(dataset) % self.world_size:
            raise ValueError("Dataset length must be divisible by world_size")

    def __iter__(self) -> Iterator[tuple[int, int]]:
        return (
            (self.epoch, index)
            for index in range(self.rank, len(self.dataset), self.world_size)
        )

    def __len__(self) -> int:
        return len(self.dataset) // self.world_size

    def set_epoch(self, epoch: int) -> None:
        if int(epoch) < 0:
            raise ValueError("Epoch must be nonnegative")
        self.epoch = int(epoch)


DEFAULT_SETTINGS = {
    "sequence_length": 196608,
    "pretrained_model": ENFORMER_REPOSITORY,
    "learning_rate": 5e-6,
    "weight_decay": 0.01,
    "alpha": 0.5,
    "micro_batch_size": 4,
    "people_per_gene_per_epoch": 256,
    "effective_global_batch_size": 64,
    "maximum_epochs": 20,
    "early_stopping_patience": 5,
    "validation_inference_chunk": 4,
    "gradient_clip_val": 0.05,
    "precision": "bf16-mixed",
    "workers_per_device": 2,
}


def pearson_torch(prediction, observation):
    """The float32 per-gene statistic used for original checkpoint selection."""
    prediction, observation = prediction.float().reshape(-1), observation.float().reshape(-1)
    prediction, observation = prediction - prediction.mean(), observation - observation.mean()
    denominator = torch.linalg.vector_norm(prediction) * torch.linalg.vector_norm(observation)
    if denominator <= 0:
        return torch.full((), float("nan"), device=prediction.device)
    return torch.dot(prediction, observation) / denominator


class ValidationGeneDataset(Dataset):
    def __init__(self, store, targets):
        self.store = store
        self.targets = np.asarray(targets, dtype=np.float32)
        if self.targets.shape != (len(store.genes), len(store.samples)):
            raise ValueError("Validation targets and sequence IDs do not align")

    def __len__(self):
        return len(self.store.genes)

    def __getitem__(self, gene_index):
        return {
            "gene_index": torch.tensor(gene_index, dtype=torch.long),
            "sequences": torch.from_numpy(np.stack([
                self.store.haplotypes(gene_index, i) for i in range(len(self.store.samples))
            ])),
            "targets": torch.from_numpy(self.targets[gene_index]),
        }


def make_training_module(settings, model=None):
    """Import Lightning only when training is requested."""
    try:
        import lightning.pytorch as pl
    except ImportError as error:
        raise ImportError("Install GenePERC's baseline dependencies to train Variformer") from error

    class VariformerModule(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.save_hyperparameters({"settings": dict(settings)})
            self.model = model if model is not None else VariformerModel(
                pretrained_model=settings["pretrained_model"]
            )
            self.validation_rows = []

        def training_step(self, batch, batch_idx):
            predictions = self.model(batch["sequences"])
            total, individual, pairwise = variformer_loss(
                predictions, batch["target"], alpha=settings["alpha"]
            )
            for name, value in (("train_loss", total), ("individual_mse", individual),
                                ("pairwise_mse", pairwise)):
                self.log(name, value, on_step=True, on_epoch=True,
                         batch_size=int(settings["micro_batch_size"]), sync_dist=False)
            return total

        def on_validation_epoch_start(self):
            self.validation_rows.clear()

        def validation_step(self, batch, batch_idx):
            sequences = batch["sequences"].squeeze(0)
            chunk = int(settings["validation_inference_chunk"])
            predicted = torch.cat([self.model(sequences[i:i + chunk])
                                   for i in range(0, len(sequences), chunk)])
            correlation = pearson_torch(predicted, batch["targets"].squeeze(0))
            self.validation_rows.append(torch.stack([
                batch["gene_index"].reshape(()).float(), correlation.float()
            ]))

        def on_validation_epoch_end(self):
            rows = self.all_gather(torch.stack(self.validation_rows)).reshape(-1, 2)
            unique = {int(row[0].item()): row[1] for row in rows}
            values = torch.stack(list(unique.values()))
            values = values[torch.isfinite(values)]
            if not len(values):
                raise RuntimeError("All validation correlations are non-finite")
            self.log("vv_median_pearson", torch.quantile(values, 0.5), sync_dist=True)

        def configure_optimizers(self):
            return torch.optim.AdamW(
                [p for p in self.parameters() if p.requires_grad],
                lr=float(settings["learning_rate"]),
                weight_decay=float(settings["weight_decay"]),
            )

    return VariformerModule()


def load_model_checkpoint(model, checkpoint):
    """Accept original Lightning checkpoints and exported tensor state dicts."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload.get("state_dict", payload)
    if not isinstance(state, dict) or not state:
        raise ValueError("Checkpoint contains no model state")
    if all(k.startswith("model.") for k in state):
        state = {k[len("model."):]: v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return payload


def _write_json(path, value):
    import json
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _load_settings(path):
    import json
    from pathlib import Path
    settings = dict(DEFAULT_SETTINGS)
    if path:
        override = json.loads(Path(path).read_text())
        unknown = set(override).difference(settings)
        if unknown:
            raise ValueError(f"Unknown Variformer settings: {sorted(unknown)}")
        settings.update(override)
    return settings


def _train_one(args):
    import os
    from pathlib import Path
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger
    from torch.utils.data import DataLoader, DistributedSampler
    from .sequence import load_manifest, make_sequence_store

    settings = _load_settings(args.config)
    seed, devices = int(args.seed), int(args.devices)
    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    if world != devices:
        raise ValueError("Launch the public train command to start all requested devices")
    micro = int(settings["micro_batch_size"])
    effective = int(settings["effective_global_batch_size"])
    if effective % (world * micro):
        raise ValueError("Global batch size must be divisible by devices times microbatch size")
    accumulation = effective // (world * micro)
    if accumulation < 1:
        raise ValueError("Invalid gradient accumulation")
    if args.accelerator == "gpu":
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    pl.seed_everything(seed, workers=True)
    torch.set_float32_matmul_precision("medium")
    data = load_manifest(args.manifest, label_mode="train_validation")
    train_genes, val_genes = data.gene_groups["train"], data.gene_groups["validation"]
    train_people, val_people = data.person_groups["train"], data.person_groups["validation"]
    train_store = make_sequence_store(data, train_genes, train_people, int(settings["sequence_length"]))
    val_store = make_sequence_store(data, val_genes, val_people, int(settings["sequence_length"]))
    training = GroupedPersonalDataset(
        train_store, data.zscores.loc[train_genes, train_people].to_numpy(np.float32),
        people_per_gene_per_epoch=int(settings["people_per_gene_per_epoch"]),
        micro_batch_size=micro, seed=seed,
    )
    sampler = EpochShardSampler(training, rank, world)
    validation = ValidationGeneDataset(
        val_store, data.zscores.loc[val_genes, val_people].to_numpy(np.float32)
    )
    options = dict(num_workers=int(settings["workers_per_device"]),
                   pin_memory=args.accelerator == "gpu", persistent_workers=False)
    train_loader = DataLoader(training, batch_size=None, sampler=sampler, **options)
    val_loader = DataLoader(validation, batch_size=1, sampler=DistributedSampler(
        validation, num_replicas=world, rank=rank, shuffle=False
    ), **options)
    root = Path(args.output_dir) / f"seed{seed}"
    root.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        _write_json(root / "run_config.json", dict(
            method="Variformer", seed=seed, settings=settings, devices=devices,
            manifest=str(Path(args.manifest).resolve()),
            gene_splits={k: list(v) for k, v in data.gene_groups.items()},
            individual_splits={k: list(v) for k, v in data.person_groups.items()},
            checkpoint_selection="validation_gene_validation_person_median_Pearson",
        ))

    class SetSamplerEpoch(Callback):
        def on_train_epoch_start(self, trainer, module):
            sampler.set_epoch(trainer.current_epoch)

    best = ModelCheckpoint(dirpath=root / "checkpoints", filename="best-{epoch:02d}-{step}",
                           monitor="vv_median_pearson", mode="max", save_top_k=1, save_last=True)
    trainer = pl.Trainer(
        accelerator=args.accelerator, devices=devices,
        strategy="ddp_find_unused_parameters_true" if devices > 1 else "auto",
        precision=settings["precision"] if args.accelerator == "gpu" else "32-true",
        max_epochs=int(settings["maximum_epochs"]), accumulate_grad_batches=accumulation,
        gradient_clip_val=float(settings["gradient_clip_val"]),
        use_distributed_sampler=False, num_sanity_val_steps=0,
        callbacks=[best, SetSamplerEpoch(), EarlyStopping(
            monitor="vv_median_pearson", mode="max",
            patience=int(settings["early_stopping_patience"]), min_delta=0, check_finite=True,
        )], logger=CSVLogger(save_dir=root / "logs", name="training"),
        enable_progress_bar=False, log_every_n_steps=10,
    )
    try:
        trainer.fit(make_training_module(settings), train_loader, val_loader)
        if trainer.is_global_zero:
            _write_json(root / "selected_model.json", dict(
                method="Variformer", seed=seed, checkpoint=best.best_model_path,
                validation_median_pearson=float(best.best_model_score), settings=settings,
            ))
    finally:
        train_store.close()
        val_store.close()


def _train(args):
    import os
    import subprocess
    import sys
    from pathlib import Path
    if int(args.devices) < 1 or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Use positive device count and distinct training seeds")
    for seed in args.seeds:
        output = Path(args.output_dir) / f"seed{seed}"
        if (output / "selected_model.json").exists() or (output / "checkpoints").exists():
            raise FileExistsError(f"Refusing to overwrite existing training: {output}")
        env = dict(os.environ)
        env.setdefault("OMP_NUM_THREADS", "4")
        env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                   "--nnodes=1", f"--nproc-per-node={args.devices}", "-m",
                   "geneperc.baselines.variformer", "_train", "--manifest", args.manifest,
                   "--output-dir", args.output_dir, "--seed", str(seed),
                   "--devices", str(args.devices), "--accelerator", args.accelerator]
        if args.config:
            command += ["--config", args.config]
        subprocess.run(command, env=env, check=True)


def _selected_ids(values, fallback):
    from pathlib import Path
    if values is None:
        return list(fallback)
    if len(values) == 1 and Path(values[0]).is_file():
        return np.loadtxt(values[0], dtype=str, ndmin=1).tolist()
    if len(set(values)) != len(values):
        raise ValueError("Repeated requested IDs")
    return list(values)


def _predict(args):
    import contextlib
    from pathlib import Path
    from .sequence import load_manifest, make_sequence_store
    settings = _load_settings(args.config)
    if args.pretrained_model:
        settings["pretrained_model"] = args.pretrained_model
    data = load_manifest(args.manifest)
    genes = _selected_ids(args.genes, data.gene_groups[args.gene_split])
    people = _selected_ids(args.sample_ids, data.person_groups[args.individual_split])
    if not genes or not people:
        raise ValueError("Prediction needs at least one gene and person")
    if Path(args.output).exists():
        raise FileExistsError(f"Refusing to overwrite predictions: {args.output}")
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", 0 if device.index is None else device.index)
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("medium")
    model = VariformerModel(pretrained_model=settings["pretrained_model"])
    load_model_checkpoint(model, args.checkpoint)
    model.to(device).eval().requires_grad_(False)
    store = make_sequence_store(data, genes, people, int(settings["sequence_length"]))
    predictions = []
    chunk = int(settings["validation_inference_chunk"])
    try:
        for gi, gene in enumerate(genes):
            values = []
            for start in range(0, len(people), chunk):
                tokens = np.stack([store.haplotypes(gi, i)
                                   for i in range(start, min(start + chunk, len(people)))])
                mixed = (torch.autocast("cuda", dtype=torch.bfloat16)
                         if device.type == "cuda" else contextlib.nullcontext())
                with torch.inference_mode(), mixed:
                    values.append(model(torch.from_numpy(tokens).to(device)).float().cpu().numpy())
            predictions.append(np.concatenate(values))
    finally:
        store.close()
    prediction = np.stack(predictions)
    if not np.isfinite(prediction).all():
        raise ValueError("Model returned non-finite predictions")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, prediction=prediction,
                        target=data.zscores.loc[genes, people].to_numpy(float),
                        gene_ids=np.asarray(genes), sample_ids=np.asarray(people),
                        model_ids=np.asarray(["Variformer"]))


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "_train"):
        train = subparsers.add_parser(name)
        train.add_argument("--manifest", required=True)
        train.add_argument("--output-dir", required=True)
        train.add_argument("--config")
        train.add_argument("--devices", type=int, default=4)
        train.add_argument("--accelerator", choices=("gpu", "cpu"), default="gpu")
        if name == "train":
            train.add_argument("--seeds", nargs="+", type=int, default=[41, 42, 43])
        else:
            train.add_argument("--seed", type=int, required=True)
    predict = subparsers.add_parser("predict")
    predict.add_argument("--manifest", required=True)
    predict.add_argument("--checkpoint", required=True)
    predict.add_argument("--output", required=True)
    predict.add_argument("--config")
    predict.add_argument("--pretrained-model", help="Local Enformer directory or Hugging Face model ID")
    predict.add_argument("--device", default="cuda")
    predict.add_argument("--gene-split", choices=("train", "validation", "test"), default="test")
    predict.add_argument("--individual-split", choices=("train", "validation", "test"), default="test")
    predict.add_argument("--genes", nargs="+", help="Gene IDs, or a text file with one ID per line")
    predict.add_argument("--sample-ids", nargs="+", help="Individual IDs, or a text file with one ID per line")
    args = parser.parse_args(argv)
    if args.command == "train":
        _train(args)
    elif args.command == "_train":
        _train_one(args)
    else:
        _predict(args)


if __name__ == "__main__":
    main()
