"""Pairwise Enformer fine-tuning from explicitly prepared diploid sequences.

The model and optimization protocol follow the fine-tuning run supplying the
paper's seed-42 features. This module has no dependency on research-tree paths.
Prepared sequence files must satisfy the documented hg19/SNV/strand contract.
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint_sequential
from torch.utils.data import DataLoader, Dataset

try:
    import lightning.pytorch as pl
except ImportError:
    pl = None

VALIDATION_METRIC = "validation_gene_validation_person"
COMPLEMENT = np.asarray([3, 2, 1, 0, 4], dtype=np.uint8)


def _checkpointed_trunk(backbone, x):
    x = backbone.stem(x.transpose(1, 2))
    x = backbone.conv_tower(x).transpose(1, 2)
    x = checkpoint_sequential(backbone.transformer, len(backbone.transformer), x, use_reentrant=False)
    return backbone.final_pointwise(backbone.crop_final(x))


class FineTunedEnformer(nn.Module):
    """Trainable Enformer, three-bin attention pool and diploid scalar readout."""
    def __init__(self, backbone, target_length=896, central_bin_start=447,
                 central_bins=3, gradient_checkpointing=True):
        super().__init__()
        self.backbone = backbone
        self.target_length = int(target_length)
        self.central_bin_start = int(central_bin_start)
        self.central_bins = int(central_bins)
        if not 0 <= self.central_bin_start <= self.target_length - self.central_bins:
            raise ValueError("Central bins exceed the Enformer output window")
        if gradient_checkpointing:
            backbone.use_checkpointing = True
            backbone.trunk_checkpointed = MethodType(_checkpointed_trunk, backbone)
        dimension = int(backbone.dim) * 2
        self.attention_pool = _ScalarAttentionPool(dimension)
        self.prediction_head = nn.Linear(dimension, 1)

    def forward(self, sequences):
        # Tokens [people,2,L], or float one-hot [people,2,L,4]. N is zero
        # for the original training token encoder, rather than a fifth channel.
        if sequences.ndim == 3 and sequences.shape[1] == 2:
            x = F.one_hot(sequences.long().clamp(0, 4), num_classes=5)[..., :4].float()
        elif sequences.ndim == 4 and sequences.shape[1] == 2 and sequences.shape[-1] == 4:
            x = sequences.float()
        else:
            raise ValueError("Expected diploid tokens [N,2,L] or one-hot [N,2,L,4]")
        people = len(x)
        x = x.reshape(-1, x.shape[-2], 4)
        embeddings = self.backbone(x, return_only_embeddings=True, target_length=self.target_length)
        selected = embeddings[:, self.central_bin_start:self.central_bin_start + self.central_bins]
        return self.prediction_head(self.attention_pool(selected)).reshape(people, 2).mean(1)


class _ScalarAttentionPool(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.attention = nn.Linear(dimension, 1)

    def forward(self, values):
        return (values * self.attention(values).softmax(dim=-2)).sum(dim=-2)


def pairwise_loss(model, batch):
    return F.mse_loss(model(batch["seq1"]) - model(batch["seq2"]), batch["target_difference"].float())


def pearson(prediction, observation):
    x, y = prediction.float().reshape(-1), observation.float().reshape(-1)
    x, y = x - x.mean(), y - y.mean()
    denominator = torch.linalg.vector_norm(x) * torch.linalg.vector_norm(y)
    return torch.dot(x, y) / denominator if denominator > 0 else x.new_tensor(float("nan"))


class PreparedSequenceStore:
    """Read strand-oriented, flank-padded per-gene diploid arrays by split."""
    def __init__(self, manifest, split, random_shift_max=0):
        if split not in ("train", "validation"):
            raise ValueError("Fine-tuning opens training and validation partitions only")
        path = Path(manifest)
        self.root = path.parent
        self.metadata = json.loads(path.read_text())
        self.genes = list(self.metadata["gene_splits"][split])
        self.samples = list(self.metadata["individual_splits"][split])
        for key in ("gene_splits", "individual_splits"):
            groups = self.metadata[key]
            ids = [value for values in groups.values() for value in values]
            if len(set(ids)) != len(ids):
                raise ValueError(f"Overlapping {key}")
        if not self.genes or len(self.samples) < 2:
            raise ValueError("Each training/validation partition requires genes and at least two people")
        all_samples = list(self.metadata["sample_ids"])
        if len(set(all_samples)) != len(all_samples):
            raise ValueError("Repeated sample_ids")
        self.indices = np.asarray([all_samples.index(sample) for sample in self.samples])
        self.input_length = int(self.metadata["sequence_length"])
        self.margin = int(self.metadata["flank_margin"])
        if self.margin < random_shift_max or self.metadata.get("strand_orientation") != "gene":
            raise ValueError("Input must be gene-oriented with enough flanking bases for random shifts")
        record = self.metadata["label_tables"][split]
        with np.load(self.root / record["path"], allow_pickle=False) as z:
            if z["gene_ids"].astype(str).tolist() != self.genes or z["sample_ids"].astype(str).tolist() != self.samples:
                raise ValueError(f"{split} expression order differs from the sequence manifest")
            self.targets = z["target"].astype(np.float32)
        if self.targets.shape != (len(self.genes), len(self.samples)) or not np.isfinite(self.targets).all():
            raise ValueError("Expression target shape or values are invalid")
        self._cached_gene, self._cached_array = None, None

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_cached_gene"] = state["_cached_array"] = None
        return state

    def haplotypes(self, gene_index, person_index, shift=0, reverse=False):
        gene = self.genes[int(gene_index)]
        if gene != self._cached_gene:
            path = self.root / self.metadata.get("gene_directory", "genes") / f"{gene}.npy"
            values = np.load(path, mmap_mode="r", allow_pickle=False)
            expected = (len(self.metadata["sample_ids"]), 2, self.input_length + 2 * self.margin)
            if values.shape not in (expected, (*expected, 4)):
                raise ValueError(f"Wrong prepared DNA shape for {gene}: {values.shape}")
            self._cached_gene, self._cached_array = gene, values
        sign = 1 if self.metadata["gene_strands"][gene] == "+" else -1
        start = self.margin + sign * int(shift)
        if start < 0 or start + self.input_length > self._cached_array.shape[2]:
            raise ValueError("Requested shift exceeds prepared DNA flanks")
        values = np.array(self._cached_array[self.indices[int(person_index)], :, start:start + self.input_length], copy=True)
        if values.ndim == 2:
            if not np.issubdtype(values.dtype, np.integer) or values.min() < 0 or values.max() > 4:
                raise ValueError("DNA tokens must be integers 0=A,1=C,2=G,3=T,4=N")
            if reverse:
                values = COMPLEMENT[values[:, ::-1]].copy()
        else:
            if not np.isfinite(values).all():
                raise ValueError("Non-finite one-hot DNA")
            if reverse:
                values = values[:, ::-1, ::-1].copy()
        return values


class PairwiseTrainDataset(Dataset):
    def __init__(self, store, config):
        self.store, self.config = store, config
        self.epoch = mp.Value("i", 0, lock=False)

    def set_epoch(self, epoch):
        self.epoch.value = int(epoch)

    def __len__(self):
        return len(self.store.genes) * int(self.config["train_pairs_per_gene"])

    def __getitem__(self, index):
        gene = int(index) % len(self.store.genes)
        seed = int(self.config["seed"]) + 1000003 * self.epoch.value + 97409 * gene + int(index)
        rng = np.random.default_rng(seed % (2**63 - 1))
        first, second = rng.choice(len(self.store.samples), size=2, replace=False)
        maximum = int(self.config["random_shift_max"])
        shift = int(rng.integers(-maximum, maximum + 1))
        reverse = bool(rng.random() < float(self.config["reverse_complement_probability"]))
        return {"seq1": torch.from_numpy(self.store.haplotypes(gene, first, shift, reverse)),
                "seq2": torch.from_numpy(self.store.haplotypes(gene, second, shift, reverse)),
                "target_difference": torch.tensor(self.store.targets[gene, first] - self.store.targets[gene, second])}


class ValidationGeneDataset(Dataset):
    def __init__(self, store):
        self.store = store

    def __len__(self):
        return len(self.store.genes)

    def __getitem__(self, index):
        return {"gene_index": torch.tensor(index),
                "sequences": torch.from_numpy(np.stack([self.store.haplotypes(index, person) for person in range(len(self.store.samples))])),
                "targets": torch.from_numpy(self.store.targets[index])}


class EnformerTrainingModule(pl.LightningModule if pl is not None else nn.Module):
    def __init__(self, model, config):
        if pl is None:
            raise ImportError("Enformer fine-tuning requires lightning>=2.3,<3")
        super().__init__()
        self.model, self.config_data = model, dict(config)
        self._validation = []

    def training_step(self, batch, batch_index):
        loss = pairwise_loss(self.model, batch)
        self.log("train_loss", loss, on_step=True, on_epoch=True, sync_dist=True)
        return loss

    def on_train_epoch_start(self):
        self.trainer.train_dataloader.dataset.set_epoch(self.current_epoch)

    def on_validation_epoch_start(self):
        self._validation = []

    def validation_step(self, batch, batch_index):
        sequences, target = batch["sequences"].squeeze(0), batch["targets"].squeeze(0)
        chunk = int(self.config_data["validation_inference_chunk"])
        prediction = torch.cat([self.model(sequences[start:start + chunk]) for start in range(0, len(sequences), chunk)])
        self._validation.append((batch["gene_index"].reshape(()), pearson(prediction, target)))

    def on_validation_epoch_end(self):
        if not self._validation:
            return
        indices = self.all_gather(torch.stack([row[0] for row in self._validation])).reshape(-1)
        values = self.all_gather(torch.stack([row[1] for row in self._validation])).reshape(-1)
        unique = {}
        for index, value in zip(indices, values):
            unique.setdefault(int(index), value)
        values = torch.stack(list(unique.values()))
        values = values[torch.isfinite(values)]
        if not len(values):
            raise FloatingPointError("All validation-gene Pearson values are undefined")
        self.log(VALIDATION_METRIC, torch.quantile(values, .5), sync_dist=True)

    def configure_optimizers(self):
        cfg = self.config_data
        optimizer = torch.optim.AdamW(self.parameters(), lr=float(cfg["learning_rate"]), weight_decay=float(cfg["weight_decay"]))
        warmup, total = int(cfg["warmup_steps"]), int(self.trainer.estimated_stepping_batches)
        def multiplier(step):
            if step < warmup:
                return float(step + 1) / max(1, warmup)
            progress = min(1., max(0., (step - warmup) / max(1, total - warmup)))
            return .5 * (1. + math.cos(math.pi * progress))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}


def build_model(config, backbone_config, pretrained_model=None, checkpoint=None):
    from enformer_pytorch import Enformer
    from enformer_pytorch.config_enformer import EnformerConfig
    if checkpoint:
        backbone = Enformer(EnformerConfig(**backbone_config))
    elif pretrained_model:
        # Original fine-tuning used the classmethod (config use_tf_gamma=false),
        # not enformer_pytorch.from_pretrained's TF-gamma conversion helper.
        backbone = Enformer.from_pretrained(str(pretrained_model))
    else:
        raise ValueError("Supply --pretrained-model or --checkpoint; random initialization is not the paper protocol")
    if bool(backbone.use_tf_gamma):
        raise ValueError("This fine-tuning protocol requires the original use_tf_gamma=false backbone")
    model = FineTunedEnformer(backbone, target_length=config["target_length"],
        central_bin_start=config["central_bin_start"], central_bins=config["central_bins"],
        gradient_checkpointing=config["gradient_checkpointing"])
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
    return model


def train(manifest, output_dir, config, backbone_config, *, pretrained_model=None,
          checkpoint=None, devices=4, accelerator="gpu", workers=2, resume=None, model=None):
    """Run one pairwise fine-tuning phase; no test expression table is opened."""
    if pl is None:
        raise ImportError("Install lightning>=2.3,<3 for fine-tuning")
    from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger
    cfg = dict(config)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "training_summary.json").exists() and not resume:
        raise FileExistsError("A completed training summary exists; choose a new output directory")
    pl.seed_everything(int(cfg["seed"]), workers=True)
    # This is the precision policy of the original fine-tuning run. Frozen
    # feature extraction separately disables TF32 for cache reproduction.
    torch.set_float32_matmul_precision("medium")
    training = PreparedSequenceStore(manifest, "train", cfg["random_shift_max"])
    validation = PreparedSequenceStore(manifest, "validation")
    for split in ("train", "validation", "test"):
        for metadata_key, config_key in (("gene_splits", "expected_gene_counts"), ("individual_splits", "expected_individual_counts")):
            if config_key in cfg and len(training.metadata[metadata_key].get(split, [])) != int(cfg[config_key][split]):
                raise ValueError(f"Prepared {split} {metadata_key} count differs from the configuration")
    if training.input_length != int(cfg["sequence_length"]) or validation.input_length != int(cfg["sequence_length"]):
        raise ValueError("Prepared DNA length differs from the training configuration")
    common = {"num_workers": workers, "pin_memory": accelerator == "gpu", "persistent_workers": workers > 0}
    train_loader = DataLoader(PairwiseTrainDataset(training, cfg), batch_size=int(cfg["local_batch_size"]), shuffle=True, **common)
    validation_loader = DataLoader(ValidationGeneDataset(validation), batch_size=1, shuffle=False, **common)
    local_batch = int(cfg["local_batch_size"])
    if int(cfg["effective_global_batch_size"]) % (local_batch * int(devices)):
        raise ValueError("Effective global batch must be divisible by devices × local batch")
    accumulation = int(cfg["effective_global_batch_size"]) // (local_batch * int(devices))
    if accumulation < 1:
        raise ValueError("Effective global batch is too small")
    if model is None:
        model = build_model(cfg, backbone_config, pretrained_model, checkpoint)
    module = EnformerTrainingModule(model, cfg)
    best = ModelCheckpoint(dirpath=output / "checkpoints", filename="best-{epoch:02d}-{step}",
                           monitor=VALIDATION_METRIC, mode="max", save_top_k=1, save_last=True,
                           save_on_train_epoch_end=False)
    class ExportEpoch(Callback):
        def on_validation_end(self, trainer, module):
            if trainer.is_global_zero and not trainer.sanity_checking:
                folder = output / "epochs"
                folder.mkdir(exist_ok=True)
                torch.save({key: value.detach().cpu() for key, value in module.model.state_dict().items()},
                           folder / f"epoch_{trainer.current_epoch:02d}.pt")
    callbacks = [best, ExportEpoch()]
    interval = int(cfg.get("resume_checkpoint_every_n_train_steps", 0))
    if interval:
        callbacks.append(ModelCheckpoint(dirpath=output / "resume_checkpoints", save_top_k=0,
                                         save_last=True, every_n_train_steps=interval))
    if cfg.get("early_stopping_enabled", False):
        callbacks.append(EarlyStopping(monitor=VALIDATION_METRIC, mode="max", patience=int(cfg["early_stopping_patience"])))
    trainer = pl.Trainer(accelerator=accelerator, devices=devices,
        strategy="ddp_find_unused_parameters_true" if devices > 1 else "auto",
        precision="32-true", max_epochs=int(cfg["maximum_epochs"]),
        accumulate_grad_batches=accumulation, gradient_clip_val=float(cfg["gradient_clip_norm"]),
        logger=CSVLogger(save_dir=output / "logs", name="training"), callbacks=callbacks,
        enable_progress_bar=False, log_every_n_steps=10, check_val_every_n_epoch=1,
        num_sanity_val_steps=0, default_root_dir=output)
    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=validation_loader, ckpt_path=resume)
    if trainer.is_global_zero:
        # Full optimizer-state checkpoints above are trusted local files, unlike
        # the tensor-only best.pt provided to the frozen extraction pipeline.
        saved = torch.load(best.best_model_path, map_location="cpu", weights_only=False)
        state = {key.removeprefix("model."): value for key, value in saved["state_dict"].items()}
        torch.save(state, output / "best.pt")
        summary = {"method": "pairwise Enformer fine-tuning", "seed": int(cfg["seed"]),
                   "epochs_completed": int(trainer.current_epoch), "global_steps": int(trainer.global_step),
                   "best_epoch_zero_based": int(saved["epoch"]),
                   "best_validation_median_pearson": float(best.best_model_score),
                   "selection": "validation genes × validation individuals median Pearson",
                   "test_expression_used": False, "sequence_source": "prepared diploid DNA arrays",
                   "training_config": cfg, "best_tensor_checkpoint": "best.pt"}
        (output / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary
