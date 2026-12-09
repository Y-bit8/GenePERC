"""Train and evaluate the R-SAGE/P-SAGE implementations used in Figure 2."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _ids(value):
    return np.loadtxt(value, dtype=str, ndmin=1).tolist() if value else None


def _config(path):
    return json.loads(Path(path).read_text())


def _check_run_configuration(folder, record):
    path = Path(folder) / "run_config.json"
    if path.exists():
        if json.loads(path.read_text()) != record:
            raise ValueError("SAGE output directory has different inputs or training settings; use a new --output-dir")
    elif (Path(folder) / "checkpoints" / "last.ckpt").exists():
        raise ValueError("Cannot resume SAGE without its original run_config.json")


def _evaluation_targets(inputs, genes, people):
    import pandas as pd
    with np.load(inputs.path("expression"), allow_pickle=False) as z:
        gi = pd.Index(z["gene_ids"].astype(str)).get_indexer(genes)
        pi = pd.Index(z["sample_ids"].astype(str)).get_indexer(people)
        if (gi < 0).any() or (pi < 0).any():
            raise ValueError("Expression is missing prediction IDs")
        target = z["train_zscore"][np.ix_(gi, pi)].astype(np.float64)
    if not np.isfinite(target).all():
        raise ValueError("Non-finite evaluation targets")
    return target


def _parent(rsage_dir, seed):
    for folder in (Path(rsage_dir) / "rsage" / f"seed{seed}", Path(rsage_dir) / f"seed{seed}"):
        selection = folder / "selection.json"
        if selection.exists():
            record = json.loads(selection.read_text())
            checkpoint = folder / record["checkpoint"]
            if record["method"] != "rsage" or int(record["seed"]) != seed:
                raise ValueError("P-SAGE requires the selected same-seed R-SAGE parent")
            if _sha256(checkpoint) != record["checkpoint_sha256"]:
                raise ValueError("R-SAGE parent checkpoint hash differs from its selection record")
            return checkpoint
    raise FileNotFoundError(f"No selected R-SAGE seed {seed} below {rsage_dir}")


def train(args):
    if len(args.seeds) > 1:
        # Separate processes keep Lightning's DDP script relaunch inside one seed.
        for seed in args.seeds:
            command = [sys.executable, "-m", "geneperc.baselines.sage", "train",
                       "--method", args.method, "--manifest", str(args.manifest),
                       "--output-dir", str(args.output_dir), "--seeds", str(seed),
                       "--devices", str(args.devices), "--accelerator", args.accelerator,
                       "--config", str(args.config)]
            for flag, value in (("--rsage-dir", args.rsage_dir), ("--workers", args.workers),
                                ("--max-epochs", args.max_epochs),
                                ("--limit-train-batches", args.limit_train_batches),
                                ("--limit-val-batches", args.limit_val_batches)):
                if value is not None:
                    command.extend([flag, str(value)])
            subprocess.run(command, check=True)
        return

    import pytorch_lightning as pl
    import torch
    from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
    from pytorch_lightning.loggers import CSVLogger
    from torch.utils.data import DataLoader, DistributedSampler
    from geneperc.baselines.sage_data import SageInputs, SagePersonalDataset, SageReferenceDataset
    from geneperc.baselines.sage_model import (METRIC, PersonalSage, ReferenceSage,
                                              initialize_from_reference, verify_upstream)
    from geneperc.baselines.sage_sampler import ExactGlobalBatchSampler, ResumableDataLoader

    verify_upstream()
    cfg = _config(args.config)
    seed = args.seeds[0]
    pl.seed_everything(seed, workers=True)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    inputs = SageInputs(args.manifest)
    settings = cfg["training"]
    folder = args.output_dir.resolve() / args.method / f"seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    workers = args.workers if args.workers is not None else settings["workers_per_device"]
    data_settings = dict(input_length=cfg["model"]["input_length"], labels=True)
    val_genes = inputs.splits["gene_splits"]["validation"]
    val_people = inputs.splits["individual_splits"]["validation"]
    validation = SagePersonalDataset(inputs, val_genes, val_people, **data_settings)
    train_genes = inputs.splits["gene_splits"]["train"]
    common_loader = dict(num_workers=workers, pin_memory=args.accelerator == "gpu",
                         persistent_workers=workers > 0)
    reference_checkpoint = None
    if args.method == "rsage":
        training = SageReferenceDataset(inputs, input_length=cfg["model"]["input_length"])
        sampler = DistributedSampler(training, num_replicas=args.devices, rank=rank,
                                     shuffle=True, seed=seed)
        train_loader = DataLoader(training, batch_size=settings["reference_local_batch_size"],
                                  sampler=sampler, **common_loader)
        model = ReferenceSage(**cfg["model"])
        val_datasets = [validation]
        val_batch = settings["reference_local_batch_size"]
        callback = None
    else:
        if args.rsage_dir is None:
            raise ValueError("P-SAGE training requires --rsage-dir with same-seed R-SAGE selections")
        reference_checkpoint = _parent(args.rsage_dir, seed)
        training = SagePersonalDataset(inputs, train_genes, inputs.train_samples, **data_settings)
        sampler = ExactGlobalBatchSampler(len(train_genes), len(inputs.train_samples),
                                         settings["personal_global_batch_size"], args.devices, seed)
        train_loader = ResumableDataLoader(training, batch_sampler=sampler, **common_loader)
        personal_kwargs = dict(cfg["personal_model"], num_train_regions=len(train_genes),
                               num_val_regions=len(val_genes), num_training_subs=len(inputs.train_samples),
                               exact_global_batch_size=settings["personal_global_batch_size"],
                               model_save_dir=str(folder), include_train_regions_val_subs_dataloader=True)
        model = PersonalSage(**cfg["model"], **personal_kwargs)
        initialize_from_reference(model, reference_checkpoint)
        seen_validation = SagePersonalDataset(inputs, train_genes, val_people, **data_settings)
        val_datasets = [seen_validation, validation]
        val_batch = settings["personal_validation_batch_size"]

        class SetSamplerEpoch(pl.Callback):
            def on_train_epoch_start(self, trainer, pl_module):
                trainer.train_dataloader.batch_sampler.set_epoch(trainer.current_epoch)

            def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
                trainer.train_dataloader.batch_sampler.mark_consumed(batch_idx + 1)

        callback = SetSamplerEpoch()
    validation_loaders = [DataLoader(dataset, batch_size=val_batch,
                                    sampler=DistributedSampler(dataset, num_replicas=args.devices,
                                                               rank=rank, shuffle=False, drop_last=False),
                                    **common_loader) for dataset in val_datasets]
    checkpoint = ModelCheckpoint(dirpath=folder / "checkpoints", filename="best",
                                 monitor=METRIC, mode="max", save_top_k=1, save_last=True,
                                 enable_version_counter=False)
    callbacks = [checkpoint, EarlyStopping(monitor=METRIC, mode="max",
                                          patience=settings["early_stopping_patience"],
                                          check_on_train_epoch_end=False)]
    if callback is not None:
        callbacks.append(callback)
    record = dict(method=args.method, seed=seed, config=cfg,
                  manifest_sha256=_sha256(args.manifest), training_genes=len(training.genes),
                  validation_genes=len(val_genes), training_individuals=len(inputs.train_samples),
                  validation_individuals=len(val_people), test_labels_used=False,
                  devices=args.devices, accelerator=args.accelerator, workers=workers,
                  maximum_epochs=args.max_epochs or settings["maximum_epochs"],
                  limit_train_batches=args.limit_train_batches, limit_val_batches=args.limit_val_batches)
    if reference_checkpoint is not None:
        record.update(parent_seed=seed, parent_checkpoint_sha256=_sha256(reference_checkpoint))
    _check_run_configuration(folder, record)
    if rank == 0 and not (folder / "run_config.json").exists():
        _write_json(folder / "run_config.json", record)
    trainer = pl.Trainer(accelerator=args.accelerator, devices=args.devices,
                         strategy="ddp" if args.devices > 1 else "auto",
                         use_distributed_sampler=False, precision=settings["precision"],
                         max_epochs=args.max_epochs or settings["maximum_epochs"],
                         callbacks=callbacks, logger=CSVLogger(folder / "logs", name="training"),
                         gradient_clip_val=settings["gradient_clip"], enable_progress_bar=False,
                         num_sanity_val_steps=0, log_every_n_steps=max(1, len(train_loader)),
                         limit_train_batches=args.limit_train_batches if args.limit_train_batches is not None else 1.0,
                         limit_val_batches=args.limit_val_batches if args.limit_val_batches is not None else 1.0)
    last = folder / "checkpoints" / "last.ckpt"
    trainer.fit(model, train_dataloaders=train_loader,
                val_dataloaders=validation_loaders if args.method == "psage" else validation_loaders[0],
                ckpt_path=str(last) if last.exists() else None)
    if trainer.is_global_zero:
        best = Path(checkpoint.best_model_path)
        result = dict(method=args.method, seed=seed, checkpoint=str(best.relative_to(folder)),
                      checkpoint_sha256=_sha256(best), selection_metric=METRIC,
                      selection_score=float(checkpoint.best_model_score), test_labels_used=False)
        if reference_checkpoint is not None:
            result.update(parent_seed=seed, parent_checkpoint_sha256=_sha256(reference_checkpoint))
        _write_json(folder / "selection.json", result)
    for dataset in [training, *val_datasets]:
        dataset.close()


def predict(args):
    import torch
    from torch.utils.data import DataLoader
    from geneperc.baselines.sage_data import SageInputs, SagePersonalDataset
    from geneperc.baselines.sage_model import load_model, verify_upstream

    verify_upstream()
    cfg = _config(args.config)
    inputs = SageInputs(args.manifest)
    genes = _ids(args.genes) or inputs.splits["gene_splits"]["test"]
    people = _ids(args.sample_ids) or inputs.splits["individual_splits"]["test"]
    model = load_model(args.method, args.checkpoint, args.device).eval().requires_grad_(False)
    if int(model.hparams.input_length) != cfg["model"]["input_length"]:
        raise ValueError("Checkpoint and configured SAGE input lengths differ")
    settings = cfg["prediction"]
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = settings["reference_tf32_matmul" if args.method == "rsage" else "personal_tf32_matmul"]
    torch.backends.cudnn.allow_tf32 = settings["tf32_cudnn"]
    torch.backends.cudnn.benchmark = settings["cudnn_benchmark"]
    batch_size = args.batch_size or settings["reference_batch_size" if args.method == "rsage" else "personal_batch_size"]
    rows = []
    for gene in genes:
        dataset = SagePersonalDataset(inputs, [gene], people, labels=False,
                                      input_length=cfg["model"]["input_length"], cache_genes=1)
        values = []
        try:
            with torch.inference_mode():
                for batch in DataLoader(dataset, batch_size=batch_size, num_workers=args.workers):
                    x = batch[0]
                    count = len(x)
                    # Match the original evaluator's fixed batch size at the tail.
                    if count < batch_size:
                        x = torch.cat([x, x[-1:].expand(batch_size - count, -1, -1, -1)])
                    x = x.to(args.device)
                    if args.method == "psage":
                        predicted = model(x)[:, 1]
                    else:
                        predicted = (model(x[:, 1, :4])[:, 0] + model(x[:, 1, 4:])[:, 0]) * .5
                    values.append(predicted.float().cpu().numpy()[:count])
        finally:
            dataset.close()
        rows.append(np.concatenate(values))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    seed = int(args.seed if args.seed is not None else saved.get("seed", -1))
    # The original model hparams omit seed; new run metadata lives next to checkpoints.
    run_path = args.checkpoint.parent.parent / "run_config.json"
    if args.seed is None and run_path.exists():
        seed = int(json.loads(run_path.read_text()).get("seed", seed))
    # Labels are joined only after the frozen model has generated all predictions.
    target = _evaluation_targets(inputs, genes, people)
    np.savez_compressed(args.output, gene_ids=np.asarray(genes), sample_ids=np.asarray(people),
                        prediction=np.stack(rows), target=target,
                        model_id=np.array("R-SAGE" if args.method == "rsage" else "P-SAGE"),
                        checkpoint_sha256=np.array(_sha256(args.checkpoint)), seed=np.array(seed))


def main(argv=None):
    root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "predict"):
        p = sub.add_parser(name)
        p.add_argument("--method", choices=("rsage", "psage"), required=True)
        p.add_argument("--manifest", type=Path, required=True)
        p.add_argument("--config", type=Path, default=root / "baselines/configs/sage.json")
        p.add_argument("--workers", type=int, default=None if name == "train" else 0)
        if name == "train":
            p.add_argument("--output-dir", type=Path, required=True)
            p.add_argument("--rsage-dir", type=Path)
            p.add_argument("--seeds", nargs="+", type=int, default=[41, 42, 43])
            p.add_argument("--devices", type=int, default=4)
            p.add_argument("--accelerator", choices=("gpu", "cpu"), default="gpu")
            p.add_argument("--max-epochs", type=int)
            p.add_argument("--limit-train-batches", type=int)
            p.add_argument("--limit-val-batches", type=int)
        else:
            p.add_argument("--checkpoint", type=Path, required=True)
            p.add_argument("--output", type=Path, required=True)
            p.add_argument("--device", default="cuda")
            p.add_argument("--batch-size", type=int)
            p.add_argument("--seed", type=int, help="Seed label for legacy checkpoints without run metadata")
            p.add_argument("--genes", type=Path, help="Optional gene-ID text file")
            p.add_argument("--sample-ids", type=Path, help="Optional individual-ID text file")
    args = parser.parse_args(argv)
    {"train": train, "predict": predict}[args.command](args)


if __name__ == "__main__":
    main()
