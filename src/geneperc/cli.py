"""Command line interfaces for frozen-feature prediction and reproduction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import iter_gene_batches
from .inference import GenePERCEnsemble


def _load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name].copy() for name in data.files}


def _save_npz(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # File handles preserve the exact user-provided output name.
    with path.open("wb") as stream:
        np.savez_compressed(stream, **values)


def _save_json(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")


def _prediction_model(args):
    if args.checkpoint:
        from .checkpoint import load_geneperc_checkpoint
        return load_geneperc_checkpoint(args.checkpoint, device=args.device)
    return GenePERCEnsemble(args.model_dir, args.device)


def parser() -> argparse.ArgumentParser:
    main = argparse.ArgumentParser(prog="geneperc", description="GenePERC frozen-feature prediction and small-head training")
    main.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads (default: 1)")
    commands = main.add_subparsers(dest="command", required=True)
    predict = commands.add_parser("predict", help="Predict one gene from a precomputed feature NPZ")
    predict.add_argument("--input", required=True)
    predict.add_argument("--output", required=True)
    prediction_weights = predict.add_mutually_exclusive_group()
    prediction_weights.add_argument("--model-dir")
    prediction_weights.add_argument("--checkpoint", help="Combined GenePERC .pt checkpoint")
    predict.add_argument("--device", default="cpu")
    predict.add_argument("--base-only", action="store_true")
    panel = commands.add_parser("predict-panel", help="Predict a processed panel in saved gene/sample order")
    panel.add_argument("--panel", required=True)
    panel.add_argument("--gene-split", default="test", help="Named gene split from panel metadata")
    panel.add_argument("--individual-split", default="test", help="Named individual split from panel metadata")
    panel.add_argument("--output", required=True)
    panel_weights = panel.add_mutually_exclusive_group()
    panel_weights.add_argument("--model-dir")
    panel_weights.add_argument("--checkpoint", help="Combined GenePERC .pt checkpoint")
    panel.add_argument("--device", default="cpu")
    panel.add_argument("--base-only", action="store_true")
    panel.add_argument("--include-target", action="store_true", help="Include exported expression for evaluation; never used by prediction")
    fit = commands.add_parser("fit-correction", help="Fit regulatory residual correction on TRAIN features")
    source = fit.add_mutually_exclusive_group(required=True)
    source.add_argument("--panel", help="Processed panel: reads training genes/individuals only")
    source.add_argument("--input", help="TRAIN NPZ: regulatory_scaled[G,N,44],target[G,N],base_prediction[S,G,N]")
    fit.add_argument("--output", required=True)
    fit.add_argument("--model-dir")
    fit.add_argument("--recompute-base", action="store_true", help="Infer TRAIN base scores with --model-dir instead of locked panel scores")
    fit.add_argument("--device", default="cpu")
    fit.add_argument("--penalties", type=float, nargs=3, default=(0.01, 0.0, 0.0), metavar=("CHROM", "CONTEXT", "LINKED"))
    train = commands.add_parser("train-base", help="Train small heads on frozen features; select using validation only")
    train.add_argument("--panel", required=True)
    train.add_argument("--output-dir", required=True)
    train.add_argument("--seeds", nargs="+", type=int, default=[41, 42, 43])
    train.add_argument("--max-epochs", type=int, default=20)
    train.add_argument("--patience", type=int, default=5)
    train.add_argument("--learning-rate", type=float, default=0.0003)
    train.add_argument("--weight-decay", type=float, default=0.00001)
    train.add_argument("--gene-batch-size", type=int, default=4)
    train.add_argument("--gradient-clip-norm", type=float, default=5.0)
    train.add_argument("--architecture", choices=("edge", "node"), default="edge")
    train.add_argument("--variant", choices=("base", "condition", "skip", "condition_skip"), default="condition_skip")
    train.add_argument("--device", default="cpu")
    return main


def main(argv=None):
    args = parser().parse_args(argv)
    if args.threads < 1:
        raise ValueError("--threads must be positive")
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.command == "predict":
        values = _load_npz(args.input)
        output = _prediction_model(args).predict(values, base_only=args.base_only)
        for name in ("gene_id", "sample_ids", "target"):
            if name in values:
                output[name] = values[name]
        _save_npz(args.output, output)
    elif args.command == "predict-panel":
        model = _prediction_model(args)
        rows, gene_ids, target = [], [], []
        sample_ids = None
        for values in iter_gene_batches(args.panel, args.gene_split, args.individual_split, include_target=args.include_target):
            if sample_ids is None:
                sample_ids = np.asarray(values["sample_ids"])
            elif not np.array_equal(sample_ids, values["sample_ids"]):
                raise ValueError("Inconsistent sample ordering across genes")
            rows.append(model.predict(values, base_only=args.base_only))
            gene_ids.append(values["gene_id"])
            if args.include_target:
                target.append(values["target"])
        if not rows:
            raise ValueError("Requested panel split contains no genes")
        # Scalar-per-person ensemble arrays are [G,N]; member arrays [S,G,N].
        output = {key: np.stack([row[key] for row in rows], axis=1 if rows[0][key].ndim == 2 else 0) for key in rows[0]}
        output.update(gene_ids=np.asarray(gene_ids), sample_ids=sample_ids, seeds=np.asarray(model.seeds))
        if target:
            output["target"] = np.stack(target)
        _save_npz(args.output, output)
    elif args.command == "fit-correction":
        from .training import fit_correction, fit_panel_correction
        if args.panel:
            result = fit_panel_correction(args.panel, args.model_dir, recompute_base=args.recompute_base,
                                          device=args.device, penalties=args.penalties)
        else:
            values = _load_npz(args.input)
            features = values.get("regulatory_scaled", values.get("B44_scaled"))
            base = values.get("base_prediction", values.get("parent_prediction"))
            result = fit_correction(features, values["target"], base, args.penalties)
            if "seeds" in values:
                result["seeds"] = values["seeds"]
        manifest = None
        manifest_path = None
        if args.model_dir:
            model_dir = Path(args.model_dir)
            manifest_path = model_dir / "manifest.json"
            candidate = json.loads(manifest_path.read_text())
            if Path(args.output).resolve() == (model_dir / candidate["regulatory_coefficients"]).resolve():
                if "seeds" not in result or result["seeds"].astype(int).tolist() != [int(member["seed"]) for member in candidate["members"]]:
                    raise ValueError("Correction member seed order differs from model manifest")
                manifest = candidate
        _save_npz(args.output, result)
        _save_json(Path(args.output).with_suffix(".json"), {
            "fit_split": "training genes / training individuals", "fit_rows": int(result["fit_rows"]),
            "fit_genes": int(result["fit_genes"]), "block_penalties": list(args.penalties),
            "validation_or_test_used": False})
        if manifest is not None:
            manifest["regulatory_fitted"] = True
            _save_json(manifest_path, manifest)
    elif args.command == "train-base":
        from .training import train_base
        train_base(args.panel, args.output_dir, seeds=args.seeds, device=args.device,
                   max_epochs=args.max_epochs, patience=args.patience, learning_rate=args.learning_rate,
                   weight_decay=args.weight_decay, gene_batch_size=args.gene_batch_size,
                   gradient_clip_norm=args.gradient_clip_norm, architecture=args.architecture, variant=args.variant)
    return 0
