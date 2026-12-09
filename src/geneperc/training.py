"""Training and correction fitting on precomputed, frozen feature panels."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import torch

from .data import iter_gene_batches, load_gene, load_parent_predictions, panel_metadata
from .inference import GenePERCEnsemble, canonical_inputs, gene_pearson
from .model import GenePERCModel


DEFAULT_TRAINING = {
    "seeds": [41, 42, 43], "architecture": "edge", "variant": "condition_skip",
    "max_epochs": 20, "patience": 5, "learning_rate": 0.0003,
    "weight_decay": 0.00001, "gene_batch_size": 4, "gradient_clip_norm": 5.0,
}


def deterministic(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def epoch_gene_indices(number_of_genes: int, seed: int, epoch: int, batch_size: int = 4) -> np.ndarray:
    """Paper gene order: NumPy shuffle, padded to a complete gene batch."""
    if number_of_genes < 1 or batch_size < 1:
        raise ValueError("Gene count and batch size must be positive")
    indices = np.arange(number_of_genes, dtype=np.int64)
    np.random.default_rng(seed + epoch).shuffle(indices)
    padded = math.ceil(number_of_genes / batch_size) * batch_size
    return np.concatenate([indices, np.resize(indices, padded - len(indices))])


def select_validation_epoch(values, patience: int = 5, max_epochs: int = 20) -> dict:
    """Chronological strict-improvement selection from validation scores only."""
    if isinstance(patience, bool) or not isinstance(patience, int) or patience < 1:
        raise ValueError("patience must be a positive integer")
    if isinstance(max_epochs, bool) or not isinstance(max_epochs, int) or max_epochs < 1:
        raise ValueError("max_epochs must be a positive integer")
    best, selected, wait, stop = -math.inf, -1, 0, -1
    for epoch, value in enumerate(list(values)[:max_epochs]):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("Validation Pearson must be finite")
        stop = epoch
        if value > best:
            best, selected, wait = value, epoch, 0
        else:
            wait += 1
        if wait >= patience:
            break
    if selected < 0:
        raise ValueError("At least one trained-epoch validation score is required")
    return {"selected_epoch": selected, "selected_validation_pearson": best,
            "stop_epoch": stop, "early_stopped": wait >= patience, "wait_count": wait}


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def train_base(panel, output_dir, *, seeds=(41, 42, 43), device="cpu", max_epochs=20,
               patience=5, learning_rate=0.0003, weight_decay=0.00001,
               gene_batch_size=4, gradient_clip_norm=5.0, architecture="edge", variant="condition_skip") -> dict:
    """Fit small heads using TRAIN/TRAIN and select using validation/validation.

    The caller supplies the frozen sequence representations and fixed graphs.
    No test gene or test-individual expression table is opened by this routine.
    """
    select_validation_epoch([0.0], patience, max_epochs)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be nonempty and unique")
    if learning_rate <= 0 or weight_decay < 0 or gradient_clip_norm <= 0:
        raise ValueError("Invalid optimizer settings")
    metadata = panel_metadata(panel)
    train_genes = metadata["gene_splits"]["train"]
    if not train_genes or not metadata["gene_splits"]["validation"]:
        raise ValueError("Both training and validation genes are required")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Refuse accidental reuse of a completed member instead of overwriting it.
    for seed in seeds:
        if (output_dir / f"{architecture}_seed{seed}.pt").exists():
            raise FileExistsError(f"Training output already exists for seed {seed}")
    records, summaries = [], []
    for seed in seeds:
        deterministic(int(seed))
        model = GenePERCModel(architecture, variant).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6)
        best, best_state, history, wait = -math.inf, None, [], 0
        for epoch in range(max_epochs):
            model.train()
            pending, losses = [], []
            for index in epoch_gene_indices(len(train_genes), int(seed), epoch, gene_batch_size):
                raw = load_gene(metadata, train_genes[int(index)], "train", include_target=True)
                batch = canonical_inputs(raw, device)
                loss = model.loss_components(batch)["total"]
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss for {batch['gene_id']}")
                losses.append(float(loss.detach().cpu()))
                pending.append(loss)
                if len(pending) == gene_batch_size:
                    optimizer.zero_grad(set_to_none=True)
                    torch.stack(pending).mean().backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm, error_if_nonfinite=True)
                    optimizer.step()
                    pending = []
            model.eval()
            scores = []
            with torch.inference_mode():
                for raw in iter_gene_batches(metadata, "validation", "validation", include_target=True):
                    batch = canonical_inputs(raw, device)
                    prediction = model(batch)["node_scores"].double().cpu().numpy()
                    scores.append(float(gene_pearson(prediction, raw["target"])))
            finite_scores = np.asarray(scores)[np.isfinite(scores)]
            if not len(finite_scores):
                raise FloatingPointError("All validation gene correlations are undefined")
            value = float(np.median(finite_scores))
            improved = value > best
            if improved:
                best, wait = value, 0
                best_state = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
            else:
                wait += 1
            row = {"epoch": epoch, "round": epoch + 1, "train_loss": float(np.mean(losses)),
                   "validation_median_pearson": value, "valid_validation_genes": int(len(finite_scores)),
                   "learning_rate": optimizer.param_groups[0]["lr"], "improved": improved, "wait_count": wait}
            history.append(row)
            scheduler.step(value)
            _write_json(output_dir / f"history_seed{seed}.json", {"seed": int(seed), "epochs": history})
            print(f"seed={seed} epoch={epoch + 1} train_loss={row['train_loss']:.6g} validation={value:.6g}", flush=True)
            if wait >= patience:
                break
        selection = select_validation_epoch([r["validation_median_pearson"] for r in history], patience, max_epochs)
        checkpoint = output_dir / f"{architecture}_seed{seed}.pt"
        torch.save({"state_dict": best_state, "seed": int(seed), "architecture": architecture,
                    "variant": variant, "selection": selection}, checkpoint)
        records.append({"seed": int(seed), "architecture": architecture, "variant": variant,
                        "checkpoint": checkpoint.name, "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()})
        summaries.append({"seed": int(seed), **selection, "epochs_completed": len(history)})
    # A new head ensemble is immediately usable in base-only mode. Fitting the
    # correction below replaces this placeholder and updates the manifest.
    np.savez_compressed(output_dir / "regulatory_coefficients.npz", beta_members=np.zeros((len(seeds), 44)),
                        beta_effective=np.zeros(44), seeds=np.asarray(seeds))
    manifest = {"schema_version": 1, "model": "GenePERC", "members": records,
                "frozen_enformer_ft_seed": metadata.get("frozen_enformer_ft_seed", 42),
                "regulatory_coefficients": "regulatory_coefficients.npz", "regulatory_fitted": False}
    _write_json(output_dir / "manifest.json", manifest)
    report = {"training_feature_scope": "precomputed frozen features", "members": summaries,
              "checkpoint_selection": "strict validation-gene/validation-individual median Pearson",
              "test_used_for_training_or_selection": False, "max_epochs": max_epochs, "patience": patience}
    _write_json(output_dir / "training_summary.json", report)
    return report


class CorrectionAccumulator:
    """TRAIN sufficient statistics for gene-centered residual regression."""
    def __init__(self, members: int, penalties=(0.01, 0.0, 0.0)):
        self.penalties = np.asarray(penalties, dtype=np.float64)
        if self.penalties.shape == (3,):
            self.penalties = np.repeat(self.penalties, [6, 30, 8])
        if self.penalties.shape != (44,) or not np.isfinite(self.penalties).all() or np.any(self.penalties < 0):
            raise ValueError("penalties must be three block values or 44 finite nonnegative values")
        if members < 1:
            raise ValueError("At least one base member is required")
        self.gram = np.zeros((44, 44), dtype=np.float64)
        self.rhs = np.zeros((members, 44), dtype=np.float64)
        self.rows = 0
        self.genes = 0

    def add(self, features, target, base_predictions) -> None:
        x, y, parent = (np.asarray(v, dtype=np.float64) for v in (features, target, base_predictions))
        if x.ndim != 2 or x.shape[1] != 44 or y.shape != (x.shape[0],) or parent.shape != (len(self.rhs), len(y)):
            raise ValueError("Expected regulatory [individuals,44], target [individuals], base [members,individuals]")
        if len(y) < 1 or not all(np.isfinite(a).all() for a in (x, y, parent)):
            raise ValueError("Regression inputs must be finite and nonempty")
        x = x - x.mean(axis=0, keepdims=True)
        residual = y[None] - parent
        residual -= residual.mean(axis=1, keepdims=True)
        self.gram += x.T @ x
        self.rhs += residual @ x
        self.rows += len(y)
        self.genes += 1

    def solve(self) -> dict:
        if not self.rows:
            raise ValueError("No training rows were supplied")
        matrix = self.gram / self.rows + np.diag(self.penalties)
        try:
            beta = np.linalg.solve(matrix, (self.rhs / self.rows).T).T
        except np.linalg.LinAlgError as error:
            raise ValueError("Correction system is singular; provide more training data or a positive penalty") from error
        return {"beta_members": beta, "beta_effective": beta.mean(axis=0),
                "penalty_per_column": self.penalties, "fit_rows": np.asarray(self.rows), "fit_genes": np.asarray(self.genes)}


def fit_correction(features, target, base_predictions, penalties=(0.01, 0.0, 0.0)) -> dict:
    """Fit correction arrays [genes,individuals,44] against fixed base members."""
    x, y, p = (np.asarray(v) for v in (features, target, base_predictions))
    if x.ndim != 3 or y.shape != x.shape[:2] or p.ndim != 3 or p.shape[1:] != y.shape:
        raise ValueError("Expected features [genes,individuals,44], target [genes,individuals], base [members,genes,individuals]")
    accumulator = CorrectionAccumulator(p.shape[0], penalties)
    for index in range(len(x)):
        accumulator.add(x[index], y[index], p[:, index])
    return accumulator.solve()


def fit_panel_correction(panel, model_dir=None, *, recompute_base=False, device="cpu", penalties=(0.01, 0.0, 0.0)) -> dict:
    """Fit the three-block correction using only TRAIN genes/individuals."""
    metadata = panel_metadata(panel)
    if recompute_base:
        model = GenePERCEnsemble(model_dir, device)
        seeds = model.seeds
        parents = None
    else:
        parents = load_parent_predictions(metadata, "train", "train")
        expected_genes = metadata["gene_splits"]["train"]
        expected_samples = metadata["individual_splits"]["train"]
        if parents["gene_ids"].astype(str).tolist() != expected_genes or parents["sample_ids"].astype(str).tolist() != expected_samples:
            raise ValueError("Frozen parent prediction order does not match TRAIN features")
        seeds = parents["seeds"].astype(int).tolist()
        model = None
    accumulator = CorrectionAccumulator(len(seeds), penalties)
    for index, raw in enumerate(iter_gene_batches(metadata, "train", "train", include_target=True)):
        parent = model.predict(raw, base_only=True)["base_prediction"] if model else parents["prediction"][:, index]
        accumulator.add(raw["regulatory_scaled"], raw["target"], parent)
    result = accumulator.solve()
    result["seeds"] = np.asarray(seeds)
    return result
