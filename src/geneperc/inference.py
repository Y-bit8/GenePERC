"""Frozen-feature inference and training validation statistics."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Mapping

import numpy as np
import torch

from .graph import connected_component_count
from .model import GenePERCModel


def default_model_dir() -> Path:
    return Path(os.environ.get("GENEPERC_MODEL_DIR", Path(__file__).resolve().parents[2] / "models"))


def canonical_inputs(values: Mapping, device: str | torch.device = "cpu") -> dict:
    """Validate the public one-gene input and convert it to model tensors."""
    values = dict(values)
    if "variant_features" not in values and "features" in values:
        values["variant_features"] = values["features"]
    if "regulatory_scaled" not in values and "B44_scaled" in values:
        values["regulatory_scaled"] = values["B44_scaled"]
    required = ("variant_features", "dosage", "personal", "context", "edge_index")
    for name in required:
        if name not in values:
            raise ValueError(f"Missing input: {name}")
    arrays = {key: np.asarray(values[key]) for key in required}
    f, d, p, c, e = (arrays[key] for key in required)
    if f.ndim != 2 or f.shape[1] != 18:
        raise ValueError("variant_features must have shape [variants, 18]")
    if d.ndim != 2 or d.shape[1] != f.shape[0] or d.shape[0] < 1:
        raise ValueError("dosage must have shape [individuals, variants]")
    n = d.shape[0]
    if p.shape != (n, 128) or c.shape != (128,):
        raise ValueError("personal/context must have shapes [individuals, 128] and [128]")
    if e.ndim != 2 or e.shape[0] != 2 or not np.issubdtype(e.dtype, np.integer):
        raise ValueError("edge_index must contain integer indices with shape [2, edges]")
    if e.size and (e.min() < 0 or e.max() >= n or np.any(e[0] == e[1])):
        raise ValueError("edge_index contains an invalid individual index or self edge")
    if connected_component_count(n, e) != 1:
        raise ValueError("edge_index must describe a connected graph")
    for key in required[:-1]:
        if not np.isfinite(arrays[key]).all():
            raise ValueError(f"{key} contains non-finite values")
    if np.any(d < 0) or np.any(d > 2):
        raise ValueError("dosage must lie in [0,2]; observed genotypes are ALT counts and missing calls may use frozen mean imputation")
    result = {key: torch.as_tensor(array, dtype=torch.long if key == "edge_index" else torch.float32, device=device)
              for key, array in arrays.items()}
    result["gene_id"] = str(np.asarray(values.get("gene_id", "new_gene")).item())
    result["graph_sha256"] = hashlib.sha256(np.ascontiguousarray(e, dtype=np.int64).tobytes()).hexdigest()
    if "target" in values:
        target = np.asarray(values["target"])
        if target.shape != (n,) or not np.isfinite(target).all():
            raise ValueError("target must contain one finite expression value per individual")
        result["target"] = torch.as_tensor(target, dtype=torch.float32, device=device)
    if "regulatory_scaled" in values:
        b = np.asarray(values["regulatory_scaled"], dtype=np.float64)
        if b.shape != (n, 44) or not np.isfinite(b).all():
            raise ValueError("regulatory_scaled must have shape [individuals, 44] with finite values")
        result["regulatory_scaled"] = b
    return result


class GenePERCEnsemble:
    """Three frozen GenePERC-base heads and their regulatory corrections."""
    def __init__(self, model_dir: str | Path | None = None, device: str = "cpu"):
        self.model_dir = Path(model_dir) if model_dir is not None else default_model_dir()
        self.device = torch.device(device)
        manifest_path = self.model_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Model manifest not found: {manifest_path}. Supply --model-dir or GENEPERC_MODEL_DIR.")
        manifest = json.loads(manifest_path.read_text())
        self.regulatory_fitted = manifest.get("regulatory_fitted", True)
        self.seeds = [int(member["seed"]) for member in manifest["members"]]
        self.models = []
        for member in manifest["members"]:
            model = GenePERCModel(member.get("architecture", "edge"), member.get("variant", "condition_skip"))
            path = self.model_dir / member["checkpoint"]
            if "sha256" in member and hashlib.sha256(path.read_bytes()).hexdigest() != member["sha256"]:
                raise ValueError(f"Checkpoint checksum mismatch: {path.name}")
            payload = torch.load(path, map_location="cpu", weights_only=True)
            model.load_state_dict(payload.get("state_dict", payload), strict=True)
            self.models.append(model.to(self.device).eval().requires_grad_(False))
        with np.load(self.model_dir / manifest["regulatory_coefficients"], allow_pickle=False) as archive:
            self.beta = np.asarray(archive["beta_members"], dtype=np.float64)
        if self.beta.shape != (len(self.models), 44) or not np.isfinite(self.beta).all():
            raise ValueError("Correction coefficients must have shape [members, 44]")

    def predict(self, inputs: Mapping | None = None, *, base_only: bool = False, **kwargs) -> dict[str, np.ndarray]:
        """Predict centered expression scores; RNA is not required.

        Correction inputs have already been centered by TRAIN mean dosage and
        scaled by TRAIN RMS. No target-population recentering is performed here.
        """
        values = dict(inputs or {})
        values.update(kwargs)
        batch = canonical_inputs(values, self.device)
        with torch.inference_mode():
            parent = np.stack([model(batch)["node_scores"].double().cpu().numpy() for model in self.models])
        if base_only:
            correction = np.zeros_like(parent)
        else:
            if not self.regulatory_fitted:
                raise ValueError("Regulatory correction has not been fitted; use base_only or fit-correction first")
            if "regulatory_scaled" not in batch:
                raise ValueError("Full inference requires regulatory_scaled; use base_only for base heads")
            correction = (batch["regulatory_scaled"] @ self.beta.T).T
        members = parent + correction
        return {
            "base_prediction": parent,
            "parent_prediction": parent,  # compatibility with locked example outputs
            "base_ensemble_prediction": parent.mean(axis=0),
            "member_prediction": members,
            "ensemble_prediction": parent.mean(axis=0) + correction.mean(axis=0),
            "correction_prediction": correction,
        }


def gene_pearson(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Pearson r along the individual axis; constants return NaN."""
    x, y = np.asarray(prediction, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if x.shape != y.shape or x.ndim < 1:
        raise ValueError("Prediction and target must have the same non-scalar shape")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Prediction and target must be finite")
    x, y = x - x.mean(axis=-1, keepdims=True), y - y.mean(axis=-1, keepdims=True)
    denominator = np.sqrt(np.sum(x * x, axis=-1) * np.sum(y * y, axis=-1))
    return np.divide(np.sum(x * y, axis=-1), denominator, out=np.full_like(denominator, np.nan), where=denominator > 0)
