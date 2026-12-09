"""Portable single-file checkpoints for the complete downstream GenePERC model.

The frozen Enformer-FT sequence provider is distributed separately. This bundle
contains all downstream parameters, PCA maps and global regulatory RMS scales;
loading it does not read the model directory from which it was exported.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping

import numpy as np
import torch

from .inference import GenePERCEnsemble
from .model import GenePERCModel

FORMAT = "geneperc.downstream.v1"


def _tensor_archive(path: Path) -> dict[str, torch.Tensor]:
    with np.load(path, allow_pickle=False) as archive:
        # Preserve PCA storage order as well as values: float32 BLAS may choose
        # a different accumulation path for C- versus Fortran-contiguous maps.
        return {key: torch.from_numpy(archive[key].copy(order="K")) for key in archive.files}


def export_geneperc_checkpoint(model_dir: str | Path, output: str | Path,
                               config: str | Path | None = None) -> dict:
    """Combine a verified model directory into a tensor-and-metadata-only PT.

    PyTorch can read the resulting dictionary with ``weights_only=True``. It
    contains no serialized model objects, expression labels or private paths.
    """
    source, destination = Path(model_dir), Path(output)
    manifest = json.loads((source / "manifest.json").read_text())
    scaling = json.loads((source / manifest["regulatory_scaling"]).read_text())
    members = []
    for entry in manifest["members"]:
        checkpoint = source / entry["checkpoint"]
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if entry.get("sha256", digest) != digest:
            raise ValueError(f"Source member checksum mismatch: {checkpoint.name}")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        members.append({"seed": int(entry["seed"]),
                        "architecture": entry.get("architecture", "edge"),
                        "variant": entry.get("variant", "condition_skip"),
                        "source_sha256": digest,
                        "state_dict": {key: value.detach().cpu().clone()
                                       for key, value in payload.get("state_dict", payload).items()}})
    coefficients = _tensor_archive(source / manifest["regulatory_coefficients"])
    if [entry["seed"] for entry in members] != coefficients["seeds"].tolist():
        raise ValueError("Member and correction seed orders differ")
    if config is None:
        candidate = source.parent / "configs/paper.json"
        config = candidate if candidate.is_file() else None
    paper_config = json.loads(Path(config).read_text()) if config else {}
    feature_names = scaling["feature_names"]
    if len(feature_names) != 44 or scaling["dimension"] != 44:
        raise ValueError("Expected the current 44-channel regulatory representation")
    bundle = {"format": FORMAT, "schema_version": 1, "model": "GenePERC",
              "members": members, "regulatory_fitted": manifest.get("regulatory_fitted", True),
              "regulatory": coefficients,
              "regulatory_scaling": {
                  "dimension": 44, "feature_names": list(feature_names),
                  "train_rms": torch.tensor(scaling["TRAIN_RMS"], dtype=torch.float64),
                  "dosage_centering": scaling["dosage_centering"],
                  "rms_fit_scope": scaling["RMS_fit_scope"]},
              "individual_pca": _tensor_archive(source / manifest["individual_pca"]),
              "gene_pca": _tensor_archive(source / manifest["gene_pca"]),
              "input_dimensions": dict(manifest["input_dimensions"]),
              "frozen_enformer_ft_seed": int(manifest["frozen_enformer_ft_seed"]),
              "sequence_provider_included": False, "paper_config": paper_config}
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, destination)
    return {"path": str(destination), "format": FORMAT, "members": len(members),
            "seeds": [entry["seed"] for entry in members], "bytes": destination.stat().st_size,
            "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
            "sequence_provider_included": False}


class GenePERCCheckpoint(GenePERCEnsemble):
    """The existing ensemble prediction API, loaded from one portable PT file."""

    def __init__(self, checkpoint: str | Path, device: str = "cpu"):
        self.checkpoint_path = Path(checkpoint)
        values = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        if not isinstance(values, dict) or values.get("format") != FORMAT:
            raise ValueError(f"Expected a {FORMAT} checkpoint")
        if values.get("schema_version") != 1:
            raise ValueError("Unsupported GenePERC checkpoint schema")
        self.model_dir = self.checkpoint_path.parent  # retained API metadata; never read for inference
        self.device = torch.device(device)
        self.regulatory_fitted = bool(values["regulatory_fitted"])
        self.seeds = [int(member["seed"]) for member in values["members"]]
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Checkpoint member seeds must be nonempty and unique")
        self.models = []
        for member in values["members"]:
            model = GenePERCModel(member["architecture"], member["variant"])
            model.load_state_dict(member["state_dict"], strict=True)
            self.models.append(model.to(self.device).eval().requires_grad_(False))
        self.beta = values["regulatory"]["beta_members"].detach().cpu().numpy().astype(np.float64, copy=True)
        if self.beta.shape != (len(self.models), 44) or not np.isfinite(self.beta).all():
            raise ValueError("Checkpoint correction coefficients must have shape [members,44]")
        if values["regulatory"]["seeds"].tolist() != self.seeds:
            raise ValueError("Checkpoint correction/member seed orders differ")
        scaling = values["regulatory_scaling"]
        self.train_rms = scaling["train_rms"].detach().cpu().numpy().astype(np.float64, copy=True)
        self.feature_names = list(scaling["feature_names"])
        if self.train_rms.shape != (44,) or len(self.feature_names) != 44 or not np.all(self.train_rms > 0):
            raise ValueError("Checkpoint must contain 44 positive training scales and feature names")
        self.individual_pca = self._pca_arrays(values["individual_pca"])
        self.gene_pca = self._pca_arrays(values["gene_pca"])
        self.frozen_enformer_ft_seed = int(values["frozen_enformer_ft_seed"])
        self.paper_config = values["paper_config"]

    @staticmethod
    def _pca_arrays(values: Mapping) -> dict[str, np.ndarray]:
        arrays = {key: value.detach().cpu().numpy().copy(order="K") for key, value in values.items()}
        if arrays["mean"].shape != (3072,) or arrays["components"].shape != (128, 3072):
            raise ValueError("Expected a 3072-to-128 PCA transform")
        return arrays

    def project_hidden(self, reference: np.ndarray, haplotypes: np.ndarray) -> dict[str, np.ndarray]:
        """Apply included TRAIN-fitted PCA maps to frozen sequence hidden vectors."""
        reference = np.asarray(reference, dtype=np.float32)
        haplotypes = np.asarray(haplotypes, dtype=np.float32)
        if reference.shape != (3072,) or haplotypes.ndim != 3 or haplotypes.shape[1:] != (2, 3072):
            raise ValueError("Expected reference [3072] and haplotype hidden vectors [N,2,3072]")
        personal = ((haplotypes.mean(1) - reference) - self.individual_pca["mean"]) @ self.individual_pca["components"].T
        context = (reference - self.gene_pca["mean"]) @ self.gene_pca["components"].T
        return {"personal": personal.astype(np.float32), "context": context.astype(np.float32)}


def load_geneperc_checkpoint(checkpoint: str | Path, device: str = "cpu") -> GenePERCCheckpoint:
    """Load the single-file downstream model with the standard ``predict`` API."""
    return GenePERCCheckpoint(checkpoint, device)
