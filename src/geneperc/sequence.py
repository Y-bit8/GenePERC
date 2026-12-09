"""Optional frozen Enformer-FT feature extraction; no network access at load.

Inputs must already follow the paper's hg19, strand and haplotype conventions.
The cached-feature prediction workflow does not import this module.
"""
from __future__ import annotations

from pathlib import Path
import json
import os

import numpy as np
import torch
from torch import nn

SOURCE_LENGTH = 393216
INPUT_LENGTH = 196608
CROP_START = 98304
CENTER_BINS = (447, 448, 449)


def encode_sequence(sequence: str, reverse_complement: bool = False) -> np.ndarray:
    """Return [393216,4] float32 DNA, with N/right padding encoded as 0.25.

    Truncation precedes reverse complementation, matching the fixed feature
    provider. Callers construct the forward genomic haplotype first.
    """
    sequence = sequence.upper()[:SOURCE_LENGTH]
    if reverse_complement:
        sequence = sequence.translate(str.maketrans("ACGT", "TGCA"))[::-1]
    result = np.full((SOURCE_LENGTH, 4), .25, np.float32)
    lookup = np.zeros((256, 4), np.float32)
    lookup[np.frombuffer(b"ACGT", dtype=np.uint8)] = np.eye(4, dtype=np.float32)
    lookup[ord("N")] = .25
    result[:len(sequence)] = lookup[np.frombuffer(sequence.encode("ascii"), dtype=np.uint8)]
    return result


class ScalarAttentionPool(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attention = nn.Linear(3072, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x * self.attention(x).softmax(dim=-2)).sum(dim=-2)


class FrozenEnformerFeatures(nn.Module):
    """Load a local tensor-only FT bundle and extract hidden features/scalars."""

    def __init__(self, checkpoint: str | Path, config: str | Path,
                 device: str = "cpu") -> None:
        super().__init__()
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
        from enformer_pytorch import Enformer
        from enformer_pytorch.config_enformer import EnformerConfig

        parameters = json.loads(Path(config).read_text())
        self.backbone = Enformer(EnformerConfig(**parameters))
        self.attention_pool = ScalarAttentionPool()
        self.prediction_head = nn.Linear(3072, 1)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.load_state_dict(state, strict=True)
        self.to(device).eval().requires_grad_(False)

    @torch.inference_mode()
    def forward(self, sequences: np.ndarray | torch.Tensor) -> dict[str, np.ndarray]:
        device = next(self.parameters()).device
        x = torch.as_tensor(sequences, device=device, dtype=torch.float32)
        if x.ndim != 3 or x.shape[-1] != 4 or x.shape[1] not in (SOURCE_LENGTH, INPUT_LENGTH):
            raise ValueError("Expected [batch,393216,4] or pre-cropped [batch,196608,4]")
        if x.shape[1] == SOURCE_LENGTH:
            x = x[:, CROP_START:CROP_START + INPUT_LENGTH].contiguous()
        embeddings = self.backbone(x, return_only_embeddings=True, target_length=896)
        hidden = self.attention_pool(embeddings[:, CENTER_BINS, :])
        return {"hidden": hidden.cpu().numpy(),
                "expression": self.prediction_head(hidden).squeeze(-1).cpu().numpy()}


def project_features(reference: np.ndarray, haplotypes: np.ndarray,
                     model_dir: str | Path) -> dict[str, np.ndarray]:
    """Apply the released TRAIN-fitted PCA maps, without refitting."""
    root = Path(model_dir)
    reference = np.asarray(reference, dtype=np.float32).reshape(3072)
    haplotypes = np.asarray(haplotypes, dtype=np.float32)
    if haplotypes.ndim != 3 or haplotypes.shape[1:] != (2, 3072):
        raise ValueError("Expected haplotype hidden features [N,2,3072]")
    with np.load(root / "individual_pca.npz", allow_pickle=False) as p:
        personal = ((haplotypes.mean(1) - reference) - p["mean"]) @ p["components"].T
    with np.load(root / "gene_pca.npz", allow_pickle=False) as p:
        context = (reference - p["mean"]) @ p["components"].T
    return {"personal": personal.astype(np.float32), "context": context.astype(np.float32)}
