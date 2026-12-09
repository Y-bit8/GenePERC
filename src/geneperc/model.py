"""Shared, gene-conditioned predictors operating on frozen input features."""
from __future__ import annotations

import torch
from torch import nn
from .graph import CachedRecovery


class GenePERCModel(nn.Module):
    """GenePERC-base Edge/Node head, with 18D variants and 128D P/C inputs.

    Edge heads predict antisymmetric expression differences and recover node
    scores through a connected graph. Node heads predict centered individual
    scores directly. Both train with expression-difference supervision.
    """
    def __init__(self, architecture: str = "edge", variant: str = "condition_skip"):
        super().__init__()
        architecture = architecture.removeprefix("apc_")
        if architecture not in ("edge", "node"):
            raise ValueError("architecture must be edge or node")
        if variant not in ("base", "condition", "skip", "condition_skip"):
            raise ValueError("Unknown encoder/readout variant")
        self.architecture = architecture
        self.variant = variant
        self.is_edge = architecture == "edge"
        # Construction order preserves the original seeded initialization.
        self.variant_encoder = nn.Sequential(nn.Linear(18, 32), nn.GELU(), nn.Linear(32, 32))
        self.head = nn.Sequential(nn.Linear(288, 128), nn.GELU(), nn.Linear(128, 1))
        self.context_projection = None
        self.additive_skip = None
        if variant in ("condition", "condition_skip"):
            self.context_projection = nn.Linear(128, 32, bias=False)
            nn.init.zeros_(self.context_projection.weight)
        if variant in ("skip", "condition_skip"):
            self.additive_skip = nn.Linear(32, 1, bias=False)
            nn.init.zeros_(self.additive_skip.weight)
        self.recovery = CachedRecovery()

    def encode_variants(self, features: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        if self.context_projection is None:
            return self.variant_encoder(features.float())
        hidden = self.variant_encoder[0](features.float())
        hidden = hidden + self.context_projection(context.float())[None]
        return self.variant_encoder[2](self.variant_encoder[1](hidden))

    def forward(self, batch: dict, recover: bool = True) -> dict:
        personal, context = batch["personal"].float(), batch["context"].float()
        encoded = self.encode_variants(batch["variant_features"], context)
        a = batch["dosage"].float() @ encoded
        x = torch.cat((a, personal), dim=-1)
        left, right = batch["edge_index"].long()
        if self.is_edge:
            difference = x[left] - x[right]
            repeated = context[None].expand(len(left), -1)
            forward = self.head(torch.cat((difference, repeated), -1)).squeeze(-1)
            reverse = self.head(torch.cat((-difference, repeated), -1)).squeeze(-1)
            delta = (forward - reverse) * 0.5
            if self.additive_skip is not None:
                delta = delta + self.additive_skip(difference[:, :32]).squeeze(-1)
            nodes = self.recovery(batch, delta) if recover else None
        else:
            repeated = context[None].expand(len(personal), -1)
            potential = self.head(torch.cat((x, repeated), -1)).squeeze(-1)
            if self.additive_skip is not None:
                potential = potential + self.additive_skip(a).squeeze(-1)
            nodes = potential - potential.mean()
            delta = nodes[left] - nodes[right]
        return {"edge_delta": delta, "node_scores": nodes}

    def loss_components(self, batch: dict) -> dict:
        left, right = batch["edge_index"].long()
        if not len(left):
            raise ValueError("Expression-difference training requires at least one edge")
        target = batch["target"].float()
        delta = self(batch, recover=False)["edge_delta"]
        pair = (delta - (target[left] - target[right])).square().mean()
        return {"total": pair, "pair_mse": pair}
