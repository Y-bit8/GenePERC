"""Label-free genotype graphs and zero-mean Laplacian score recovery."""
from __future__ import annotations

import hashlib
from collections import OrderedDict

import numpy as np
import torch


def pairwise_l1_distance(dosage: np.ndarray) -> np.ndarray:
    """Mean absolute 0/1/2 ALT dosage difference between individuals."""
    dosage = np.asarray(dosage)
    if dosage.ndim != 2:
        raise ValueError("dosage must have shape [individuals, variants]")
    if not np.isfinite(dosage).all() or not np.isin(dosage, (0, 1, 2)).all():
        raise ValueError("dosage must contain finite integer ALT counts 0, 1 or 2")
    n, variants = dosage.shape
    result = np.empty((n, n), dtype=np.float32)
    integer = dosage.astype(np.int16, copy=False)
    for person in range(n):
        result[person] = np.abs(integer - integer[person]).sum(axis=1) / float(max(1, variants))
    return result


class _DisjointSet:
    def __init__(self, size: int):
        self.parent = list(range(size))

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: int, right: int) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root

    def components(self) -> list[list[int]]:
        grouped = {}
        for value in range(len(self.parent)):
            grouped.setdefault(self.find(value), []).append(value)
        return [grouped[key] for key in sorted(grouped)]


def connected_component_count(number_of_people: int, edge_index: np.ndarray) -> int:
    disjoint = _DisjointSet(number_of_people)
    for left, right in np.asarray(edge_index).T:
        disjoint.union(int(left), int(right))
    return len(disjoint.components())


def _stable_rng(seed: int, gene_id: str, split: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}:{gene_id}:{split}".encode("utf-8")).digest()
    offset = int.from_bytes(digest[:8], byteorder="little", signed=False)
    return np.random.default_rng((int(seed) + offset) % (2**63 - 1))


def _evenly_spaced(values: np.ndarray, count: int) -> np.ndarray:
    if count <= 0 or len(values) == 0:
        return np.empty(0, dtype=np.int64)
    if len(values) <= count:
        return values.astype(np.int64, copy=False)
    return values[np.rint(np.linspace(0, len(values) - 1, num=count)).astype(np.int64)]


def build_mixed_neighbor_edges(
    distances: np.ndarray, gene_id: str, split: str, seed: int = 42,
    near_neighbors: int = 8, middle_neighbors: int = 4,
    far_neighbors: int = 2, random_neighbors: int = 2,
) -> tuple[np.ndarray, int]:
    """Select 8 near, 4 middle, 2 far and 2 random neighbors per node.

    Undirected edges are deduplicated and components are joined by their closest
    pair. Random choices use the paper's SHA256(seed:gene:split) rule.
    """
    distances = np.asarray(distances)
    n = int(distances.shape[0])
    if distances.shape != (n, n) or not np.isfinite(distances).all():
        raise ValueError("Distance matrix must be finite and square")
    if min(near_neighbors, middle_neighbors, far_neighbors, random_neighbors) < 0:
        raise ValueError("Neighbor counts must be nonnegative")
    if n > np.iinfo(np.int16).max:
        raise ValueError("Paper graph format supports at most 32767 individuals")
    if n < 2:
        return np.empty((2, 0), dtype=np.int16), 0
    rng = _stable_rng(seed, gene_id, split)
    people = np.arange(n, dtype=np.int64)
    edges = set()
    for source in range(n):
        candidates = people[people != source]
        ordered = candidates[np.lexsort((candidates, distances[source, candidates]))]
        selected = set(ordered[:min(int(near_neighbors), len(ordered))].tolist())
        start = int(np.floor(0.35 * len(ordered)))
        end = max(start + 1, int(np.ceil(0.65 * len(ordered))))
        selected.update(_evenly_spaced(ordered[start:end], int(middle_neighbors)).tolist())
        if far_neighbors > 0:
            selected.update(ordered[-int(far_neighbors):].tolist())
        remaining = np.asarray([v for v in candidates if int(v) not in selected], dtype=np.int64)
        if random_neighbors > 0 and len(remaining):
            selected.update(rng.choice(remaining, size=min(int(random_neighbors), len(remaining)), replace=False).tolist())
        for target in selected:
            if source != target:
                edges.add(tuple(sorted((source, int(target)))))
    disjoint = _DisjointSet(n)
    for left, right in edges:
        disjoint.union(left, right)
    bridges = 0
    while True:
        components = disjoint.components()
        if len(components) <= 1:
            break
        best = None
        for index, left_component in enumerate(components[:-1]):
            for right_component in components[index + 1:]:
                right_values = np.asarray(right_component, dtype=np.int64)
                for left in left_component:
                    right = int(right_values[np.argmin(distances[left, right_values])])
                    candidate = (float(distances[left, right]), left, right)
                    if best is None or candidate < best:
                        best = candidate
        if best is None:
            raise RuntimeError("Unable to connect genotype graph")
        _, left, right = best
        edges.add(tuple(sorted((left, right))))
        disjoint.union(left, right)
        bridges += 1
    return np.asarray(sorted(edges), dtype=np.int16).T, bridges


class CachedRecovery:
    """Recover centered node scores from oriented pairwise predictions.

    The factorization solves (L + 11^T/n)s = B^T delta, avoiding an arbitrary
    reference individual. Only constant factors are cached; gradients through
    edge predictions are retained. The bounded cache also works after inference
    followed by training in the same process.
    """
    def __init__(self, max_entries: int = 256):
        self.factors = OrderedDict()
        self.max_entries = max_entries

    def __call__(self, batch: dict, delta: torch.Tensor) -> torch.Tensor:
        edges = batch["edge_index"].long()
        n = len(batch["personal"])
        if n < 1:
            raise ValueError("At least one individual is required")
        if n == 1:
            return delta.new_zeros(1)
        graph_hash = batch.get("graph_sha256")
        if graph_hash is None:
            graph_hash = hashlib.sha256(edges.detach().cpu().numpy().tobytes()).hexdigest()
        key = (batch.get("gene_id"), graph_hash, n, str(delta.dtype), str(delta.device))
        factor = self.factors.get(key)
        if factor is None or (torch.is_inference(factor) and not torch.is_inference_mode_enabled()):
            left, right = edges
            lap = delta.new_zeros(n, n)
            ones = torch.ones_like(delta, requires_grad=False)
            lap.index_put_((left, left), ones, accumulate=True)
            lap.index_put_((right, right), ones, accumulate=True)
            lap.index_put_((left, right), -ones, accumulate=True)
            lap.index_put_((right, left), -ones, accumulate=True)
            try:
                factor = torch.linalg.cholesky(lap + torch.ones_like(lap) / n)
            except RuntimeError as error:
                raise ValueError("Laplacian recovery requires a connected individual graph") from error
            self.factors[key] = factor
            if len(self.factors) > self.max_entries:
                self.factors.popitem(last=False)
        else:
            self.factors.move_to_end(key)
        left, right = edges
        rhs = delta.new_zeros(n)
        rhs.index_add_(0, left, delta)
        rhs.index_add_(0, right, -delta)
        result = torch.cholesky_solve(rhs[:, None], factor).squeeze(1)
        return result - result.mean()
