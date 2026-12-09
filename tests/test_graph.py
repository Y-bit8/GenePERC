from pathlib import Path

import numpy as np
import torch

from geneperc.graph import CachedRecovery, build_mixed_neighbor_edges, connected_component_count, pairwise_l1_distance

ROOT = Path(__file__).resolve().parents[1]


def test_rebuild_locked_test_gene_graph():
    with np.load(ROOT / "examples/example_input.npz", allow_pickle=False) as z:
        edges, bridges = build_mixed_neighbor_edges(pairwise_l1_distance(z["dosage"]), "ENSG00000174652", "test")
        np.testing.assert_array_equal(edges, z["edge_index"])
        assert connected_component_count(len(z["dosage"]), edges) == 1
        assert bridges == 0
        # Gene identity participates in the random-neighbor seed.
        other, _ = build_mixed_neighbor_edges(pairwise_l1_distance(z["dosage"]), "another_gene", "test")
        assert not np.array_equal(edges, other)


def test_connect_components_with_deterministic_closest_bridges():
    distances = np.abs(np.arange(6)[:, None] - np.arange(6)[None, :]).astype(np.float32)
    edges, bridges = build_mixed_neighbor_edges(distances, "toy", "train", near_neighbors=0,
                                               middle_neighbors=0, far_neighbors=0, random_neighbors=0)
    assert bridges == 5
    np.testing.assert_array_equal(edges, np.array([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]]))
    assert connected_component_count(6, edges) == 1


def test_laplacian_recovery_and_inference_then_backward():
    recovery = CachedRecovery()
    edges = torch.tensor([[0, 0, 1], [1, 2, 2]])
    batch = {"personal": torch.zeros(3, 128), "edge_index": edges, "gene_id": "toy"}
    original = torch.tensor([-2.0, 0.5, 1.5])
    delta = original[edges[0]] - original[edges[1]]
    with torch.inference_mode():
        torch.testing.assert_close(recovery(batch, delta), original)
    # Reusing a constant factor created during inference must not poison autograd.
    delta = delta.clone().requires_grad_(True)
    prediction = recovery(batch, delta)
    torch.testing.assert_close(prediction, original)
    prediction.square().sum().backward()
    assert delta.grad is not None and torch.isfinite(delta.grad).all() and delta.grad.abs().sum() > 0


def test_single_individual_and_empty_variant_distance():
    empty = np.zeros((1, 0), dtype=np.uint8)
    edges, bridges = build_mixed_neighbor_edges(pairwise_l1_distance(empty), "single", "test")
    assert edges.shape == (2, 0) and bridges == 0
    assert CachedRecovery()({"personal": torch.zeros(1, 128), "edge_index": torch.empty(2, 0, dtype=torch.long)},
                            torch.empty(0)).item() == 0
