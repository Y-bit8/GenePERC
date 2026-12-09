import numpy as np
import pytest

from geneperc.baselines.ensemble import average_predictions


def test_align_ids_before_average_and_correlate(tmp_path):
    genes = np.array(["g1", "g2"])
    samples = np.array(["a", "b", "c"])
    target = np.array([[0., 1., 2.], [0., 2., 1.]])
    first = np.array([[0., 0., 2.], [2., 0., 1.]])
    second = np.array([[3., 1., 0.], [0., 1., 2.]])
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(a, gene_ids=genes, sample_ids=samples, prediction=first, target=target)
    np.savez(b, gene_ids=genes[::-1], sample_ids=samples[[2, 0, 1]],
             prediction=second[::-1][:, [2, 0, 1]], target=target[::-1][:, [2, 0, 1]])
    output = average_predictions([a, b], tmp_path / "ensemble.npz")
    expected = (first + second) / 2
    np.testing.assert_array_equal(output["prediction"], expected)
    np.testing.assert_allclose(output["gene_Pearson"], [np.corrcoef(p, y)[0, 1] for p, y in zip(expected, target)])
    assert not np.allclose(output["gene_Pearson"],
                           np.mean([[np.corrcoef(p, y)[0, 1] for p, y in zip(m, target)] for m in [first, second]], axis=0))


def test_reject_different_ids_and_targets(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    data = dict(gene_ids=np.array(["g"]), sample_ids=np.array(["a", "b"]), prediction=np.array([[0., 1.]]))
    np.savez(a, **data, target=np.array([[1., 2.]]))
    np.savez(b, **data, target=np.array([[2., 1.]]))
    with pytest.raises(ValueError, match="Targets differ"):
        average_predictions([a, b], tmp_path / "out.npz")
