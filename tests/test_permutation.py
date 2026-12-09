import json
from pathlib import Path

import numpy as np
import pytest

from geneperc.features import allele_annotations, aggregate_regulatory
from geneperc.permutation import (family_seeds, matching_strata, matched_mapping,
                                 permuted_annotations, read_gene_tss, run_permutations)


def test_matching_boundaries_cycle_and_gene_specific_seed(tmp_path):
    # Equal-frequency SNVs in the same signed distance bin move; singleton
    # insertion, availability, polymorphism and negative-distance bins do not.
    keys = np.array(["100:A:C", "101:G:T", "102:C:A", "103:A:AT", "99:T:C", "104:A:G"])
    dose = np.array([[0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 0]], np.uint8)
    strata = matching_strata(keys, dose, 100, np.ones(6, bool), np.ones(6, bool))
    assert strata[0, 2] == 0 and strata[4, 2] == -1
    assert strata[0, 0] == 0 and strata[3, 0] == 1
    mapping = matched_mapping(strata, 2026111501, "gene")
    np.testing.assert_array_equal(strata[mapping], strata)
    assert np.all(mapping[:3] != np.arange(3))
    np.testing.assert_array_equal(mapping[3:], np.arange(3, 6))
    np.testing.assert_array_equal(mapping, matched_mapping(strata, 2026111501, "gene"))
    # Training frequency exactly 0.05 enters the next bin (right=False).
    cutoff_dose = np.array([[1]] + [[0]] * 9)
    assert matching_strata(["100:A:T"], cutoff_dose, 100, [True], [True])[0, 1] == 2
    path = tmp_path / "genes.tsv"
    path.write_text("region_id\ttss_hg19\ngene\t100\n")
    assert read_gene_tss(path) == {"gene": 100}


def test_identity_control_preserves_noncontext_channels():
    rng = np.random.default_rng(9)
    chrom, eagle = rng.normal(size=(8, 12)), rng.random((8, 5))
    ca, ea = np.ones(8, bool), np.ones(8, bool)
    ca[1], ea[2] = False, False
    phi = allele_annotations(chrom, eagle, ca, ea, rng.random(8), rng.random(8))
    strata = np.column_stack([np.zeros(8)] * 3 + [ca, ea, np.ones(8)]).astype(np.int32)
    mapping = matched_mapping(strata, 2026111521, "gene")
    masked_eagle = np.where(ea[:, None], eagle, 0.)
    altered = permuted_annotations(phi, masked_eagle, mapping, "identity_only")
    np.testing.assert_array_equal(altered[:, :6], phi[:, :6])
    np.testing.assert_array_equal(altered[:, 36:], phi[:, 36:])
    assert np.any(altered[:, 6:36] != phi[:, 6:36])
    np.testing.assert_array_equal(permuted_annotations(phi, masked_eagle, mapping, "tight"), phi[mapping])
    with pytest.raises(ValueError, match="permutation"):
        permuted_annotations(phi, masked_eagle, np.zeros(8, int), "tight")
    assert family_seeds("primary") == family_seeds("tight")
    assert family_seeds("identity_only")[0] == 2026111521


def make_panel(root: Path):
    rng = np.random.default_rng(11)
    genes, samples = [f"g{i}" for i in range(5)], [f"p{i}" for i in range(25)]
    (root / "genes").mkdir(parents=True)
    (root / "tables").mkdir()
    gene_splits = {"train": genes[:4], "test": genes[4:]}
    individual_splits = {"train": samples[:20], "test": samples[20:]}
    original_rms = np.ones(44)
    for gene in genes:
        dose = rng.integers(0, 3, size=(25, 100), dtype=np.uint8)
        # At least a few identical matching rows permit moves in each scheme.
        dose[:, 1:4] = dose[:, :1]
        chrom, eagle = rng.normal(size=(100, 12)), rng.random((100, 5))
        ca, ea = np.ones(100, bool), np.ones(100, bool)
        phi = allele_annotations(chrom, eagle, ca, ea, rng.random(100), rng.random(100))
        mean = dose[:20].mean(axis=0)
        scaled = aggregate_regulatory(dose, phi, mean, original_rms)
        np.savez_compressed(root / "genes" / f"{gene}.npz", dosage=dose,
                            variant_keys=np.array([f"{100 + i}:A:C" for i in range(100)]),
                            allele_annotations=phi, eagle_ref=eagle, chrom_available=ca,
                            eagle_available=ea, train_dosage_mean=mean, regulatory_scaled=scaled)
    parents, labels = [], []
    for split in ("train", "test"):
        gs, ps = gene_splits[split], individual_splits[split]
        pred, target = rng.normal(size=(3, len(gs), len(ps))), rng.normal(size=(len(gs), len(ps)))
        path = f"tables/{split}.npz"
        np.savez_compressed(root / path, prediction=pred, target=target,
                            gene_ids=gs, sample_ids=ps, seeds=[41, 42, 43])
        parents.append({"gene_split": split, "individual_split": split, "path": path})
        labels.append(parents[-1].copy())
    (root / "metadata.json").write_text(json.dumps({"gene_ids": genes, "sample_ids": samples,
        "gene_splits": gene_splits, "individual_splits": individual_splits, "train_rms": original_rms.tolist(),
        "parent_prediction_tables": parents, "label_tables": labels}))
    tss = root / "gene.tsv"
    tss.write_text("region_id\ttss_hg19\n" + "".join(f"{gene}\t100\n" for gene in genes))
    return tss


def test_end_to_end_refits_and_keeps_test_labels_out_of_coefficients(tmp_path):
    panel = tmp_path / "panel"
    tss = make_panel(panel)
    first = tmp_path / "first"
    report = run_permutations(panel, tss, first, repeats=1, batch_size=1)
    assert report["complete"] and report["repeats_per_family"] == 1
    assert report["test_used_for_selection"] is False
    test_table = panel / "tables" / "test.npz"
    with np.load(test_table) as saved:
        values = {k: saved[k].copy() for k in saved.files}
    values["target"] *= -1
    np.savez_compressed(test_table, **values)
    second = tmp_path / "second"
    run_permutations(panel, tss, second, repeats=1, batch_size=1)
    for family in ("primary", "tight", "identity_only"):
        seed = family_seeds(family)[0]
        with np.load(first / "models" / f"{family}_{seed}.npz") as a, \
             np.load(second / "models" / f"{family}_{seed}.npz") as b:
            np.testing.assert_array_equal(a["beta_members"], b["beta_members"])
            np.testing.assert_array_equal(a["rms"], b["rms"])
        with np.load(first / "models" / f"{family}_{seed}_predictions.npz") as a, \
             np.load(second / "models" / f"{family}_{seed}_predictions.npz") as b:
            np.testing.assert_array_equal(a["ensemble_prediction"], b["ensemble_prediction"])
            np.testing.assert_allclose(a["gene_pearson"], -b["gene_pearson"])
    with pytest.raises(FileExistsError):
        run_permutations(panel, tss, first, repeats=1)
