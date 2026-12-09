import json

import numpy as np
import pandas as pd
import pytest
import torch

from geneperc.baselines.sequence import (GeneWindow, PersonalSequenceStore,
    load_manifest, tokens_to_one_hot)


def test_missing_unphased_multiallelic_and_ref_mismatch_semantics():
    class Record:
        def __init__(self, pos, ref, alts, genotype):
            self.pos, self.ref, self.alts = pos, ref, alts
            self.samples = {"person": {"GT": genotype}}
    window = GeneWindow(b"ACGTACGT", [
        Record(1, "A", ("C",), (None, 1)),
        Record(2, "C", ("G",), (0, 1)),  # unphased tuple order is retained
        Record(3, "G", ("A", "T"), (2, 1)),
        Record(4, "A", ("C",), (1, 1)),  # mismatching REF is not substituted
    ], 0, False)
    assert PersonalSequenceStore._personalize(window, "person", 0) == b"ACTTACGT"
    assert PersonalSequenceStore._personalize(window, "person", 1) == b"CGATACGT"
    assert torch.equal(tokens_to_one_hot(torch.tensor([0, 4])),
                       torch.tensor([[1., 0., 0., 0.], [0., 0., 0., 0.]]))


@pytest.mark.parametrize("csi", [False, True])
def test_real_indexed_inputs_and_negative_strand(tmp_path, csi):
    pysam = pytest.importorskip("pysam")
    fasta = tmp_path / "genome.fa"
    fasta.write_text(">chr1\nACGTACGTACGTACGT\n")
    pysam.faidx(str(fasta))
    vcf = tmp_path / "chr1.vcf"
    vcf.write_text("##fileformat=VCFv4.2\n##contig=<ID=1,length=16>\n"
                   "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n"
                   "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tperson\n"
                   "1\t6\t.\tC\tT\t.\tPASS\t.\tGT\t0/1\n"
                   "1\t8\t.\tT\tA\t.\tPASS\t.\tGT\t./1\n")
    pysam.tabix_compress(str(vcf), str(vcf) + ".gz", force=True)
    pysam.tabix_index(str(vcf) + ".gz", preset="vcf", force=True, csi=csi)
    meta = pd.DataFrame({"chr": ["1", "1"], "tss_hg19": [8, 8], "strand": ["+", "-"]}, index=["plus", "minus"])
    store = PersonalSequenceStore(["plus", "minus"], ["person"], 8, meta, fasta,
                                  str(tmp_path / "chr{chrom}.vcf.gz"))
    try:
        assert np.array_equal(store.haplotypes(0, 0)[0], np.array([0, 1, 2, 3, 0, 1, 2, 3]))
        assert np.array_equal(store.haplotypes(0, 0)[1], np.array([0, 3, 2, 0, 0, 1, 2, 3]))
        assert np.array_equal(store.haplotypes(1, 0), 3 - store.haplotypes(0, 0)[:, ::-1])
    finally:
        store.close()


def test_training_labels_exclude_test_ids(tmp_path):
    groups = {"train": ["g1"], "validation": ["g2"], "test": ["g3"]}
    people = {"train": ["p1", "p2"], "validation": ["p3", "p4"], "test": ["p5", "p6"]}
    (tmp_path / "splits.json").write_text(json.dumps({"gene_splits": groups, "individual_splits": people}))
    pd.DataFrame({"region_id": ["g1", "g2", "g3"], "chr": [1] * 3,
                  "tss_hg19": [10, 20, 30], "strand": ["+"] * 3}).to_csv(tmp_path / "genes.tsv", sep="\t", index=False)
    values = np.ones((3, 6))
    values[2] = np.nan
    values[:, 4:] = np.nan
    np.savez(tmp_path / "expression.npz", gene_ids=np.array(["g1", "g2", "g3"]),
             sample_ids=np.array([f"p{i}" for i in range(1, 7)]), corrected_log_tpm=values, train_zscore=values)
    manifest = {"fasta": "genome.fa", "vcf_pattern": "chr{chrom}.vcf.gz", "gene_metadata": "genes.tsv",
                "expression": "expression.npz", "splits": "splits.json"}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    data = load_manifest(path, "train_validation")
    assert data.expression.index.tolist() == ["g1", "g2"]
    assert data.expression.columns.tolist() == ["p1", "p2", "p3", "p4"]
    assert data.paths["fasta"] == tmp_path / "genome.fa"
