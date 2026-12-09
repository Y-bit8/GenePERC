import numpy as np
import pytest

from geneperc.baselines.enformer import normalize_readout, readout


def test_pretrained_track_log_then_bin_sum_and_diploid_mean():
    output = np.zeros((2, 450, 5111), dtype=np.float32)
    output[0, 447:450, 5110] = [1, 2, 3]
    output[1, 447:450, 5110] = [3, 4, 5]
    output[:, 447:450, 0] = 999
    actual = readout(output)
    expected = np.log1p(np.array([[1, 2, 3], [3, 4, 5]], dtype=np.float32)).sum(axis=1)
    np.testing.assert_array_equal(actual, expected)
    result = normalize_readout(actual, reference=np.float32(.3), train_mean=np.float32(.1), scale=np.float32(2))
    assert result.dtype == np.float32
    assert result == (expected.mean(dtype=np.float32) - np.float32(.3) - np.float32(.1)) / np.float32(2)
    assert not np.allclose(actual, np.log1p(np.array([[1, 2, 3], [3, 4, 5]]).sum(axis=1)))


@pytest.mark.parametrize("position,strand", [(10, "+"), (10, "-"), (990, "+"), (990, "-"),
                                             (500, "+"), (500, "-")])
def test_boundary_padding_precedes_strand_reversal(tmp_path, position, strand):
    pysam = pytest.importorskip("pysam")
    pytest.importorskip("SAGEnet")
    import pandas as pd
    from types import SimpleNamespace
    from SAGEnet.data import onehot_encoding
    from geneperc.baselines.sage_data import SagePersonalDataset

    dna = "ACGT" * 250
    fasta = tmp_path / "hg19.fa"
    fasta.write_text(">chr1\n" + dna + "\n")
    pysam.faidx(str(fasta))
    vcf = tmp_path / "chr1.vcf"
    vcf.write_text("##fileformat=VCFv4.2\n##contig=<ID=1,length=1000>\n"
                   "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n"
                   "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n"
                   "1\t501\t.\tA\tC\t.\tPASS\t.\tGT\t0|1\n"
                   "1\t509\t.\tA\tAT\t.\tPASS\t.\tGT\t1|0\n"
                   "1\t517\t.\tAC\tA\t.\tPASS\t.\tGT\t0|1\n"
                   "1\t987\t.\tG\tGA\t.\tPASS\t.\tGT\t1|0\n"
                   "1\t995\t.\tG\tT\t.\tPASS\t.\tGT\t0|1\n")
    pysam.tabix_compress(str(vcf), str(vcf) + ".gz", force=True)
    pysam.tabix_index(str(vcf) + ".gz", preset="vcf", force=True)
    inputs = SimpleNamespace(fasta=fasta, vcf_pattern=str(tmp_path / "chr{chrom}.vcf.gz"),
                             metadata=pd.DataFrame([dict(chr="1", tss_hg19=position, strand=strand)], index=["G"]),
                             train_samples=np.array(["S1"]))
    dataset = SagePersonalDataset(inputs, ["G"], ["S1"], input_length=64, pad_genomic_boundaries=True)
    x = dataset[0][0].numpy()
    if position == 500:
        original = SagePersonalDataset(inputs, ["G"], ["S1"], input_length=64)
        np.testing.assert_array_equal(x, original[0][0].numpy())
        assert not np.array_equal(x[0], x[1])
        original.close()
        dataset.close()
        return
    start, end = position - 32, position + 32
    expected = "N" * max(0, -start) + dna[max(0, start):min(1000, end)] + "N" * max(0, end - 1000)
    ref = onehot_encoding(expected, 64, reverse_complement=strand == "-")
    np.testing.assert_array_equal(x[0, :4], ref)
    maternal = expected
    if start <= 986 < end:
        index = 986 - start
        maternal = (maternal[:index] + "GA" + maternal[index + 1:])[:64]
    np.testing.assert_array_equal(x[1, :4], onehot_encoding(maternal, 64, reverse_complement=strand == "-"))
    personal = list(expected)
    if start <= 994 < end:
        personal[994 - start] = "T"
    alt = onehot_encoding("".join(personal), 64, reverse_complement=strand == "-")
    np.testing.assert_array_equal(x[1, 4:], alt)
    dataset.close()


def test_enformer_batched_raw_readouts_keep_gene_person_haplotype_order(monkeypatch):
    import torch
    from types import SimpleNamespace
    import geneperc.baselines.enformer as enformer
    import geneperc.baselines.sage_data as sage_data

    class Dataset:
        def __init__(self, inputs, genes, samples, **kwargs):
            assert kwargs["pad_genomic_boundaries"] is True
            assert kwargs["labels"] is False
            self.samples = samples

        def _window(self, index):
            return (None, None, None, None, np.full((4, 16), index + 1, np.float32), None)

        def __getitem__(self, index):
            gi, si = divmod(index, len(self.samples))
            x = torch.zeros(2, 8, 16)
            x[1, :4] = 10 * gi + 2 * si + 2
            x[1, 4:] = 10 * gi + 2 * si + 3
            return x, None, gi, si

        def close(self):
            pass

    class Model:
        def __init__(self):
            self.batch_sizes = []

        def predict_on_batch(self, sequence):
            self.batch_sizes.append(len(sequence))
            return {"human": sequence[:, 0, 0]}

    monkeypatch.setattr(sage_data, "SagePersonalDataset", Dataset)
    monkeypatch.setattr(enformer, "INPUT_LENGTH", 16)
    monkeypatch.setattr(enformer, "readout", lambda output: np.asarray(output, np.float32))
    model = Model()
    actual = enformer.extract_raw_readouts(SimpleNamespace(), ["G1", "G2"], ["S1", "S2", "S3"], model, batch_size=4)
    np.testing.assert_array_equal(actual["reference_readout"], [1, 2])
    np.testing.assert_array_equal(actual["haplotype_readout"], [[[2, 3], [4, 5], [6, 7]],
                                                               [[12, 13], [14, 15], [16, 17]]])
    assert model.batch_sizes == [1, 4, 2, 1, 4, 2]
    assert int(actual["forward_calls"]) == 6
