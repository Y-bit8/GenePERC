import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pysam = pytest.importorskip("pysam")
pytest.importorskip("SAGEnet")
pytest.importorskip("pytorch_lightning")

from geneperc.baselines.sage import _check_run_configuration, _evaluation_targets, _parent
from geneperc.baselines.sage_data import SageInputs, SagePersonalDataset, SageReferenceDataset
from geneperc.baselines.sage_model import PersonalSage, ReferenceSage, initialize_from_reference, load_model
from geneperc.baselines.sage_sampler import ExactGlobalBatchSampler


@pytest.fixture
def sage_manifest(tmp_path):
    fasta = tmp_path / "hg19.fa"
    fasta.write_text(">chr1\n" + "ACGT" * 250 + "\n")
    pysam.faidx(str(fasta))
    samples = ["S1", "S2", "V1", "V2", "T1", "T2"]
    vcf = tmp_path / "chr1.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n##contig=<ID=1,length=1000>\n"
        "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(samples) + "\n"
        "1\t501\t.\tA\tC\t.\tPASS\t.\tGT\t0|0\t1|1\t0|0\t1|1\t0/1\t./.\n"
        "1\t509\t.\tA\tAT\t.\tPASS\t.\tGT\t0|1\t1|0\t0|0\t1|1\t1|0\t0|1\n"
        "1\t517\t.\tAC\tA\t.\tPASS\t.\tGT\t0|0\t1|1\t0|0\t1|1\t1|0\t0|1\n")
    pysam.tabix_compress(str(vcf), str(vcf) + ".gz", force=True)
    pysam.tabix_index(str(vcf) + ".gz", preset="vcf", force=True)
    genes = ["TRAIN", "VALIDATION", "TEST"]
    (tmp_path / "genes.tsv").write_text("region_id\tchr\ttss_hg19\tstrand\n"
                                         "TRAIN\t1\t500\t+\nVALIDATION\t1\t510\t-\nTEST\t1\t520\t+\n")
    splits = dict(gene_splits=dict(train=[genes[0]], validation=[genes[1]], test=[genes[2]]),
                  individual_splits=dict(train=samples[:2], validation=samples[2:4], test=samples[4:]))
    (tmp_path / "splits.json").write_text(json.dumps(splits))
    expression = np.arange(18, dtype=np.float64).reshape(3, 6)
    np.savez(tmp_path / "expression.npz", gene_ids=genes, sample_ids=samples,
             corrected_log_tpm=expression, train_zscore=expression - expression[:, :2].mean(1, keepdims=True))
    np.savez(tmp_path / "reference.npz", gene_ids=["TRAIN"], chromosomes=["1"], tss_hg19=[500],
             strands=["+"], train_sample_ids=samples[:2], mean_expression=np.array([.5], np.float32))
    spec = dict(fasta="hg19.fa", vcf_pattern="chr{chrom}.vcf.gz", gene_metadata="genes.tsv",
                expression="expression.npz", splits="splits.json", sage_reference="reference.npz")
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(spec))
    return path


def test_sage_preserves_window_indels_and_label_free_prediction(sage_manifest):
    inputs = SageInputs(sage_manifest)
    # No expression exists: prediction must use DNA alone.
    (sage_manifest.parent / "expression.npz").unlink()
    ds = SagePersonalDataset(inputs, ["TRAIN"], ["T1", "T2"], input_length=64)
    sequence, target, gene, person = ds[0]
    assert sequence.shape == (2, 8, 64)
    assert (gene, person) == (0, 0)
    assert target.tolist() == [0., 0.]
    # The unphased 0/1 tuple is retained: SNP affects paternal DNA only.
    snp = 501 - (500 - 32) - 1
    assert sequence[1, :4, snp].argmax().item() == 0  # REF A
    assert sequence[1, 4:, snp].argmax().item() == 1  # ALT C
    assert not torch.equal(sequence[1, :4], sequence[0, :4])  # maternal insertion/deletion
    missing = ds[1][0]
    assert missing[1, :4, snp].argmax().item() == 0
    assert missing[1, 4:, snp].argmax().item() == 0
    ds.close()


def test_sage_train_targets_and_reference_donors(sage_manifest):
    inputs = SageInputs(sage_manifest)
    ds = SagePersonalDataset(inputs, ["TRAIN"], ["S1", "S2"], labels=True, input_length=64)
    assert ds.mean_expression.tolist() == [.5]
    np.testing.assert_array_equal(ds.targets, [[-.5, .5]])
    reference = SageReferenceDataset(inputs, input_length=64)
    x, y = reference[0]
    assert x.shape == (4, 64) and float(y) == .5
    ds.close()
    reference.close()
    inputs.train_samples = inputs.train_samples[::-1]
    with pytest.raises(ValueError, match="training individuals"):
        SageReferenceDataset(inputs)


def _tiny_model():
    return dict(input_length=64, first_layer_kernel_number=8, int_layers_kernel_number=4,
                first_layer_kernel_size=4, int_layers_kernel_size=3, hidden_size=8,
                n_conv_blocks=2, n_dilated_conv_blocks=0, h_layers=1, pooling_size=2,
                pooling_type="avg", batch_norm=True, dropout=0., learning_rate=.0005,
                scheduler="cycle")


def test_sage_parent_initialization_checkpoint_and_train_step(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    torch.manual_seed(41)
    reference = ReferenceSage(**_tiny_model())
    path = tmp_path / "reference.ckpt"
    torch.save(dict(state_dict=reference.state_dict(), hyper_parameters=dict(reference.hparams)), path)
    personal = PersonalSage(**_tiny_model(), lam_ref=1., lam_diff=10., exact_global_batch_size=4)
    initialize_from_reference(personal, path)
    for name in ("conv0", "convlayers", "dilated_convlayers"):
        for key, value in getattr(reference, name).state_dict().items():
            torch.testing.assert_close(getattr(personal, name).state_dict()[key], value, rtol=0, atol=0)
    assert isinstance(personal.conv0[0], torch.nn.BatchNorm1d)
    saved = tmp_path / "personal.ckpt"
    torch.save(dict(state_dict=personal.state_dict(), hyper_parameters=dict(personal.hparams)), saved)
    restored = load_model("psage", saved)
    x = torch.randn(4, 2, 8, 64)
    personal.eval()
    restored.eval()
    torch.testing.assert_close(personal(x), restored(x), rtol=0, atol=0)
    personal.train()
    monkeypatch.setattr(personal, "log", lambda *args, **kwargs: None)
    batch = (x, torch.randn(4, 2), torch.arange(4), torch.arange(4), torch.full((4,), 4))
    before = personal.diff_out[0].weight.detach().clone()
    optimizer = torch.optim.Adam(personal.parameters(), lr=.0005, weight_decay=1e-5)
    loss = personal.training_step(batch, 0)
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss) and not torch.equal(personal.diff_out[0].weight, before)


def test_sage_sampler_reproduces_global_shuffle_and_rejects_wrong_parent(tmp_path, monkeypatch):
    rows = []
    for rank in range(4):
        monkeypatch.setenv("LOCAL_RANK", str(rank))
        sampler = ExactGlobalBatchSampler(5, 2, global_batch_size=8, world_size=4, seed=41)
        batches = list(sampler)
        assert len(batches) == 1  # tail of 2 is merged into the final global batch
        rows.extend([index for index, _global in batches[0]])
        assert all(global_size == 10 for _index, global_size in batches[0])
    assert rows == np.random.default_rng(41).permutation(10).tolist()
    folder = tmp_path / "rsage" / "seed41"
    folder.mkdir(parents=True)
    (folder / "selection.json").write_text(json.dumps(dict(method="rsage", seed=42, checkpoint="x")))
    with pytest.raises(ValueError, match="same-seed"):
        _parent(tmp_path, 41)


def test_sage_resume_provenance_and_evaluation_target_alignment(tmp_path, sage_manifest):
    folder = tmp_path / "run"
    folder.mkdir()
    record = dict(method="rsage", seed=41, manifest_sha256="first", config={"batch": 4})
    path = folder / "run_config.json"
    path.write_text(json.dumps(record))
    _check_run_configuration(folder, record)
    with pytest.raises(ValueError, match="different inputs"):
        _check_run_configuration(folder, dict(record, manifest_sha256="changed"))
    assert json.loads(path.read_text()) == record
    inputs = SageInputs(sage_manifest)
    np.testing.assert_array_equal(_evaluation_targets(inputs, ["TEST", "TRAIN"], ["T2", "T1"]),
                                  [[4.5, 3.5], [4.5, 3.5]])
