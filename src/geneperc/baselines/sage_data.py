"""SAGE's own 40 kb sequence construction from an hg19 FASTA and indexed VCFs."""
from __future__ import annotations

from collections import OrderedDict
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def _unique(values, name):
    values = np.asarray(values, dtype=str)
    if len(values) != len(set(values.tolist())):
        raise ValueError(f"Duplicate {name}")
    return values


class SageInputs:
    def __init__(self, manifest):
        self.manifest = Path(manifest).resolve()
        self.spec = json.loads(self.manifest.read_text())
        self.root = self.manifest.parent
        self.fasta = self.path("fasta")
        self.vcf_pattern = str(self.path("vcf_pattern"))
        self.metadata = pd.read_csv(self.path("gene_metadata"), sep="\t", dtype={"chr": str}).set_index("region_id")
        _unique(self.metadata.index, "metadata genes")
        self.metadata["chr"] = self.metadata["chr"].str.removeprefix("chr")
        self.metadata["tss_hg19"] = pd.to_numeric(self.metadata["tss_hg19"]).astype(np.int64)
        if not self.metadata["strand"].isin(["+", "-"]).all():
            raise ValueError("Gene strands must be + or -")
        self.splits = json.loads(self.path("splits").read_text())
        for key in ("gene_splits", "individual_splits"):
            _unique([x for values in self.splits[key].values() for x in values], key)
        self.train_samples = np.asarray(self.splits["individual_splits"]["train"], dtype=str)
        self._expression = None

    def path(self, key):
        path = Path(self.spec[key]).expanduser()
        return path if path.is_absolute() else self.root / path

    def expression(self):
        if self._expression is None:
            with np.load(self.path("expression"), allow_pickle=False) as z:
                genes = _unique(z["gene_ids"], "expression genes")
                people = _unique(z["sample_ids"], "expression individuals")
                used_genes = [g for split in ("train", "validation")
                              for g in self.splits["gene_splits"][split]]
                used_people = [p for split in ("train", "validation")
                               for p in self.splits["individual_splits"][split]]
                gi = pd.Index(genes).get_indexer(used_genes)
                pi = pd.Index(people).get_indexer(used_people)
                if (gi < 0).any() or (pi < 0).any():
                    raise ValueError("Expression is missing training or validation IDs")
                self._expression = tuple(pd.DataFrame(z[key][np.ix_(gi, pi)], index=used_genes,
                                                       columns=used_people)
                                         for key in ("corrected_log_tpm", "train_zscore"))
            if not all(np.isfinite(frame.to_numpy()).all() for frame in self._expression):
                raise ValueError("Expression contains non-finite values")
        return self._expression


class SagePersonalDataset(Dataset):
    """The original window-local SNV/indel and GT tuple-order conventions.

    Prediction does not open expression tables. Missing GT alleles retain REF;
    unphased GTs retain their stored tuple order, matching the original runs.
    """
    def __init__(self, inputs, genes, sample_ids, *, labels=False, input_length=40000,
                 cache_genes=8, pad_genomic_boundaries=False):
        self.inputs = inputs
        self.genes = _unique(genes, "selected genes")
        self.sample_ids = _unique(sample_ids, "selected individuals")
        self.metadata = inputs.metadata.loc[self.genes].copy()
        self.input_length = int(input_length)
        self.cache_genes = int(cache_genes)
        self.pad_genomic_boundaries = bool(pad_genomic_boundaries)
        if labels:
            expression, zscores = inputs.expression()
            self.mean_expression = expression.loc[self.genes, inputs.train_samples].mean(axis=1).to_numpy(np.float32)
            self.targets = zscores.loc[self.genes, self.sample_ids].to_numpy(np.float32)
        else:
            self.mean_expression = np.zeros(len(self.genes), np.float32)
            self.targets = np.zeros((len(self.genes), len(self.sample_ids)), np.float32)
        self._fasta = None
        self._vcfs = {}
        self._genes = OrderedDict()

    def __len__(self):
        return len(self.genes) * len(self.sample_ids)

    def __getstate__(self):
        state = self.__dict__.copy()
        state.update(_fasta=None, _vcfs={}, _genes=OrderedDict())
        return state

    def _window(self, index):
        from SAGEnet.data import onehot_encoding
        import pysam

        if index in self._genes:
            self._genes.move_to_end(index)
            return self._genes[index]
        if self._fasta is None:
            self._fasta = pysam.FastaFile(str(self.inputs.fasta))
        row = self.metadata.iloc[index]
        chrom = str(row["chr"])
        contig = f"chr{chrom}" if f"chr{chrom}" in self._fasta.references else chrom
        pos = int(row["tss_hg19"])
        requested_start = pos - self.input_length // 2
        requested_end = pos + self.input_length // 2
        start = max(0, requested_start)
        end = min(self._fasta.get_reference_length(contig), requested_end)
        reference = self._fasta.fetch(contig, start, end).upper()
        if self.pad_genomic_boundaries:
            # Complete the forward genomic window before variant insertion and
            # strand reversal. Padding a clipped sequence after reversal would
            # move a terminal gene away from the center of the model input.
            reference = "N" * (start - requested_start) + reference + "N" * (requested_end - end)
        reverse = row["strand"] != "+"
        if chrom not in self._vcfs:
            path = self.inputs.vcf_pattern.format(chrom=chrom)
            self._vcfs[chrom] = pysam.VariantFile(path)
        vcf = self._vcfs[chrom]
        vcontig = chrom if chrom in vcf.header.contigs else f"chr{chrom}"
        sequence_start = requested_start if self.pad_genomic_boundaries else start
        window = (reference, list(vcf.fetch(vcontig, start, end)), sequence_start, reverse,
                  onehot_encoding(reference, self.input_length, reverse_complement=reverse),
                  self.inputs.vcf_pattern.format(chrom=chrom))
        self._genes[index] = window
        while len(self._genes) > self.cache_genes:
            self._genes.popitem(last=False)
        return window

    def __getitem__(self, item):
        from SAGEnet.data import modify_personal_seqs_from_records_list, onehot_encoding

        index, global_batch = item if isinstance(item, tuple) else (item, None)
        gene_index, person_index = divmod(int(index), len(self.sample_ids))
        sample = str(self.sample_ids[person_index])
        ref, records, start, reverse, ref_encoded, vcf_path = self._window(gene_index)
        records = [r for r in records if r.samples[sample].get("GT") not in ((0, 0), (None, None), None)]
        haplotypes = modify_personal_seqs_from_records_list(
            ref, records, sample, start, only_snps=0, maf_min=-1, maf_max=2,
            train_subs_vcf_file_path=vcf_path, train_subs=self.inputs.train_samples,
            verbose=False)
        personal = np.concatenate([onehot_encoding(h[:self.input_length], self.input_length,
                                                   reverse_complement=reverse)
                                   for h in haplotypes], axis=0)
        reference = np.concatenate([ref_encoded, ref_encoded], axis=0)
        sequence = torch.from_numpy(np.stack([reference, personal])).float()
        target = torch.tensor([self.mean_expression[gene_index], self.targets[gene_index, person_index]], dtype=torch.float32)
        result = (sequence, target, gene_index, person_index)
        return result if global_batch is None else (*result, int(global_batch))

    def close(self):
        if self._fasta is not None:
            self._fasta.close()
            self._fasta = None
        for handle in self._vcfs.values():
            handle.close()
        self._vcfs.clear()
        self._genes.clear()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class SageReferenceDataset(Dataset):
    """Reference-only training on the original 11,169-gene pool."""
    def __init__(self, inputs, input_length=40000):
        with np.load(inputs.path("sage_reference"), allow_pickle=False) as z:
            self.genes = _unique(z["gene_ids"], "R-SAGE training genes")
            self.chromosomes = z["chromosomes"].astype(str)
            self.positions = z["tss_hg19"].astype(np.int64)
            self.strands = z["strands"].astype(str)
            self.targets = z["mean_expression"].astype(np.float32)
            if z["train_sample_ids"].astype(str).tolist() != inputs.train_samples.tolist():
                raise ValueError("R-SAGE target training individuals differ from the manifest")
        if not np.isfinite(self.targets).all() or self.targets.shape != (len(self.genes),):
            raise ValueError("Invalid R-SAGE reference targets")
        self.fasta = inputs.fasta
        self.input_length = int(input_length)
        self._fasta = None

    def __len__(self):
        return len(self.genes)

    def __getstate__(self):
        return dict(self.__dict__, _fasta=None)

    def __getitem__(self, index):
        import pysam
        from SAGEnet.data import onehot_encoding

        if self._fasta is None:
            self._fasta = pysam.FastaFile(str(self.fasta))
        chrom = str(self.chromosomes[index]).removeprefix("chr")
        contig = f"chr{chrom}" if f"chr{chrom}" in self._fasta.references else chrom
        pos = int(self.positions[index])
        start = max(0, pos - self.input_length // 2)
        end = min(self._fasta.get_reference_length(contig), pos + self.input_length // 2)
        sequence = self._fasta.fetch(contig, start, end).upper()
        encoded = onehot_encoding(sequence, self.input_length, reverse_complement=self.strands[index] != "+")
        return torch.from_numpy(encoded).float(), torch.tensor(self.targets[index])

    def close(self):
        if self._fasta is not None:
            self._fasta.close()
            self._fasta = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
