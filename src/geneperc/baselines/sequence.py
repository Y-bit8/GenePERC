"""Common hg19 sequence and fixed-partition inputs for the paper baselines.

DNA windows retain VCF genotype-tuple order, including unphased calls. Missing
alleles retain REF. No imputation or new phasing is performed here.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint_sequential

DNA_TO_TOKEN = np.full(256, 4, dtype=np.uint8)
for _base, _token in zip(b"ACGT", range(4)):
    DNA_TO_TOKEN[_base] = _token
DNA_COMPLEMENT = np.asarray([3, 2, 1, 0, 4], dtype=np.uint8)


@dataclass
class BaselineData:
    manifest_path: Path
    config: dict[str, Any]
    gene_groups: dict[str, np.ndarray]
    person_groups: dict[str, np.ndarray]
    metadata: pd.DataFrame
    expression: pd.DataFrame
    zscores: pd.DataFrame
    paths: dict[str, Any]


def load_manifest(path: str | Path, label_mode: str = "all") -> BaselineData:
    """Read shared inputs, exposing only TRAIN/validation labels for training."""
    path = Path(path).resolve()
    config = json.loads(path.read_text())

    def resolve(value):
        value = Path(value)
        return value.resolve() if value.is_absolute() else (path.parent / value).resolve()

    required = ("fasta", "vcf_pattern", "gene_metadata", "expression", "splits")
    absent = [key for key in required if key not in config]
    if absent:
        raise ValueError(f"Manifest missing fields: {absent}")
    paths = {key: resolve(config[key]) for key in required}
    # A VCF pattern contains a literal {chrom}, resolved after a chromosome is known.
    paths["vcf_pattern"] = str(paths["vcf_pattern"])
    splits = json.loads(paths["splits"].read_text())
    gene_groups = {key: np.asarray(value, dtype=str) for key, value in splits["gene_splits"].items()}
    person_groups = {key: np.asarray(value, dtype=str) for key, value in splits["individual_splits"].items()}
    for name, groups in (("gene", gene_groups), ("individual", person_groups)):
        if set(groups) != {"train", "validation", "test"}:
            raise ValueError(f"Expected train, validation and test {name} partitions")
        all_ids = [item for values in groups.values() for item in values]
        if len(set(all_ids)) != len(all_ids) or not all(len(value) for value in groups.values()):
            raise ValueError(f"Overlapping, repeated or empty {name} partitions")
    metadata = pd.read_csv(paths["gene_metadata"], sep="\t", dtype={"chr": str}, index_col="region_id")
    metadata.index = metadata.index.astype(str)
    if not metadata.index.is_unique:
        raise ValueError("Repeated gene metadata identifiers")
    metadata["pos"] = metadata["tss_hg19"].astype(np.int64)
    if not metadata["strand"].isin(["+", "-"]).all():
        raise ValueError("Gene strand must be + or -")
    all_genes = np.concatenate([gene_groups[key] for key in ("train", "validation", "test")])
    metadata = metadata.loc[all_genes]
    if label_mode not in ("all", "train_validation"):
        raise ValueError("label_mode must be all or train_validation")
    selected = ("train", "validation") if label_mode == "train_validation" else ("train", "validation", "test")
    wanted_genes = np.concatenate([gene_groups[key] for key in selected])
    wanted_people = np.concatenate([person_groups[key] for key in selected])
    with np.load(paths["expression"], allow_pickle=False) as values:
        genes, people = values["gene_ids"].astype(str), values["sample_ids"].astype(str)
        if len(set(genes)) != len(genes) or len(set(people)) != len(people):
            raise ValueError("Repeated expression identifiers")
        gi = np.asarray([list(genes).index(gene) for gene in wanted_genes])
        pi = np.asarray([list(people).index(person) for person in wanted_people])
        tables = {}
        for key in ("corrected_log_tpm", "train_zscore"):
            matrix = values[key]
            if matrix.shape != (len(genes), len(people)):
                raise ValueError(f"Wrong {key} matrix shape")
            matrix = matrix[np.ix_(gi, pi)]
            if not np.isfinite(matrix).all():
                raise ValueError(f"Non-finite {key} values")
            tables[key] = pd.DataFrame(matrix, index=wanted_genes, columns=wanted_people)
    if config.get("sage_reference"):
        paths["sage_reference"] = resolve(config["sage_reference"])
    return BaselineData(path, config, gene_groups, person_groups, metadata,
                        tables["corrected_log_tpm"], tables["train_zscore"], paths)


@dataclass
class GeneWindow:
    reference: bytes
    records: list[Any]
    start: int
    reverse_complement: bool


class PersonalSequenceStore:
    """Build strand-oriented, SNP-only windows from indexed FASTA and VCFs."""
    def __init__(self, genes: Iterable[str], samples: Iterable[str], input_length: int,
                 metadata: pd.DataFrame, fasta_path: str | Path,
                 vcf_pattern: str | Path | None = None, cache_genes: int = 4,
                 vcf_directory: str | Path | None = None):
        self.genes = np.asarray(list(genes), dtype=str)
        self.samples = np.asarray(list(samples), dtype=str)
        self.input_length = int(input_length)
        self.metadata = metadata.loc[self.genes].copy()
        self.metadata["chr"] = self.metadata["chr"].astype(str)
        if "pos" not in self.metadata:
            self.metadata["pos"] = self.metadata["tss_hg19"]
        self.fasta_path = str(fasta_path)
        if vcf_pattern is None:
            if vcf_directory is None:
                raise ValueError("A vcf_pattern is required")
            vcf_pattern = Path(vcf_directory) / "chr{chrom}.vcf.gz"
        self.vcf_pattern = str(vcf_pattern)
        self.cache_genes = int(cache_genes)
        self._genome = None
        self._vcfs = {}
        self._windows = OrderedDict()

    def __getstate__(self):
        state = self.__dict__.copy()
        state.update(_genome=None, _vcfs={}, _windows=OrderedDict())
        return state

    def _get_genome(self):
        if self._genome is None:
            import pysam
            self._genome = pysam.FastaFile(self.fasta_path)
        return self._genome

    def _get_vcf(self, chromosome):
        if chromosome not in self._vcfs:
            import pysam
            path = Path(self.vcf_pattern.format(chrom=chromosome))
            if not path.exists() or not any(Path(f"{path}{suffix}").exists() for suffix in (".tbi", ".csi")):
                raise FileNotFoundError(path)
            self._vcfs[chromosome] = pysam.VariantFile(str(path))
        return self._vcfs[chromosome]

    def _load_window(self, gene_index, shift):
        key = int(gene_index), int(shift)
        if key in self._windows:
            self._windows.move_to_end(key)
            return self._windows[key]
        row = self.metadata.iloc[int(gene_index)]
        chromosome = str(row["chr"])
        center = int(row["pos"]) + int(shift)
        start = center - self.input_length // 2
        end = start + self.input_length
        genome = self._get_genome()
        contig = f"chr{chromosome}"
        contig_length = genome.get_reference_length(contig)
        fetch_start, fetch_end = max(0, start), min(contig_length, end)
        sequence = (b"N" * max(0, -start)
                    + genome.fetch(contig, fetch_start, fetch_end).upper().encode("ascii")
                    + b"N" * max(0, end - contig_length))
        if len(sequence) != self.input_length:
            raise RuntimeError(f"Invalid reference length for {self.genes[gene_index]}")
        records = [record for record in self._get_vcf(chromosome).fetch(chromosome, fetch_start, fetch_end)
                   if len(record.ref) == 1 and record.alts is not None
                   and all(len(alt) == 1 for alt in record.alts)]
        window = GeneWindow(sequence, records, start, bool(row["strand"] != "+"))
        self._windows[key] = window
        while len(self._windows) > self.cache_genes:
            self._windows.popitem(last=False)
        return window

    @staticmethod
    def _personalize(window, sample, haplotype):
        sequence = bytearray(window.reference)
        for record in window.records:
            genotype = record.samples[sample].get("GT")
            if not genotype or haplotype >= len(genotype) or genotype[haplotype] in (None, 0):
                continue
            allele_index = int(genotype[haplotype])
            if record.alts is None or allele_index > len(record.alts):
                continue
            position = int(record.pos) - int(window.start) - 1
            if not 0 <= position < len(sequence):
                continue
            reference = record.ref.upper().encode("ascii")
            alternate = record.alts[allele_index - 1].upper().encode("ascii")
            if len(reference) != 1 or len(alternate) != 1 or sequence[position:position + 1] != reference:
                continue
            sequence[position] = alternate[0]
        return bytes(sequence)

    @staticmethod
    def _tokens(sequence):
        return DNA_TO_TOKEN[np.frombuffer(sequence, dtype=np.uint8)]

    def haplotypes(self, gene_index, sample_index, shift=0, augment_reverse_complement=False):
        window = self._load_window(gene_index, shift)
        sample = str(self.samples[int(sample_index)])
        values = np.stack([self._tokens(self._personalize(window, sample, hap)) for hap in (0, 1)])
        if window.reverse_complement ^ bool(augment_reverse_complement):
            values = DNA_COMPLEMENT[values[:, ::-1]].copy()
        return values.astype(np.uint8, copy=False)

    def reference(self, gene_index, shift=0, augment_reverse_complement=False):
        window = self._load_window(gene_index, shift)
        values = self._tokens(window.reference)
        if window.reverse_complement ^ bool(augment_reverse_complement):
            values = DNA_COMPLEMENT[values[::-1]].copy()
        return values.astype(np.uint8, copy=False)

    def close(self):
        if self._genome is not None:
            self._genome.close()
            self._genome = None
        for vcf in self._vcfs.values():
            vcf.close()
        self._vcfs.clear()


def make_sequence_store(data, genes, sample_ids, input_length=196608, cache_genes=4):
    return PersonalSequenceStore(genes, sample_ids, input_length, data.metadata,
                                 data.paths["fasta"], data.paths["vcf_pattern"], cache_genes)


def tokens_to_one_hot(tokens):
    return F.one_hot(tokens.long().clamp(min=0, max=4), num_classes=5)[..., :4].float()


def non_reentrant_checkpointed_trunk(backbone, x):
    x = backbone.stem(x.transpose(1, 2))
    x = backbone.conv_tower(x).transpose(1, 2)
    x = checkpoint_sequential(backbone.transformer, len(backbone.transformer), x,
                              use_reentrant=False)
    return backbone.final_pointwise(backbone.crop_final(x))
