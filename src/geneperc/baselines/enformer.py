"""Fixed pretrained Enformer GM12878 CAGE baseline used in Figure 2.

The TensorFlow Hub model is an external dependency. The saved TRAIN-derived
feature scales reproduce the original fixed affine readout without fitting an
expression head. Sequence construction includes window-local SNVs and indels.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np

MODEL_URL = "https://tfhub.dev/deepmind/enformer/1"
INPUT_LENGTH = 393216
CENTER_BINS = (447, 448, 449)
HUMAN_TRACK = 5110


def readout(human_predictions):
    values = np.asarray(human_predictions)
    if values.ndim != 3 or values.shape[1] <= max(CENTER_BINS) or values.shape[2] <= HUMAN_TRACK:
        raise ValueError("Expected Enformer human tracks in batch x bin x track order")
    # Preserve the original float32, log-before-bin-sum convention.
    return np.log1p(values[:, CENTER_BINS, HUMAN_TRACK]).sum(axis=1).astype(np.float32)


def normalize_readout(personal, reference, train_mean, scale):
    personal = np.asarray(personal, dtype=np.float32)
    if personal.shape[-1] != 2 or not np.isfinite(personal).all():
        raise ValueError("Expected finite per-haplotype readouts, ending in an axis of length two")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("TRAIN scale must be finite and positive")
    delta = personal.mean(axis=-1, dtype=np.float32) - np.float32(reference)
    return (delta - np.float32(train_mean)) / np.float32(scale)


def load_model(source):
    import tensorflow as tf
    import tensorflow_hub as hub

    for device in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(device, True)
    loaded = hub.load(str(source))
    return loaded.model if hasattr(loaded, "model") else loaded


def _select(values, request, label):
    if request is None:
        return list(values)
    if len(request) == 1 and Path(request[0]).is_file():
        request = Path(request[0]).read_text().split()
    if not request or len(request) != len(set(request)) or not set(request).issubset(values):
        raise ValueError(f"Requested {label} must be distinct members of the selected partition")
    return list(request)


def extract_raw_readouts(inputs, genes, samples, model, *, batch_size=8, progress=None):
    """Compute fixed CAGE readouts, without opening expression or TRAIN scales.

    ``haplotype_readout`` has shape [gene, individual, haplotype]; reference
    readouts have shape [gene]. The batch size counts haplotypes, not donors.
    """
    from .sage_data import SagePersonalDataset

    if batch_size < 2 or batch_size % 2:
        raise ValueError("Enformer --batch-size must be a positive even number of haplotypes")
    genes, samples = list(genes), list(samples)
    if not genes or not samples:
        raise ValueError("Select at least one gene and individual")
    dataset = SagePersonalDataset(inputs, genes, samples, labels=False,
                                  input_length=INPUT_LENGTH, cache_genes=1,
                                  pad_genomic_boundaries=True)
    reference = np.full(len(genes), np.nan, dtype=np.float32)
    haplotypes = np.full((len(genes), len(samples), 2), np.nan, dtype=np.float32)
    calls = 0
    started = time.monotonic()

    def run(encoded):
        nonlocal calls
        output = model.predict_on_batch(np.ascontiguousarray(encoded, dtype=np.float32))["human"]
        calls += 1
        return readout(output.numpy() if hasattr(output, "numpy") else output)

    try:
        for gi, gene in enumerate(genes):
            ref_encoded = dataset._window(gi)[4].T[None]
            reference[gi] = run(ref_encoded)[0]
            encoded, slots = [], []
            for si, sample in enumerate(samples):
                sequence, _, _gi, _si = dataset[gi * len(samples) + si]
                encoded.extend(sequence[1].numpy().reshape(2, 4, INPUT_LENGTH).transpose(0, 2, 1))
                slots.extend([(si, 0), (si, 1)])
                if len(encoded) >= batch_size or si == len(samples) - 1:
                    values = run(np.stack(encoded))
                    for (person, haplotype), value in zip(slots, values):
                        haplotypes[gi, person, haplotype] = value
                    encoded.clear()
                    slots.clear()
                    status = dict(gene_id=gene, completed_individuals=si + 1,
                                  individuals=len(samples), forward_calls=calls,
                                  elapsed_seconds=time.monotonic() - started)
                    if progress is not None:
                        progress(status)
                    print(f"{gene} {si + 1}/{len(samples)} individuals; "
                          f"elapsed={status['elapsed_seconds']:.1f}s", flush=True)
    finally:
        dataset.close()
    if not np.isfinite(reference).all() or not np.isfinite(haplotypes).all():
        raise RuntimeError("Incomplete or non-finite Enformer raw readouts")
    return dict(gene_ids=np.asarray(genes), sample_ids=np.asarray(samples),
                reference_readout=reference, haplotype_readout=haplotypes,
                human_track_index=np.array(HUMAN_TRACK), center_bins=np.asarray(CENTER_BINS),
                input_length=np.array(INPUT_LENGTH), forward_calls=np.array(calls),
                elapsed_seconds=np.array(time.monotonic() - started),
                chromosome_boundary_padding=np.array("forward_genomic_before_RC"))


def _partition(groups, name):
    return [identifier for split in ("train", "validation", "test")
            for identifier in groups[split]] if name == "all" else groups[name]


def predict(manifest, output, *, model_source=MODEL_URL, gene_split="test",
            individual_split="test", genes=None, sample_ids=None, statistics=None,
            batch_size=8, raw_only=False, raw_output=None):
    from .sage_data import SageInputs

    inputs = SageInputs(manifest)
    genes = _select(_partition(inputs.splits["gene_splits"], gene_split), genes, "genes")
    samples = _select(_partition(inputs.splits["individual_splits"], individual_split), sample_ids, "individuals")
    if raw_only:
        raw = extract_raw_readouts(inputs, genes, samples, load_model(model_source), batch_size=batch_size)
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output, **raw)
        return raw
    statistics = Path(statistics or Path(__file__).resolve().parents[3] / "baselines/data/enformer_readout.npz")
    with np.load(statistics, allow_pickle=False) as z:
        index = {gene: i for i, gene in enumerate(z["gene_ids"].astype(str))}
        means = np.array([z["train_person_delta_mean"][index[gene]] for gene in genes], dtype=np.float32)
        scale = np.float32(z["track_scale"][0])
        if int(z["human_track_index"]) != HUMAN_TRACK or tuple(z["center_bins"]) != CENTER_BINS:
            raise ValueError("Readout statistics describe a different pretrained track")
    model = load_model(model_source)
    raw = extract_raw_readouts(inputs, genes, samples, model, batch_size=batch_size)
    if raw_output is not None:
        raw_output = Path(raw_output)
        raw_output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(raw_output, **raw)
    result = np.empty((len(genes), len(samples)), dtype=np.float32)
    for gi in range(len(genes)):
        result[gi] = normalize_readout(raw["haplotype_readout"][gi], raw["reference_readout"][gi],
                                      means[gi], scale)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Targets are opened only after all DNA-only predictions are complete.
    with np.load(inputs.path("expression"), allow_pickle=False) as labels:
        gene_index = {gene: i for i, gene in enumerate(labels["gene_ids"].astype(str))}
        sample_index = {sample: i for i, sample in enumerate(labels["sample_ids"].astype(str))}
        target = labels["train_zscore"][np.ix_([gene_index[g] for g in genes],
                                              [sample_index[s] for s in samples])]
    np.savez_compressed(output, gene_ids=np.asarray(genes), sample_ids=np.asarray(samples),
                        prediction=result.astype(np.float64), target=target.astype(np.float64),
                        model=np.asarray("Enformer"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", default=MODEL_URL, help="TF Hub URL or local SavedModel directory")
    parser.add_argument("--statistics", type=Path, help="Override the fixed included TRAIN readout statistics")
    parser.add_argument("--gene-split", choices=("train", "validation", "test", "all"), default="test")
    parser.add_argument("--individual-split", choices=("train", "validation", "test", "all"), default="test")
    parser.add_argument("--genes", nargs="+")
    parser.add_argument("--sample-ids", nargs="+")
    parser.add_argument("--batch-size", type=int, default=8, help="Haplotype sequences per forward pass")
    parser.add_argument("--raw-only", action="store_true", help="Output DNA-only reference and haplotype readouts")
    parser.add_argument("--raw-output", type=Path, help="Also save raw readouts before normalization")
    args = parser.parse_args()
    predict(args.manifest, args.output, model_source=args.model, gene_split=args.gene_split,
            individual_split=args.individual_split, genes=args.genes, sample_ids=args.sample_ids,
            statistics=args.statistics, batch_size=args.batch_size,
            raw_only=args.raw_only, raw_output=args.raw_output)


if __name__ == "__main__":
    main()
