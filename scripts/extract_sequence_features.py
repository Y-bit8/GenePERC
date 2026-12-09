#!/usr/bin/env python
"""Extract hidden and PCA features from already constructed diploid DNA.

Input NPZ: reference [393216,4], haplotypes [N,2,393216,4], optional sample_ids.
This optional GPU step is separate from fast inference on the supplied panel.
"""
import argparse
from pathlib import Path
import numpy as np
from geneperc.sequence import FrozenEnformerFeatures, project_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    with np.load(args.input, allow_pickle=False) as z:
        reference = z["reference"]
        haplotypes = z["haplotypes"]
        sample_ids = z["sample_ids"] if "sample_ids" in z else np.arange(len(haplotypes)).astype(str)
    model = FrozenEnformerFeatures(args.checkpoint, args.config, args.device)
    ref = model(reference[None])["hidden"][0]
    flat = haplotypes.reshape(-1, *haplotypes.shape[2:])
    outputs = [model(flat[start:start + args.batch_size]) for start in range(0, len(flat), args.batch_size)]
    hidden = np.concatenate([output["hidden"] for output in outputs]).reshape(len(haplotypes), 2, 3072)
    expression = np.concatenate([output["expression"] for output in outputs]).reshape(-1, 2).mean(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, reference_hidden=ref, haplotype_hidden=hidden,
                        Enformer_FT=expression, sample_ids=sample_ids,
                        **project_features(ref, hidden, args.model_dir))


if __name__ == "__main__":
    main()
