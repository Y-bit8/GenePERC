#!/usr/bin/env python
"""Fine-tune Enformer with the pairwise expression-difference objective."""
import argparse
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="Prepared DNA manifest; see README.md and examples/enformer_ft_sequence_manifest.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=root / "configs/enformer_ft_training.json")
    parser.add_argument("--backbone-config", type=Path, default=root / "assets/enformer_ft_config.json")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pretrained-model", help="Original pretrained Enformer local directory or Hugging Face identifier")
    source.add_argument("--checkpoint", type=Path, help="Warm-start from tensor-only Enformer-FT weights")
    parser.add_argument("--devices", type=int, default=4)
    parser.add_argument("--accelerator", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", type=str, help="Resume full local Lightning training state, including optimizer")
    args = parser.parse_args()
    from geneperc.enformer_ft_training import train
    result = train(args.manifest, args.output_dir, json.loads(args.config.read_text()),
                   json.loads(args.backbone_config.read_text()), pretrained_model=args.pretrained_model,
                   checkpoint=args.checkpoint, devices=args.devices, accelerator=args.accelerator,
                   workers=args.workers, resume=args.resume)
    if result is not None:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
