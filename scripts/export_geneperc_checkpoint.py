#!/usr/bin/env python
"""Export three GenePERC heads, correction and transforms as one portable PT."""
import argparse
import json
from pathlib import Path

from geneperc.checkpoint import export_geneperc_checkpoint


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=root / "models")
    parser.add_argument("--output", type=Path, default=root / "models/geneperc.pt")
    parser.add_argument("--config", type=Path, default=root / "configs/paper.json")
    args = parser.parse_args()
    print(json.dumps(export_geneperc_checkpoint(args.model_dir, args.output, args.config), indent=2))


if __name__ == "__main__":
    main()
