#!/usr/bin/env python3
"""Average baseline member predictions aligned by gene and individual IDs."""
import argparse
from pathlib import Path

from geneperc.baselines.ensemble import average_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = average_predictions(args.inputs, args.output)
    print(f"Saved {result['prediction'].shape[0]} genes x {result['prediction'].shape[1]} individuals to {args.output}")


if __name__ == "__main__":
    main()
