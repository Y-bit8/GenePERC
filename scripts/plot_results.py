#!/usr/bin/env python3
"""Draw the paper PDFs from saved result tables."""

from pathlib import Path
import argparse
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font-dir", type=Path,
                        help="Directory containing Times New Roman fonts.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/paper_results")
    args = parser.parse_args()
    figures = args.output_dir.resolve() / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    command = [sys.executable, str(ROOT / "paper/plotting/plot_all.py"),
               "--output-dir", str(figures)]
    if args.font_dir:
        command.extend(["--font-dir", str(args.font_dir.resolve())])
    subprocess.run(command, check=True)

    source = ROOT / "paper/figures/fig1_geneperc_framework.pdf"
    destination = figures / source.name
    if source.resolve() != destination.resolve():
        shutil.copy2(source, destination)
    print(f"Paper PDFs saved to {figures}")


if __name__ == "__main__":
    main()
