"""Portable publication style and command-line options for paper plots."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

BLUE,PURPLE,GREEN,GRAY,ORANGE,GOLD = "#1e6091","#8073ac","#52b788","#9c9c9c","#e07a5f","#e9c46a"

def initialize(figure, size):
    parser = argparse.ArgumentParser(description="Redraw the paper figure from released source data.")
    parser.add_argument("--font-dir", type=Path, default=os.environ.get("GENEPERC_FONT_DIR"), help="Directory containing licensed Times New Roman .ttf files; alternatively install the font system-wide.")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "figures")
    args = parser.parse_args()
    if args.font_dir:
        directory = Path(args.font_dir)
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        for path in directory.glob("*.ttf"):
            fm.fontManager.addfont(str(path))
    try:
        font = fm.findfont(fm.FontProperties(family="Times New Roman"), fallback_to_default=False)
    except ValueError:
        # A cached font list may predate a local font installation.
        for path in fm.findSystemFonts():
            try:
                if fm.FontProperties(fname=path).get_name() == "Times New Roman":
                    fm.fontManager.addfont(path)
            except (OSError, RuntimeError):
                continue
        try:
            font = fm.findfont(fm.FontProperties(family="Times New Roman"), fallback_to_default=False)
        except ValueError as exc:
            raise RuntimeError("Install Times New Roman or pass --font-dir /path/to/licensed/fonts.") from exc
    plt.rcParams.update({"font.family":"Times New Roman","font.serif":["Times New Roman"],
        "font.size":size,"axes.titlesize":size+1,"axes.labelsize":size,"legend.fontsize":size-1,
        "xtick.labelsize":size-1,"ytick.labelsize":size-1,"pdf.fonttype":42,"ps.fonttype":42,
        "mathtext.fontset":"custom","mathtext.rm":"Times New Roman",
        "mathtext.it":"Times New Roman:italic","mathtext.bf":"Times New Roman:bold",
        "mathtext.sf":"Times New Roman","mathtext.tt":"Times New Roman","mathtext.cal":"Times New Roman:italic",
        "axes.spines.top":False,"axes.spines.right":False,"savefig.facecolor":"white"})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    return Path(__file__).resolve().parents[1] / "source_data" / figure, args.output_dir

def read(path):
    return json.loads(Path(path).read_text())

def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(fig, folder, stem, tight=True):
    path = folder / f"{stem}.pdf"
    metadata = {"Creator":"GenePERC", "CreationDate":None, "ModDate":None}
    options = {"bbox_inches":"tight", "pad_inches":.04} if tight else {}
    fig.savefig(path, dpi=300, metadata=metadata, **options)
    plt.close(fig)
    return {"pdf":sha(path)}

def panel_letter(ax, letter, size=17):
    ax.text(-.14,1.08,letter,transform=ax.transAxes,fontweight="bold",fontsize=size,va="bottom")
