"""Redraw all quantitative paper figures using the same CLI font options."""
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    for figure in (2, 3, 4, 5):
        subprocess.run([sys.executable, str(Path(__file__).with_name(f"plot_fig{figure}.py")), *sys.argv[1:]], check=True)
