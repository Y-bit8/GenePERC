#!/usr/bin/env python
"""Build a small local code candidate using an explicit directory allowlist.

This does not upload anything or assign publication permissions. Large resources
and internal audit records are excluded even if present in the checkout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tarfile

DIRECTORIES = ("src", "configs", "models", "examples", "data", "assets", "scripts", "tests", "results", "paper", "baselines")
TOP_FILES = ("README.md", "LICENSE", "CITATION.cff", "pyproject.toml",
             ".gitignore", ".gitattributes", "requirements.txt", "requirements-features.txt",
             "requirements-enformer-training.txt", "requirements-dev.txt",
             "requirements-baselines.txt", "requirements-enformer-baseline.txt")
SKIP_PARTS = {"__pycache__", ".pytest_cache", "generated", "audit", "release_assets"}
NON_PDF_FIGURES = {".png", ".svg", ".pptx", ".jpg", ".jpeg", ".tif", ".tiff", ".eps", ".ps"}


def candidates(root):
    paths = [root / name for name in TOP_FILES if (root / name).is_file()]
    for directory in DIRECTORIES:
        paths.extend(path for path in (root / directory).rglob("*")
                     if path.is_file() and not path.is_symlink()
                     and not SKIP_PARTS.intersection(path.relative_to(root).parts)
                     and not any(part.endswith(".egg-info") for part in path.parts)
                     and not (path.is_relative_to(root / "paper/figures")
                              and path.suffix.lower() in NON_PDF_FIGURES)
                     and path.suffix not in (".pyc", ".pyo"))
    return sorted(set(paths))


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root / "release_assets/GENEPERC_V0_code.tar.gz")
    parser.add_argument("--stage-dir", type=Path,
                        help="Also prepare a clean source directory under release_assets/.")
    args = parser.parse_args()
    files = candidates(root)
    if args.stage_dir:
        stage = args.stage_dir.resolve()
        resources = (root / "release_assets").resolve()
        if stage == resources or not stage.is_relative_to(resources):
            raise ValueError("Stage directory must be a subdirectory of release_assets/")
        relative_files = {path.relative_to(root) for path in files}
        if stage.exists():
            for path in stage.rglob("*"):
                if path.is_file() and path.relative_to(stage) not in relative_files:
                    path.unlink()
            for path in sorted(stage.rglob("*"), key=lambda p: len(p.parts), reverse=True):
                if path.is_dir() and not any(path.iterdir()):
                    path.rmdir()
        for source in files:
            destination = stage / source.relative_to(root)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(source.read_bytes())
    records = [{"path": str(path.relative_to(root)), "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in files]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.output, "w:gz", compresslevel=6) as archive:
        for path in files:
            info = archive.gettarinfo(str(path), arcname=str(Path("GENEPERC_V0") / path.relative_to(root)))
            info.uid = info.gid = info.mtime = 0
            info.uname = info.gname = ""
            with path.open("rb") as stream:
                archive.addfile(info, stream)
    manifest = {"schema_version": 1, "archive": args.output.name, "publication_status": "local_candidate",
                "software_license_spdx": "MIT",
                "file_count": len(records), "uncompressed_bytes": sum(record["bytes"] for record in records),
                "archive_bytes": args.output.stat().st_size,
                "archive_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
                "large_resources_included": False, "external_upload_performed": False, "files": records}
    args.output.with_suffix("").with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({key: value for key, value in manifest.items() if key != "files"}, indent=2))


if __name__ == "__main__":
    main()
