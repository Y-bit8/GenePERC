#!/usr/bin/env python3
"""Download or verify the separately distributed local data resources.

Download public resources from approved URLs, or private release assets using
the caller's GitHub login. Archive extraction rejects path traversal.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe_extract(archive, destination):
    """Accept data files/directories only, including on older Python 3.10."""
    destination = destination.resolve()
    for member in archive.getmembers():
        resolved = (destination / member.name).resolve()
        if not resolved.is_relative_to(destination) or not (member.isfile() or member.isdir()):
            raise ValueError(f"Unsafe data archive entry: {member.name}")
    if "filter" in inspect.signature(archive.extractall).parameters:
        archive.extractall(destination, filter="data")
    else:
        archive.extractall(destination)


class ScopedRedirect(urllib.request.HTTPRedirectHandler):
    """Never forward the GitHub authorization header to a storage hostname."""
    def redirect_request(self, request, fp, code, message, headers, newurl):
        if urllib.parse.urlparse(newurl).scheme != "https":
            raise ValueError("Resource redirect must use HTTPS")
        redirected = super().redirect_request(request, fp, code, message, headers, newurl)
        if urllib.parse.urlparse(request.full_url).netloc != urllib.parse.urlparse(newurl).netloc:
            redirected.remove_header("Authorization")
        return redirected


def github_token():
    """Use caller-owned authentication without printing or writing its token."""
    for name in ("GH_TOKEN", "GITHUB_TOKEN"):
        if os.environ.get(name):
            return os.environ[name]
    cli = shutil.which("gh")
    if cli:
        result = subprocess.run([cli, "auth", "token", "--hostname", "github.com"],
                                capture_output=True, text=True)
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    raise RuntimeError("Private GitHub resource: run 'gh auth login' or supply GH_TOKEN/GITHUB_TOKEN")


def download_resource(resource, destination):
    headers = {"User-Agent": "GenePERC-resource-downloader"}
    private_api = resource.get("distribution_scope") == "private_repository"
    if private_api:
        url = resource.get("github_asset_api_url")
        parsed = urllib.parse.urlparse(url or "")
        if parsed.scheme != "https" or parsed.netloc != "api.github.com":
            raise ValueError("Private resource requires a GitHub API asset URL")
        separator = "&" if parsed.query else "?"
        url += separator + "download=1"
        headers.update(Authorization="Bearer " + github_token(), Accept="application/octet-stream",
                       **{"X-GitHub-Api-Version": "2022-11-28"})
    else:
        if resource.get("publication_status") != "approved" or not resource.get("public_url"):
            raise RuntimeError(f"{resource['id']}: no approved download location is available")
        url = resource["public_url"]
        if urllib.parse.urlparse(url).scheme != "https":
            raise ValueError("Resource URL must use HTTPS")
    opener = urllib.request.build_opener(ScopedRedirect())
    expected = int(resource.get("bytes", 0))
    if not expected:
        with opener.open(urllib.request.Request(url, headers=headers), timeout=120) as source, destination.open("wb") as output:
            while block := source.read(1024 * 1024):
                output.write(block)
        return
    # Small byte ranges avoid losing an entire large resource when the server
    # connection ends early. GitHub storage supports ranges after redirecting.
    offset = destination.stat().st_size if destination.exists() else 0
    if offset >= expected:
        destination.unlink()
        offset = 0
    attempts_without_progress = 0
    next_notice = 0
    with destination.open("r+b" if destination.exists() else "w+b") as output:
        output.seek(offset)
        while offset < expected:
            end = min(offset + 8 * 1024 * 1024, expected) - 1
            request_url = url + ("&start=" + str(offset) if private_api else "")
            request_headers = {**headers, "Range": f"bytes={offset}-{end}"}
            before = offset
            try:
                with opener.open(urllib.request.Request(request_url, headers=request_headers), timeout=120) as source:
                    if source.status == 206:
                        content_range = source.headers.get("Content-Range", "")
                        if not content_range.startswith(f"bytes {offset}-") or not content_range.endswith(f"/{expected}"):
                            raise ValueError("Resource byte range does not match its manifest")
                        remaining = end - offset + 1
                    elif source.status == 200:
                        if offset:
                            output.seek(0)
                            output.truncate()
                            offset = 0
                        remaining = expected
                    else:
                        raise ValueError(f"Unexpected resource response: HTTP {source.status}")
                    while remaining:
                        block = source.read(min(1024 * 1024, remaining))
                        if not block:
                            break
                        output.write(block)
                        offset += len(block)
                        remaining -= len(block)
            except (urllib.error.URLError, OSError, TimeoutError):
                pass
            output.flush()
            if offset <= before:
                attempts_without_progress += 1
                if attempts_without_progress >= 5:
                    raise RuntimeError(f"{resource['id']}: download interrupted; rerun to resume the partial file")
                time.sleep(2)
            else:
                attempts_without_progress = 0
            progress = 100 * offset // expected
            if progress >= next_notice:
                print(f"Downloading {resource['id']}: {progress}%", flush=True)
                next_notice = min(100, progress + 20)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=root / "assets/data_manifest.json")
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--resource", action="append", help="Resource ID; repeat to select several")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    selected = args.resource
    unknown = set(selected or []) - {resource["id"] for resource in manifest["resources"]}
    if unknown:
        raise ValueError(f"Unknown resource IDs: {sorted(unknown)}")
    for resource in manifest["resources"]:
        if selected and resource["id"] not in selected:
            continue
        path = args.root / resource["path"]
        if not path.exists() and args.download:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".partial")
            download_resource(resource, temporary)
            if digest(temporary) != resource["sha256"]:
                temporary.unlink()
                raise ValueError(f"Downloaded checksum mismatch: {resource['id']}")
            temporary.replace(path)
        if not path.is_file():
            raise FileNotFoundError(f"{resource['id']}: {path}; supply the resource locally or configure an approved URL")
        if digest(path) != resource["sha256"]:
            raise ValueError(f"Checksum mismatch: {resource['id']}")
        print(f"Verified {resource['id']}: {path.name}", flush=True)
        if args.extract and resource.get("kind", "tar.gz") != "file":
            destination = args.root / resource["extract_to"]
            destination.mkdir(parents=True, exist_ok=True)
            with tarfile.open(path, "r:gz") as archive:
                safe_extract(archive, destination)
            print(f"Extracted {resource['id']} to {destination}", flush=True)


if __name__ == "__main__":
    main()
