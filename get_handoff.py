"""Download the team rate-path handoff (capstone_mbs_path_handoff/, 573 MB unzipped) into the repository root.

The paths are published as a GitHub Release asset, not committed (see .gitignore). This script downloads the zip,
checks its SHA-256 and unzips it, so the team-model commands in the README find the folder where they expect it.

Run from the repository root:
    python get_handoff.py                 # download, verify, unzip
    python get_handoff.py --zip FILE      # use a zip you already have (still verified)
    python get_handoff.py --force         # replace an existing capstone_mbs_path_handoff/
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

URL = ("https://github.com/aryannj27/mbs-oas-capstone-2026/releases/download/"
       "handoff-v1/capstone_mbs_path_handoff.zip")
SHA256 = "20534dc095d714645c3be530ce5a2e318cf5a48ac7b2169fd6d40b91abbee29b"
FOLDER = "capstone_mbs_path_handoff"
N_FILES = 53
ROOT = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    def progress(blocks, block_size, total):
        if total > 0:
            done = min(blocks * block_size, total)
            print(f"\r  {done / 2**20:6.1f} / {total / 2**20:.1f} MiB", end="", flush=True)
    print(f"downloading {url}")
    urllib.request.urlretrieve(url, dest, progress)
    print()


def extract(zip_path: Path, dest: Path) -> None:
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        for n in names:                                   # refuse absolute paths and anything outside FOLDER/
            p = Path(n)
            if p.is_absolute() or ".." in p.parts or p.parts[0] != FOLDER:
                raise SystemExit(f"unexpected path in zip: {n}")
        z.extractall(dest)
    n_files = sum(1 for p in (dest / FOLDER).rglob("*") if p.is_file())
    if n_files != N_FILES:
        raise SystemExit(f"expected {N_FILES} files, found {n_files}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zip", type=Path, help="use a local copy of the zip instead of downloading")
    ap.add_argument("--dest", type=Path, default=ROOT, help="folder to unzip into (default: repository root)")
    ap.add_argument("--force", action="store_true", help=f"replace an existing {FOLDER}/")
    a = ap.parse_args()

    target = a.dest / FOLDER
    if target.exists() and not a.force:
        print(f"{target} already exists; use --force to replace it")
        return

    with tempfile.TemporaryDirectory() as tmp:
        zip_path = a.zip or Path(tmp) / f"{FOLDER}.zip"
        if a.zip is None:
            download(URL, zip_path)
        print("verifying SHA-256 ...")
        got = sha256(zip_path)
        if got != SHA256:
            sys.exit(f"checksum mismatch: expected {SHA256}, got {got}")
        if target.exists():
            shutil.rmtree(target)
        print(f"unzipping into {a.dest} ...")
        extract(zip_path, a.dest)
    print(f"done: {target} ({N_FILES} files)")


if __name__ == "__main__":
    main()
