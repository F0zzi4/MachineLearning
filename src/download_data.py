"""Download the AG News dataset CSV files into data/raw/."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import requests

from src.config import AG_NEWS_URLS, DATA_RAW_DIR


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, force: bool = False) -> None:
    if dest.exists() and not force:
        print(f"[SKIP] {dest.name} already exists ({dest.stat().st_size:,} bytes).")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[DOWNLOAD] {url} -> {dest}")
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()

    tmp_path = dest.with_suffix(dest.suffix + ".part")
    with tmp_path.open("wb") as f:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
    tmp_path.replace(dest)
    print(f"[DONE] {dest.name}: {dest.stat().st_size:,} bytes | sha256={sha256_file(dest)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download AG News train.csv and test.csv.")
    parser.add_argument("--force", action="store_true", help="Re-download even if files exist.")
    args = parser.parse_args()

    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    for split, (url, dest) in AG_NEWS_URLS.items():
        download_file(url, dest, force=args.force)

    print("Download complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
