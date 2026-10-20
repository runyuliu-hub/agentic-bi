#!/usr/bin/env python3
"""Download official BIRD assets without committing them to Git."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

MINI_DEV_JSON = (
    "https://huggingface.co/datasets/birdsql/bird_mini_dev/resolve/main/"
    "data/mini_dev_sqlite-00000-of-00001.json?download=true"
)
MINI_DEV_DRIVE_ID = "13VLWIwpw5E3d5DUkMvzw7hvHE67a4XkG"
TRAIN_DATABASES_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_extract(archive: Path, destination: Path) -> None:
    destination = destination.resolve()
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.infolist():
            target = (destination / member.filename).resolve()
            if destination not in target.parents and target != destination:
                raise ValueError(f"Unsafe ZIP member: {member.filename}")
        zipped.extractall(destination)


def download_url(url: str, target: Path) -> None:
    if target.exists():
        print(f"Using existing {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    print(f"Downloading {target.name} ...")
    with urllib.request.urlopen(url) as response, partial.open("wb") as output:
        shutil.copyfileobj(response, output)
    partial.replace(target)


def download_mini_dev(raw: Path, archive_override: Path | None) -> None:
    download_url(MINI_DEV_JSON, raw / "mini_dev_questions.json")
    archive = raw / "mini_dev_complete.zip"
    if archive_override:
        archive.parent.mkdir(parents=True, exist_ok=True)
        if archive_override.resolve() != archive.resolve():
            shutil.copy2(archive_override, archive)
    elif not archive.exists():
        import gdown

        print("Downloading the official Mini-Dev database package ...")
        result = gdown.download(id=MINI_DEV_DRIVE_ID, output=str(archive), quiet=False)
        if not result:
            raise RuntimeError("Google Drive download failed")
    extracted = raw / "mini_dev_complete"
    if not extracted.exists():
        extracted.mkdir(parents=True)
        safe_extract(archive, extracted)


def download_train_metadata(raw: Path) -> None:
    from huggingface_hub import snapshot_download

    print("Downloading filtered training metadata (not the large database archive) ...")
    snapshot_download(
        repo_id="birdsql/bird23-train-filtered",
        repo_type="dataset",
        local_dir=raw / "train_metadata",
        allow_patterns=["*.json", "*.jsonl", "*.parquet", "README.md"],
    )


def download_train_databases(raw: Path) -> None:
    archive = raw / "train_databases.zip"
    extracted = raw / "train_databases"
    print("Downloading the complete BIRD training database archive. This is a large download.")
    download_url(TRAIN_DATABASES_URL, archive)
    if not extracted.exists():
        extracted.mkdir(parents=True)
        safe_extract(archive, extracted)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mini-dev", action="store_true", help="download 500-example Mini-Dev")
    parser.add_argument("--train-metadata", action="store_true", help="download filtered train metadata")
    parser.add_argument(
        "--train-databases",
        action="store_true",
        help="download and extract the large official training database archive",
    )
    parser.add_argument("--archive", type=Path, help="reuse an existing Mini-Dev ZIP")
    parser.add_argument("--root", type=Path, default=Path("data/bird/raw"))
    args = parser.parse_args()
    if not args.mini_dev and not args.train_metadata and not args.train_databases:
        args.mini_dev = True
    raw = args.root.resolve()
    raw.mkdir(parents=True, exist_ok=True)
    if args.mini_dev:
        download_mini_dev(raw, args.archive)
    if args.train_metadata:
        download_train_metadata(raw)
    if args.train_databases:
        download_train_databases(raw)
    files = {str(p.relative_to(raw)): sha256(p) for p in raw.rglob("*") if p.is_file()}
    (raw / "download_manifest.json").write_text(
        json.dumps({"sha256": files}, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Download complete: {raw}")


if __name__ == "__main__":
    main()

