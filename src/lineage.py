"""Identifiers that tie a model to the data and to the code that built it."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import yaml

RAW_NAME = "News_Category_Dataset_v3.json"


def dvc_pointer(root: Path) -> Path:
    return root / "data" / "raw" / f"{RAW_NAME}.dvc"


def dvc_md5(root: Path) -> str:
    """The data version: the md5 that DVC recorded in the committed pointer file."""
    doc = yaml.safe_load(dvc_pointer(root).read_text())
    return doc["outs"][0]["md5"]


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def git_commit(root: Path) -> str:
    return git(root, "rev-parse", "HEAD")


def git_dirty(root: Path) -> bool:
    """True when tracked files differ from the commit, so the commit would not describe the code."""
    return bool(git(root, "status", "--porcelain", "--untracked-files=no"))


def verify_data(root: Path) -> tuple[bool, str, str]:
    """Does the file on disk match the version recorded in git?"""
    expected = dvc_md5(root)
    actual = file_md5(root / "data" / "raw" / RAW_NAME)
    return expected == actual, expected, actual


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parents[1]
    if sys.argv[1:] == ["verify"]:
        ok, expected, actual = verify_data(repo_root)
        print(f"expected (data/raw/{RAW_NAME}.dvc): {expected}")
        print(f"actual   (file on disk):            {actual}")
        print("OK: the data on disk is the recorded version" if ok else "MISMATCH")
        sys.exit(0 if ok else 1)
    print("usage: python src/lineage.py verify")
    sys.exit(2)
