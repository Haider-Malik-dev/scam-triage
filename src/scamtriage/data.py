"""Download and load the labelled smishing reports."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

from scamtriage.clean import clean, skeleton

RAW_URL = (
    "https://raw.githubusercontent.com/reportsmishing/Smishing-Dataset-IMC25/"
    "a6175560b57387199871e51fbef6bc523d2516b4/dataset/final_dataset_output.csv"
)
RAW_SHA256 = "1bbd1e9e82c3ea023112207b80da268a5c4a07d2353c2b0898360ab037fa9a64"

TYPES = [
    "banking",
    "delivery",
    "government",
    "hey mum/dad",
    "others",
    "spam",
    "telecom",
    "wrong number",
]
TACTICS = [
    "authority",
    "time/urgency",
    "distraction",
    "need and greed",
    "kindness",
    "herd",
    "dishonesty",
]


class DataError(ValueError):
    """The input is not a file this package can read, with a message that says why."""


def download(dest: Path, url: str = RAW_URL, sha256: str = RAW_SHA256) -> Path:
    """Fetch the dataset and refuse it if the checksum differs."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(".part")
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as out:
        while chunk := response.read(1 << 16):
            digest.update(chunk)
            out.write(chunk)
    if digest.hexdigest() != sha256:
        partial.unlink()
        raise DataError(f"checksum mismatch for {url}: got {digest.hexdigest()}")
    partial.replace(dest)
    return dest


def load(path: Path) -> pd.DataFrame:
    """English reports with a known type. Columns: text, clean, skeleton, type, tactics."""
    raw = pd.read_csv(
        path, dtype=str, keep_default_na=False, encoding="utf-8", encoding_errors="replace"
    )
    missing = {"text", "language", "scam_type", "lure_principles"} - set(raw.columns)
    if missing:
        raise DataError(f"missing columns: {', '.join(sorted(missing))}")
    rows = raw[(raw["language"] == "English") & raw["scam_type"].isin(TYPES)]
    frame = pd.DataFrame(
        {
            "text": rows["text"],
            "clean": rows["text"].map(clean),
            "skeleton": rows["text"].map(skeleton),
            "type": rows["scam_type"],
            "tactics": rows["lure_principles"].map(
                lambda cell: tuple(t for t in TACTICS if t in cell.split(","))
            ),
        }
    )
    # A report that is only a link or a number has no wording to learn from.
    return frame[frame["skeleton"].str.len() > 0].reset_index(drop=True)
