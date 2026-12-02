"""Hashing and text normalization utilities for BidGuard."""

from __future__ import annotations

import hashlib
import re
import string
from pathlib import Path

_PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)
_WHITESPACE_RE = re.compile(r"\s+")


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of a bytes buffer."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of a file on disk."""
    file_path = Path(path)
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def normalized_text_hash(text: str) -> str:
    """Return a SHA-256 hash of lowercased, punctuation-stripped, whitespace-collapsed text.

    Used for boilerplate and near-duplicate clause deduplication.
    """
    cleaned = text.lower().translate(_PUNCTUATION_TABLE)
    collapsed = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return hashlib.sha256(collapsed.encode("utf-8")).hexdigest()
