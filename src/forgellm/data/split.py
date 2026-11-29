"""Deterministic hash-based splitting and persisted key-hash sets (for leakage checks)."""

from __future__ import annotations

import sys
from array import array
from pathlib import Path

from forgellm.utils.hashing import unit_interval


def assign_split(key_text: str, seed: int, validation_fraction: float, test_fraction: float) -> str:
    """Map a record to ``train|validation|test`` by hashing its content.

    Identical content always lands in the same split, independent of record order, so duplicates can
    never straddle train and validation/test.
    """
    u = unit_interval(key_text, salt=f"split:{seed}")
    if u < test_fraction:
        return "test"
    if u < test_fraction + validation_fraction:
        return "validation"
    return "train"


def save_hashes(path: str | Path, keys: array) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = array("Q", keys)
    if sys.byteorder == "big":
        arr.byteswap()
    with open(p, "wb") as fh:
        arr.tofile(fh)


def load_hashes(path: str | Path) -> set[int]:
    p = Path(path)
    if not p.exists():
        return set()
    arr = array("Q")
    with open(p, "rb") as fh:
        arr.frombytes(fh.read())
    if sys.byteorder == "big":
        arr.byteswap()
    return set(arr)
