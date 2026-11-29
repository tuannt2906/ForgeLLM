"""Dataset quality report: counts, rejection reasons, length statistics, versions."""

from __future__ import annotations

from array import array
from collections import Counter
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from forgellm import __version__


class LengthStats(BaseModel):
    count: int = 0
    mean: float | None = None
    std: float | None = None
    min: int | None = None
    max: int | None = None
    p50: float | None = None
    p90: float | None = None
    p95: float | None = None
    p99: float | None = None
    total: int = 0


class LengthAccumulator:
    """Memory-light (4 bytes/sample) accumulator for length percentiles and a histogram."""

    def __init__(self) -> None:
        self._v = array("I")

    def add(self, n: int) -> None:
        self._v.append(min(max(int(n), 0), 2**32 - 1))

    def __len__(self) -> int:
        return len(self._v)

    def stats(self) -> LengthStats:
        if not self._v:
            return LengthStats()
        a = np.frombuffer(self._v, dtype=np.uint32).astype(np.int64)
        p50, p90, p95, p99 = (float(x) for x in np.percentile(a, [50, 90, 95, 99]))
        return LengthStats(
            count=int(a.size),
            mean=round(float(a.mean()), 3),
            std=round(float(a.std()), 3),
            min=int(a.min()),
            max=int(a.max()),
            p50=p50,
            p90=p90,
            p95=p95,
            p99=p99,
            total=int(a.sum()),
        )

    def histogram(self, edges: list[int]) -> dict[str, int]:
        """Counts per ``(edges[i-1], edges[i]]`` bucket plus a ``>last`` bucket."""
        if not self._v:
            return {}
        a = np.frombuffer(self._v, dtype=np.uint32).astype(np.int64)
        out: dict[str, int] = {}
        lo = -1  # first bucket is [0, edges[0]]
        for e in edges:
            out[f"{max(lo, 0) if lo < 0 else lo + 1}-{e}"] = int(((a > lo) & (a <= e)).sum())
            lo = e
        out[f">{lo}"] = int((a > lo).sum())
        return out


def histogram_edges(max_len: int) -> list[int]:
    edges, e = [], 32
    while e < max_len:
        edges.append(e)
        e *= 2
    edges.append(max_len)
    return sorted(set(edges))


class SplitReport(BaseModel):
    name: str
    source: str | None = None
    total: int = 0
    valid: int = 0
    invalid: int = 0
    duplicates: int = 0
    leakage: int = 0
    encoded: int = 0
    encode_rejected: int = 0
    truncated: int = 0
    fully_masked: int = 0
    rejection_reasons: dict[str, int] = Field(default_factory=dict)
    unknown_fields: dict[str, int] = Field(default_factory=dict)
    char_length: LengthStats = Field(default_factory=LengthStats)
    token_length: LengthStats | None = None
    token_histogram: dict[str, int] = Field(default_factory=dict)
    estimated_size_bytes: int = 0
    estimated_tokens: int | None = None
    packed_sequences: int | None = None
    fingerprint: str | None = None


class DatasetSourceVersion(BaseModel):
    uri: str
    kind: str
    fingerprint: str
    size_bytes: int | None = None
    pinned: bool = True


class DatasetVersion(BaseModel):
    version: str
    fingerprint: str
    format: str
    created_at: str
    split_fingerprints: dict[str, str] = Field(default_factory=dict)
    split_counts: dict[str, int] = Field(default_factory=dict)
    sources: dict[str, DatasetSourceVersion] = Field(default_factory=dict)
    rules_hash: str
    tokenizer_fingerprint: str | None = None
    forgellm_version: str = __version__


class QualityReport(BaseModel):
    dataset_format: str
    splits: dict[str, SplitReport] = Field(default_factory=dict)
    tokenizer: str | None = None
    max_seq_length: int | None = None
    fingerprint: str | None = None
    version: str | None = None
    warnings: list[str] = Field(default_factory=list)
    leakage_policy: str | None = None
    cross_split_overlap: dict[str, int] = Field(default_factory=dict)

    # ---- aggregates
    @property
    def total_samples(self) -> int:
        return sum(s.total for s in self.splits.values())

    @property
    def valid_samples(self) -> int:
        return sum(s.valid for s in self.splits.values())

    @property
    def invalid_samples(self) -> int:
        return sum(s.invalid for s in self.splits.values())

    @property
    def duplicate_samples(self) -> int:
        return sum(s.duplicates for s in self.splits.values())

    def rejection_totals(self) -> dict[str, int]:
        c: Counter[str] = Counter()
        for s in self.splits.values():
            c.update(s.rejection_reasons)
        return dict(c)

    def summary(self) -> dict[str, Any]:
        return {
            "total_samples": self.total_samples,
            "valid_samples": self.valid_samples,
            "invalid_samples": self.invalid_samples,
            "duplicate_samples": self.duplicate_samples,
            "rejection_reasons": self.rejection_totals(),
            "fingerprint": self.fingerprint,
            "version": self.version,
        }
