"""Evaluation datasets: built from the prepared validation/test splits or external files, with
fingerprints and a train/eval leakage check (evaluation data never influences training)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from forgellm.config.root import ForgeConfig
from forgellm.config.runtime import EvalDatasetConfig
from forgellm.data.formats import RecordProcessor, leakage_key
from forgellm.data.pipeline import PreparedData
from forgellm.data.readers import iter_raw
from forgellm.errors import DataError
from forgellm.log import get_logger
from forgellm.utils.hashing import canonical_json

log = get_logger("evaluation.sets")


def default_metrics(fmt: str) -> list[str]:
    return ["accuracy", "accuracy_norm"] if fmt == "multiple_choice" else ["loss", "perplexity"]


@dataclass
class EvalSet:
    name: str
    role: str  # validation | test | external
    format: str
    records: list[dict[str, Any]]
    fingerprint: str
    source: str | None = None
    metrics: list[str] = field(default_factory=lambda: ["loss", "perplexity"])
    overlap_with_train: int = 0
    removed_for_leakage: int = 0
    rejected_rows: int = 0

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "format": self.format,
            "n_records": len(self.records),
            "fingerprint": self.fingerprint,
            "source": self.source,
            "overlap_with_train": self.overlap_with_train,
            "removed_for_leakage": self.removed_for_leakage,
            "rejected_rows": self.rejected_rows,
        }


def _fingerprint(records: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for r in records:
        h.update(canonical_json(r).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _read_canonical(path: Path, limit: int | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            out.append(json.loads(line))
            if limit is not None and len(out) >= limit:
                break
    return out


def build_eval_sets(cfg: ForgeConfig, prepared: PreparedData, *, limit: int | None = None) -> list[EvalSet]:
    """Prepared validation/test splits (``evaluation.use_splits``) plus ``evaluation.datasets``."""
    ev = cfg.evaluation
    limit = limit or ev.max_eval_samples
    train_hashes = prepared.hashes("train")
    sets: list[EvalSet] = []

    for split in ev.use_splits:
        path = prepared.canonical(split)
        if path is None or not path.exists():
            continue
        recs = _read_canonical(path, limit)
        if not recs:
            continue
        overlap = sum(1 for r in recs if leakage_key(r) in train_hashes)
        sets.append(
            EvalSet(
                name=split, role=split, format=cfg.dataset.format, records=recs,
                fingerprint=_fingerprint(recs), source=str(path), overlap_with_train=overlap,
            )
        )

    for dcfg in ev.datasets:
        sets.append(_external_set(cfg, dcfg, train_hashes, limit))

    for s in sets:
        if s.overlap_with_train:
            msg = f"evaluation set '{s.name}' overlaps training data in {s.overlap_with_train} record(s)"
            if cfg.dataset.quality.leakage_policy == "error":
                raise DataError(msg + " (quality.leakage_policy: error). Evaluation on training data would be misleading.")
            log.warning(msg, extra={"policy": cfg.dataset.quality.leakage_policy})
    return sets


def _external_set(cfg: ForgeConfig, dcfg: EvalDatasetConfig, train_hashes: set[int], limit: int | None) -> EvalSet:
    fmt = dcfg.format or cfg.dataset.format
    proc = RecordProcessor(fmt, cfg.dataset.quality, cfg.dataset.column_mapping)
    recs: list[dict[str, Any]] = []
    rejected = 0
    for item in iter_raw(dcfg.path, storage_cfg=cfg.storage, cache_dir=cfg.dataset.cache_dir, max_samples=dcfg.max_samples or limit):
        if item.error:
            rejected += 1
            continue
        res = proc.process(item.data)
        if res.record is None:
            rejected += 1
            continue
        recs.append(res.record)
    if rejected:
        log.warning("external evaluation rows were rejected", extra={"dataset": dcfg.name, "rejected": rejected})
    if not recs:
        raise DataError(f"evaluation dataset '{dcfg.name}' ({dcfg.path}) has no valid records")
    overlap = [r for r in recs if leakage_key(r) in train_hashes]
    removed = 0
    if overlap and cfg.dataset.quality.leakage_policy == "remove_from_train":
        # for external sets this means: exclude the overlapping evaluation items (and say so)
        keep = [r for r in recs if leakage_key(r) not in train_hashes]
        removed = len(recs) - len(keep)
        recs = keep
        overlap = []
    return EvalSet(
        name=dcfg.name, role="external", format=fmt, records=recs, fingerprint=_fingerprint(recs),
        source=dcfg.path, metrics=list(dcfg.metrics) if dcfg.metrics else default_metrics(fmt), overlap_with_train=len(overlap),
        removed_for_leakage=removed, rejected_rows=rejected,
    )
