"""Ingestion: streaming readers for JSON, JSONL, CSV, Parquet and Hugging Face datasets.

Readers never raise on a bad *row*: they yield a :class:`RawItem` carrying ``error`` so the
pipeline can reject and report it. Whole-source problems (missing file, unreadable format)
raise :class:`DataError`.
"""

from __future__ import annotations

import csv
import json
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from forgellm.config.runtime import StorageConfig
from forgellm.errors import DataError
from forgellm.storage.factory import materialize, parse_uri
from forgellm.utils.hashing import sha256_file, sha256_text
from forgellm.utils.imports import require

JSON_WARN_BYTES = 512 * 1024 * 1024


@dataclass
class RawItem:
    source: str
    index: int  # 1-based position (line / row number)
    data: Any = None
    error: str | None = None


@dataclass
class SourceInfo:
    uri: str
    kind: str  # jsonl | json | csv | parquet | hf
    fingerprint: str  # sha256 of bytes, or a reference for hf datasets
    size_bytes: int | None = None
    pinned: bool = True


def is_hf_uri(uri: str) -> bool:
    return uri.startswith("hf://")


def _parse_hf(uri: str) -> tuple[str, str]:
    body = uri[len("hf://") :]
    name, _, split = body.partition(":")
    return name, split or "train"


def detect_file_format(path: str, declared: str = "auto") -> str:
    if declared != "auto":
        return declared
    suffixes = [s.lower() for s in Path(path).suffixes]
    for s in reversed(suffixes):
        if s in {".jsonl", ".ndjson"}:
            return "jsonl"
        if s == ".json":
            return "json"
        if s in {".csv", ".tsv"}:
            return "csv"
        if s in {".parquet", ".pq"}:
            return "parquet"
    raise DataError(f"cannot infer file format from '{path}'; set dataset.file_format explicitly")


def describe_source(
    uri: str,
    *,
    file_format: str,
    storage_cfg: StorageConfig | None,
    cache_dir: str | Path,
    hf_revision: str | None = None,
) -> SourceInfo:
    if is_hf_uri(uri):
        name, split = _parse_hf(uri)
        ref = f"hf:{name}@{hf_revision or 'UNPINNED'}:{split}"
        return SourceInfo(uri=uri, kind="hf", fingerprint=sha256_text(ref), pinned=hf_revision is not None)
    parsed = parse_uri(uri)
    if parsed.scheme == "" and not Path(parsed.path).expanduser().exists():
        raise DataError(f"dataset file not found: {parsed.path}")
    path = materialize(uri, storage_cfg, cache_dir)
    kind = detect_file_format(str(path), file_format)
    return SourceInfo(uri=uri, kind=kind, fingerprint=sha256_file(path), size_bytes=path.stat().st_size)


def _iter_jsonl(path: Path, source: str) -> Iterator[RawItem]:
    with open(path, "rb") as fh:
        for i, raw in enumerate(fh, start=1):
            if not raw.strip():
                continue  # blank lines are not records
            try:
                line = raw.decode("utf-8-sig" if i == 1 else "utf-8")
                yield RawItem(source, i, json.loads(line))
            except UnicodeDecodeError as exc:
                yield RawItem(source, i, error=f"invalid UTF-8: {exc}")
            except ValueError as exc:
                yield RawItem(source, i, error=f"invalid JSON: {exc}")


def _iter_json(path: Path, source: str) -> Iterator[RawItem]:
    if path.stat().st_size > JSON_WARN_BYTES:
        raise DataError(
            f"{path} is {path.stat().st_size / 1e9:.1f} GB: a single JSON document must be loaded entirely "
            "into memory. Convert it to JSONL (one object per line) for streaming."
        )
    try:
        with open(path, encoding="utf-8-sig") as fh:
            doc = json.load(fh)
    except (ValueError, UnicodeDecodeError) as exc:
        raise DataError(f"{path}: invalid JSON: {exc}") from exc
    if isinstance(doc, dict):
        lists = [v for v in doc.values() if isinstance(v, list)]
        if len(lists) != 1:
            raise DataError(f"{path}: expected a JSON array or an object with exactly one array value")
        doc = lists[0]
    if not isinstance(doc, list):
        raise DataError(f"{path}: expected a JSON array of records")
    for i, row in enumerate(doc, start=1):
        yield RawItem(source, i, row)


def _iter_csv(path: Path, source: str) -> Iterator[RawItem]:
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    with open(path, encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh, delimiter=delimiter)
        try:
            for i, row in enumerate(reader, start=2):  # header is line 1
                if None in row:
                    yield RawItem(source, i, error="row has more cells than header columns")
                else:
                    yield RawItem(source, i, dict(row))
        except csv.Error as exc:
            yield RawItem(source, reader.line_num, error=f"csv error: {exc}")


def _iter_parquet(path: Path, source: str, batch_size: int) -> Iterator[RawItem]:
    pq = require("pyarrow.parquet", extra="data", purpose="Parquet reading", package="pyarrow")
    try:
        pf = pq.ParquetFile(path)
    except Exception as exc:
        raise DataError(f"{path}: cannot open Parquet file: {exc}") from exc
    i = 0
    for batch in pf.iter_batches(batch_size=batch_size):
        for row in batch.to_pylist():
            i += 1
            yield RawItem(source, i, row)


def _iter_hf(uri: str, revision: str | None, config_name: str | None) -> Iterator[RawItem]:
    ds_mod = require("datasets", extra="data", purpose="Hugging Face dataset loading")
    name, split = _parse_hf(uri)
    try:
        ds = ds_mod.load_dataset(name, config_name, split=split, revision=revision, streaming=True)
    except Exception as exc:
        raise DataError(f"cannot load Hugging Face dataset '{name}' (split '{split}'): {exc}") from exc
    for i, row in enumerate(ds, start=1):
        yield RawItem(uri, i, dict(row))


def iter_raw(
    uri: str,
    *,
    file_format: str = "auto",
    storage_cfg: StorageConfig | None = None,
    cache_dir: str | Path = ".forgellm_cache/data",
    hf_revision: str | None = None,
    hf_config_name: str | None = None,
    chunk_size: int = 5000,
    max_samples: int | None = None,
) -> Iterator[RawItem]:
    """Stream raw rows of ``uri`` lazily (constant memory for jsonl/csv/parquet/hf)."""
    parsed = parse_uri(uri)
    if is_hf_uri(uri):
        it: Iterator[RawItem] = _iter_hf(uri, hf_revision, hf_config_name)
    else:
        if parsed.scheme == "" and not Path(parsed.path).expanduser().exists():
            raise DataError(f"dataset file not found: {parsed.path}")
        path = materialize(uri, storage_cfg, cache_dir)
        kind = detect_file_format(str(path), file_format)
        if kind == "jsonl":
            it = _iter_jsonl(path, uri)
        elif kind == "json":
            it = _iter_json(path, uri)
        elif kind == "csv":
            it = _iter_csv(path, uri)
        elif kind == "parquet":
            it = _iter_parquet(path, uri, chunk_size)
        else:
            raise DataError(f"unsupported file format '{kind}'")
    n = 0
    for item in it:
        yield item
        n += 1
        if max_samples is not None and n >= max_samples:
            return
