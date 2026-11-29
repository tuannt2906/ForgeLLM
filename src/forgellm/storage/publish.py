"""Safe directory publication for backends without rename semantics.

Protocol: upload every file under ``prefix/`` first, then write ``_COMPLETE.json`` (manifest with
sizes and sha256) *last*. Readers must treat a prefix without the marker as incomplete/in-flight.
Re-publishing deletes the marker first so a half-overwritten prefix is never mistaken for complete.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from forgellm.errors import StorageError
from forgellm.storage.base import StorageBackend
from forgellm.utils.hashing import sha256_file

COMPLETE_MARKER = "_COMPLETE.json"


def _join(prefix: str, rel: str) -> str:
    prefix = prefix.strip("/")
    return f"{prefix}/{rel}" if prefix else rel


def build_manifest(local_dir: str | Path) -> list[dict[str, Any]]:
    root = Path(local_dir)
    files = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != COMPLETE_MARKER:
            files.append({"path": p.relative_to(root).as_posix(), "size": p.stat().st_size, "sha256": sha256_file(p)})
    return files


def is_complete(backend: StorageBackend, prefix: str) -> bool:
    return backend.exists(_join(prefix, COMPLETE_MARKER))


def read_manifest(backend: StorageBackend, prefix: str) -> dict[str, Any]:
    key = _join(prefix, COMPLETE_MARKER)
    if not backend.exists(key):
        raise StorageError(f"'{prefix}' has no {COMPLETE_MARKER}: upload is missing or incomplete")
    return json.loads(backend.read_text(key))


def publish_directory(
    backend: StorageBackend,
    local_dir: str | Path,
    prefix: str,
    *,
    metadata: dict[str, Any] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    root = Path(local_dir)
    if not root.is_dir():
        raise StorageError(f"cannot publish: {root} is not a directory")
    marker = _join(prefix, COMPLETE_MARKER)
    if backend.exists(marker):
        if not overwrite:
            raise StorageError(f"'{prefix}' is already published (overwrite=False)")
        backend.delete(marker)
    manifest_files = build_manifest(root)
    for f in manifest_files:
        backend.upload_file(root / f["path"], _join(prefix, f["path"]))
    manifest = {"files": manifest_files, "published_at": time.time(), "metadata": metadata or {}}
    backend.write_text(marker, json.dumps(manifest, indent=2))
    return manifest


def fetch_directory(backend: StorageBackend, prefix: str, local_dir: str | Path, *, verify: bool = True) -> Path:
    manifest = read_manifest(backend, prefix)
    dest = Path(local_dir)
    for f in manifest["files"]:
        target = backend.download_file(_join(prefix, f["path"]), dest / f["path"])
        if verify:
            if target.stat().st_size != f["size"] or sha256_file(target) != f["sha256"]:
                raise StorageError(f"checksum mismatch for {f['path']} while fetching '{prefix}'")
    return dest
