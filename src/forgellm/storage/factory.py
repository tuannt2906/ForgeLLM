"""URI -> backend resolution (``/path``, ``file://``, ``s3://``, ``hdfs://``)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import NamedTuple
from urllib.parse import unquote, urlparse

from forgellm.config.runtime import StorageConfig
from forgellm.errors import StorageError
from forgellm.storage.base import StorageBackend
from forgellm.storage.local import LocalStorageBackend
from forgellm.utils.hashing import sha256_text

_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")
REMOTE_SCHEMES = {"s3", "s3a", "hdfs"}


class Location(NamedTuple):
    backend: StorageBackend
    key: str
    uri: str


class ParsedURI(NamedTuple):
    scheme: str  # "" for local
    netloc: str
    path: str


def parse_uri(uri: str) -> ParsedURI:
    if _DRIVE_RE.match(uri) or "://" not in uri:
        return ParsedURI("", "", uri)
    u = urlparse(uri)
    path = unquote(u.path)
    if u.scheme == "file":
        if re.match(r"^/[A-Za-z]:/", path):  # file:///C:/x -> C:/x
            path = path[1:]
        return ParsedURI("", "", u.netloc + path if u.netloc and u.netloc != "localhost" else path)
    return ParsedURI(u.scheme.lower(), u.netloc, path)


def is_remote(uri: str) -> bool:
    return parse_uri(uri).scheme in REMOTE_SCHEMES


def _remote_backend(p: ParsedURI, cfg: StorageConfig | None) -> StorageBackend:
    cfg = cfg or StorageConfig()
    if p.scheme in {"s3", "s3a"}:
        from forgellm.storage.s3 import S3StorageBackend

        return S3StorageBackend(
            p.netloc,
            endpoint_url=cfg.endpoint_url,
            region=cfg.region,
            profile=cfg.profile,
            addressing_style=cfg.addressing_style,
            verify_ssl=cfg.verify_ssl,
        )
    if p.scheme == "hdfs":
        from forgellm.storage.hdfs import HDFSStorageBackend

        host, _, port = p.netloc.partition(":")
        return HDFSStorageBackend(host, int(port) if port else 8020)
    raise StorageError(f"unsupported storage scheme '{p.scheme}://' (supported: file, s3, hdfs)")


def locate_file(uri: str, cfg: StorageConfig | None = None) -> Location:
    """Backend + key for a single file."""
    p = parse_uri(uri)
    if p.scheme == "":
        path = Path(p.path).expanduser().resolve()
        return Location(LocalStorageBackend(path.parent), path.name, uri)
    return Location(_remote_backend(p, cfg), p.path.lstrip("/"), uri)


def locate_prefix(uri: str, cfg: StorageConfig | None = None) -> Location:
    """Backend + key prefix for a directory-like location."""
    p = parse_uri(uri)
    if p.scheme == "":
        return Location(LocalStorageBackend(Path(p.path).expanduser()), "", uri)
    return Location(_remote_backend(p, cfg), p.path.strip("/"), uri)


def materialize(uri: str, cfg: StorageConfig | None, cache_dir: str | Path) -> Path:
    """Return a local path for ``uri``; remote objects are downloaded once into ``cache_dir``."""
    p = parse_uri(uri)
    if p.scheme == "":
        path = Path(p.path).expanduser()
        if not path.exists():
            raise StorageError(f"file not found: {path}")
        return path
    loc = locate_file(uri, cfg)
    meta = loc.backend.get_metadata(loc.key)
    tag = sha256_text(f"{uri}|{meta.etag}|{meta.size}")[:16]
    dest = Path(cache_dir) / "remote" / tag / Path(loc.key).name
    if not dest.exists():
        loc.backend.download_file(loc.key, dest)
    return dest
