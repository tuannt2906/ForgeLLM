"""S3-compatible backend (AWS S3, MinIO, ...). ``boto3`` is optional and imported lazily.

Credentials are never accepted here: boto3 resolves them from the environment / shared
config / instance role. Only non-secret settings (endpoint, region, profile name) are passed.
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from typing import Any, BinaryIO, ClassVar

from forgellm.errors import StorageError
from forgellm.storage.base import ObjectInfo, StorageBackend
from forgellm.utils.imports import require


class S3StorageBackend(StorageBackend):
    scheme: ClassVar[str] = "s3"
    supports_atomic_rename: ClassVar[bool] = False  # object stores have no rename

    def __init__(
        self,
        bucket: str,
        *,
        prefix: str = "",
        endpoint_url: str | None = None,
        region: str | None = None,
        profile: str | None = None,
        addressing_style: str = "auto",
        verify_ssl: bool = True,
        client: Any = None,
    ) -> None:
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        if client is not None:  # injected (tests)
            self._client = client
            return
        boto3 = require("boto3", extra="s3", purpose="S3 storage")
        botocore_cfg = require("botocore.config", extra="s3", purpose="S3 storage")
        session = boto3.session.Session(profile_name=profile) if profile else boto3.session.Session()
        self._client = session.client(
            "s3",
            endpoint_url=endpoint_url,
            region_name=region,
            verify=verify_ssl,
            config=botocore_cfg.Config(s3={"addressing_style": addressing_style}),
        )

    # -- helpers
    def _key(self, path: str) -> str:
        path = path.strip("/")
        return f"{self.prefix}/{path}".strip("/") if self.prefix else path

    def _rel(self, key: str) -> str:
        if self.prefix and key.startswith(self.prefix + "/"):
            return key[len(self.prefix) + 1 :]
        return key

    @staticmethod
    def _is_missing(exc: Exception) -> bool:
        resp = getattr(exc, "response", None) or {}
        code = str(resp.get("Error", {}).get("Code", ""))
        return code in {"404", "NoSuchKey", "NotFound"}

    def _wrap(self, op: str, path: str, exc: Exception) -> StorageError:
        return StorageError(f"S3 {op} failed for s3://{self.bucket}/{self._key(path)}: {exc}")

    # -- interface
    def exists(self, path: str) -> bool:
        try:
            self._client.head_object(Bucket=self.bucket, Key=self._key(path))
            return True
        except Exception as exc:
            if self._is_missing(exc):
                return False
            raise self._wrap("exists", path, exc) from exc

    def list(self, prefix: str = "", *, recursive: bool = True) -> Iterator[ObjectInfo]:
        key_prefix = self._key(prefix)
        if key_prefix and not key_prefix.endswith("/") and prefix.endswith("/"):
            key_prefix += "/"
        kwargs: dict[str, Any] = {"Bucket": self.bucket, "Prefix": key_prefix}
        if not recursive:
            kwargs["Delimiter"] = "/"
        try:
            paginator = self._client.get_paginator("list_objects_v2")
            for page in paginator.paginate(**kwargs):
                for obj in page.get("Contents", []):
                    yield ObjectInfo(
                        path=self._rel(obj["Key"]),
                        size=int(obj["Size"]),
                        modified=obj["LastModified"].timestamp() if obj.get("LastModified") else None,
                        etag=str(obj.get("ETag", "")).strip('"') or None,
                    )
                for cp in page.get("CommonPrefixes", []):
                    yield ObjectInfo(path=self._rel(cp["Prefix"]).rstrip("/"), is_dir=True)
        except Exception as exc:
            raise self._wrap("list", prefix, exc) from exc

    def open_read(self, path: str) -> BinaryIO:
        try:
            body = self._client.get_object(Bucket=self.bucket, Key=self._key(path))["Body"]
            return io.BufferedReader(_StreamAdapter(body))
        except Exception as exc:
            raise self._wrap("read", path, exc) from exc

    def write(self, path: str, data: bytes | BinaryIO, *, overwrite: bool = True) -> ObjectInfo:
        if not overwrite and self.exists(path):
            raise StorageError(f"s3://{self.bucket}/{self._key(path)} already exists and overwrite=False")
        try:
            if isinstance(data, bytes | bytearray):
                self._client.put_object(Bucket=self.bucket, Key=self._key(path), Body=bytes(data))
            else:
                self._client.upload_fileobj(data, self.bucket, self._key(path))
        except Exception as exc:
            raise self._wrap("write", path, exc) from exc
        return self.get_metadata(path)

    def copy(self, src: str, dst: str) -> ObjectInfo:
        try:
            self._client.copy(
                {"Bucket": self.bucket, "Key": self._key(src)}, self.bucket, self._key(dst)
            )
        except Exception as exc:
            raise self._wrap("copy", src, exc) from exc
        return self.get_metadata(dst)

    def delete(self, path: str, *, recursive: bool = False) -> None:
        try:
            if recursive:
                keys = [self._key(o.path) for o in self.list(path.rstrip("/") + "/")]
                for i in range(0, len(keys), 1000):
                    batch = [{"Key": k} for k in keys[i : i + 1000]]
                    self._client.delete_objects(Bucket=self.bucket, Delete={"Objects": batch})
            else:
                self._client.delete_object(Bucket=self.bucket, Key=self._key(path))
        except Exception as exc:
            raise self._wrap("delete", path, exc) from exc

    def get_metadata(self, path: str) -> ObjectInfo:
        try:
            h = self._client.head_object(Bucket=self.bucket, Key=self._key(path))
        except Exception as exc:
            if self._is_missing(exc):
                raise StorageError(f"not found: s3://{self.bucket}/{self._key(path)}") from exc
            raise self._wrap("metadata", path, exc) from exc
        return ObjectInfo(
            path=path.strip("/"),
            size=int(h.get("ContentLength", 0)),
            modified=h["LastModified"].timestamp() if h.get("LastModified") else None,
            etag=str(h.get("ETag", "")).strip('"') or None,
        )


class _StreamAdapter(io.RawIOBase):
    """Adapt a botocore StreamingBody to a readable raw stream."""

    def __init__(self, body: Any) -> None:
        self._body = body

    def readable(self) -> bool:
        return True

    def readinto(self, b: Any) -> int:
        chunk = self._body.read(len(b))
        n = len(chunk)
        b[:n] = chunk
        return n

    def close(self) -> None:
        try:
            self._body.close()
        finally:
            super().close()
