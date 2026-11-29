"""StorageBackend interface.

Paths handed to a backend are *keys* relative to the backend root, always POSIX-style.
Backends must NOT be assumed to support rename: use :mod:`forgellm.storage.publish`
(data first, completion marker last) for multi-file artifacts.
"""

from __future__ import annotations

import io
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO, ClassVar

from pydantic import BaseModel


class ObjectInfo(BaseModel):
    path: str
    size: int = 0
    modified: float | None = None
    etag: str | None = None
    is_dir: bool = False


class StorageBackend(ABC):
    scheme: ClassVar[str] = ""
    supports_atomic_rename: ClassVar[bool] = False

    @abstractmethod
    def exists(self, path: str) -> bool: ...

    @abstractmethod
    def list(self, prefix: str = "", *, recursive: bool = True) -> Iterator[ObjectInfo]: ...

    @abstractmethod
    def open_read(self, path: str) -> BinaryIO: ...

    @abstractmethod
    def write(self, path: str, data: bytes | BinaryIO, *, overwrite: bool = True) -> ObjectInfo: ...

    @abstractmethod
    def copy(self, src: str, dst: str) -> ObjectInfo: ...

    @abstractmethod
    def delete(self, path: str, *, recursive: bool = False) -> None: ...

    @abstractmethod
    def get_metadata(self, path: str) -> ObjectInfo: ...

    # ------------------------------------------------------------ derived helpers
    def read(self, path: str) -> bytes:
        with self.open_read(path) as fh:
            return fh.read()

    def read_text(self, path: str, encoding: str = "utf-8") -> str:
        return self.read(path).decode(encoding)

    def write_text(self, path: str, text: str, *, overwrite: bool = True) -> ObjectInfo:
        return self.write(path, text.encode("utf-8"), overwrite=overwrite)

    def upload_file(self, local: str | Path, remote: str, *, overwrite: bool = True) -> ObjectInfo:
        with open(local, "rb") as fh:
            return self.write(remote, fh, overwrite=overwrite)

    def download_file(self, remote: str, local: str | Path) -> Path:
        dest = Path(local)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        with self.open_read(remote) as src, open(tmp, "wb") as out:
            while chunk := src.read(1 << 20):
                out.write(chunk)
        tmp.replace(dest)
        return dest

    @staticmethod
    def _as_stream(data: bytes | BinaryIO) -> BinaryIO:
        return io.BytesIO(data) if isinstance(data, bytes | bytearray) else data
