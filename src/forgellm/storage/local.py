"""Local filesystem backend (atomic writes via temp file + ``os.replace``)."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO, ClassVar

from forgellm.errors import StorageError
from forgellm.storage.base import ObjectInfo, StorageBackend


class LocalStorageBackend(StorageBackend):
    scheme: ClassVar[str] = "file"
    supports_atomic_rename: ClassVar[bool] = True

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()

    # -- helpers
    def _abs(self, path: str) -> Path:
        p = (self.root / path).resolve() if path else self.root
        if p != self.root and self.root not in p.parents:
            raise StorageError(f"path '{path}' escapes storage root {self.root}")
        return p

    def _info(self, p: Path) -> ObjectInfo:
        st = p.stat()
        rel = p.relative_to(self.root).as_posix() if p != self.root else ""
        return ObjectInfo(path=rel, size=0 if p.is_dir() else st.st_size, modified=st.st_mtime, is_dir=p.is_dir())

    # -- interface
    def exists(self, path: str) -> bool:
        return self._abs(path).exists()

    def list(self, prefix: str = "", *, recursive: bool = True) -> Iterator[ObjectInfo]:
        base = self._abs(prefix)
        if not base.exists():
            return
        if base.is_file():
            yield self._info(base)
            return
        it = base.rglob("*") if recursive else base.iterdir()
        for p in sorted(it):
            if p.is_file() or not recursive:
                yield self._info(p)

    def open_read(self, path: str) -> BinaryIO:
        p = self._abs(path)
        try:
            return open(p, "rb")
        except OSError as exc:
            raise StorageError(f"cannot read {p}: {exc}") from exc

    def write(self, path: str, data: bytes | BinaryIO, *, overwrite: bool = True) -> ObjectInfo:
        p = self._abs(path)
        if p.exists() and not overwrite:
            raise StorageError(f"{p} already exists and overwrite=False")
        p.parent.mkdir(parents=True, exist_ok=True)
        stream = self._as_stream(data)
        fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=f".{p.name}.", suffix=".part")
        try:
            with os.fdopen(fd, "wb") as out:
                shutil.copyfileobj(stream, out, 1 << 20)
                out.flush()
                os.fsync(out.fileno())
            os.replace(tmp, p)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        return self._info(p)

    def copy(self, src: str, dst: str) -> ObjectInfo:
        s = self._abs(src)
        self._abs(dst)  # validates the destination stays inside the root
        if not s.is_file():
            raise StorageError(f"copy source not found: {s}")
        with open(s, "rb") as fh:
            return self.write(dst, fh)

    def delete(self, path: str, *, recursive: bool = False) -> None:
        p = self._abs(path)
        if not p.exists():
            return
        if p.is_dir():
            if not recursive:
                raise StorageError(f"{p} is a directory; pass recursive=True to delete it")
            shutil.rmtree(p)
        else:
            p.unlink()

    def get_metadata(self, path: str) -> ObjectInfo:
        p = self._abs(path)
        if not p.exists():
            raise StorageError(f"not found: {p}")
        return self._info(p)
