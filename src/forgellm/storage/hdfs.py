"""HDFS backend (optional integration) built on ``pyarrow.fs.HadoopFileSystem``.

Requires the Hadoop native client (libhdfs) and the usual Hadoop environment variables
(``HADOOP_HOME``, ``ARROW_LIBHDFS_DIR``, ``CLASSPATH``). Not needed to run the framework.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, BinaryIO, ClassVar

from forgellm.errors import StorageError
from forgellm.storage.base import ObjectInfo, StorageBackend
from forgellm.utils.imports import require


class HDFSStorageBackend(StorageBackend):
    scheme: ClassVar[str] = "hdfs"
    supports_atomic_rename: ClassVar[bool] = False  # treated like an object store for uniformity

    def __init__(self, host: str, port: int = 8020, *, base_path: str = "", user: str | None = None, fs: Any = None):
        self.base = "/" + base_path.strip("/") if base_path.strip("/") else ""
        if fs is not None:
            self._fs = fs
            self._pafs = require("pyarrow.fs", extra="hdfs", purpose="HDFS storage", package="pyarrow")
            return
        pafs = require("pyarrow.fs", extra="hdfs", purpose="HDFS storage", package="pyarrow")
        self._pafs = pafs
        try:
            self._fs = pafs.HadoopFileSystem(host, port, user=user)
        except Exception as exc:
            raise StorageError(
                f"cannot connect to HDFS {host}:{port}: {exc}. Check libhdfs / HADOOP_HOME / ARROW_LIBHDFS_DIR."
            ) from exc

    def _p(self, path: str) -> str:
        return f"{self.base}/{path.strip('/')}" if path.strip("/") else (self.base or "/")

    def _rel(self, p: str) -> str:
        return p[len(self.base) :].strip("/") if self.base and p.startswith(self.base) else p.strip("/")

    def _info(self, fi: Any) -> ObjectInfo:
        return ObjectInfo(
            path=self._rel(fi.path),
            size=int(fi.size or 0),
            modified=fi.mtime.timestamp() if fi.mtime else None,
            is_dir=fi.type == self._pafs.FileType.Directory,
        )

    def exists(self, path: str) -> bool:
        return bool(self._fs.get_file_info(self._p(path)).type != self._pafs.FileType.NotFound)

    def list(self, prefix: str = "", *, recursive: bool = True) -> Iterator[ObjectInfo]:
        sel = self._pafs.FileSelector(self._p(prefix), recursive=recursive, allow_not_found=True)
        for fi in self._fs.get_file_info(sel):
            if fi.type == self._pafs.FileType.File or not recursive:
                yield self._info(fi)

    def open_read(self, path: str) -> BinaryIO:
        try:
            return self._fs.open_input_stream(self._p(path))
        except Exception as exc:
            raise StorageError(f"HDFS read failed for {self._p(path)}: {exc}") from exc

    def write(self, path: str, data: bytes | BinaryIO, *, overwrite: bool = True) -> ObjectInfo:
        if not overwrite and self.exists(path):
            raise StorageError(f"hdfs:{self._p(path)} already exists and overwrite=False")
        stream = self._as_stream(data)
        try:
            self._fs.create_dir(self._p(path).rsplit("/", 1)[0] or "/", recursive=True)
            with self._fs.open_output_stream(self._p(path)) as out:
                while chunk := stream.read(1 << 20):
                    out.write(chunk)
        except Exception as exc:
            raise StorageError(f"HDFS write failed for {self._p(path)}: {exc}") from exc
        return self.get_metadata(path)

    def copy(self, src: str, dst: str) -> ObjectInfo:
        try:
            self._fs.create_dir(self._p(dst).rsplit("/", 1)[0] or "/", recursive=True)
            self._fs.copy_file(self._p(src), self._p(dst))
        except Exception as exc:
            raise StorageError(f"HDFS copy failed {src} -> {dst}: {exc}") from exc
        return self.get_metadata(dst)

    def delete(self, path: str, *, recursive: bool = False) -> None:
        info = self._fs.get_file_info(self._p(path))
        if info.type == self._pafs.FileType.NotFound:
            return
        if info.type == self._pafs.FileType.Directory:
            if not recursive:
                raise StorageError(f"{self._p(path)} is a directory; pass recursive=True")
            self._fs.delete_dir(self._p(path))
        else:
            self._fs.delete_file(self._p(path))

    def get_metadata(self, path: str) -> ObjectInfo:
        info = self._fs.get_file_info(self._p(path))
        if info.type == self._pafs.FileType.NotFound:
            raise StorageError(f"not found: hdfs:{self._p(path)}")
        return self._info(info)
