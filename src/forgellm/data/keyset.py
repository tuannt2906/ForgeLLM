"""Duplicate-key sets: in memory (fast) or on disk (SQLite, constant RAM for very large corpora)."""

from __future__ import annotations

import contextlib
import sqlite3
from pathlib import Path
from typing import Protocol

_SIGN = 1 << 63


class KeySet(Protocol):
    def add_new(self, key: int) -> bool:
        """Insert ``key``; return True if it was not present before."""

    def close(self) -> None: ...


class MemoryKeySet:
    def __init__(self) -> None:
        self._s: set[int] = set()

    def add_new(self, key: int) -> bool:
        if key in self._s:
            return False
        self._s.add(key)
        return True

    def close(self) -> None:
        self._s.clear()


class DiskKeySet:
    """64-bit keys in a SQLite table (``WITHOUT ROWID``); memory use does not grow with the corpus."""

    def __init__(self, path: str | Path, *, commit_every: int = 50_000) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self.path.unlink()
        self._db = sqlite3.connect(str(self.path), isolation_level=None)
        self._db.execute("PRAGMA journal_mode=OFF")
        self._db.execute("PRAGMA synchronous=OFF")
        self._db.execute("CREATE TABLE k (v INTEGER PRIMARY KEY) WITHOUT ROWID")
        self._db.execute("BEGIN")
        self._n = 0
        self._commit_every = commit_every

    def add_new(self, key: int) -> bool:
        cur = self._db.execute("INSERT OR IGNORE INTO k (v) VALUES (?)", (key - _SIGN,))  # unsigned -> signed 64-bit
        self._n += 1
        if self._n % self._commit_every == 0:
            self._db.execute("COMMIT")
            self._db.execute("BEGIN")
        return cur.rowcount == 1

    def close(self) -> None:
        with contextlib.suppress(sqlite3.Error):
            self._db.execute("COMMIT")
        self._db.close()
        with contextlib.suppress(OSError):
            self.path.unlink()


def make_keyset(backend: str, path: str | Path) -> KeySet:
    return DiskKeySet(path) if backend == "disk" else MemoryKeySet()
