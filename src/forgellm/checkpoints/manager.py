"""Checkpoint registry: completion markers, best/last tracking, retention, resume discovery.

A checkpoint directory is only trusted once ``forgellm_checkpoint.json`` exists (written last,
atomically). Directories without it (crash mid-save) are reported and never used for resume.
Retention never deletes anything unless ``output.retention.keep_last`` is configured, and the
last and (optionally) best checkpoints are always protected.
"""

from __future__ import annotations

import builtins
import re
import shutil
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from forgellm.config.runtime import RetentionConfig
from forgellm.experiments.records import now_iso
from forgellm.log import get_logger
from forgellm.utils.io import read_json, write_json

log = get_logger("checkpoints")
MARKER = "forgellm_checkpoint.json"
BEST_FILE = "best_checkpoint.json"
_STEP_RE = re.compile(r"checkpoint-(\d+)$")


class CheckpointInfo(BaseModel):
    path: str
    step: int
    epoch: float | None = None
    created_at: str
    metrics: dict[str, float] = Field(default_factory=dict)
    config_hash: str | None = None
    run_id: str | None = None
    size_bytes: int = 0
    has_optimizer_state: bool = False
    resumable: bool = False  # trainer_state.json present => exact resume possible
    pinned: bool = False


def _dir_size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def step_of(path: Path) -> int | None:
    m = _STEP_RE.search(path.name)
    return int(m.group(1)) if m else None


class CheckpointManager:
    def __init__(self, directory: str | Path, retention: RetentionConfig, *, config_hash: str | None = None, run_id: str | None = None) -> None:
        self.dir = Path(directory)
        self.retention = retention
        self.config_hash = config_hash
        self.run_id = run_id

    # ----------------------------------------------------------------- registration
    def register(self, path: str | Path, *, step: int, epoch: float | None = None, metrics: dict[str, Any] | None = None) -> CheckpointInfo:
        p = Path(path)
        info = CheckpointInfo(
            path=str(p),
            step=step,
            epoch=epoch,
            created_at=now_iso(),
            metrics={k: float(v) for k, v in (metrics or {}).items() if isinstance(v, int | float) and not isinstance(v, bool)},
            config_hash=self.config_hash,
            run_id=self.run_id,
            size_bytes=_dir_size(p),
            has_optimizer_state=(p / "optimizer.pt").exists(),
            resumable=(p / "trainer_state.json").exists(),
        )
        write_json(p / MARKER, info.model_dump(mode="json"))  # written LAST => completion marker
        return info

    def set_best(self, path: str | Path | None) -> None:
        if path:
            write_json(self.dir / BEST_FILE, {"path": str(path), "updated_at": now_iso()})

    # ----------------------------------------------------------------- queries
    def list(self) -> list[CheckpointInfo]:
        out: list[CheckpointInfo] = []
        if not self.dir.exists():
            return out
        for d in self.dir.glob("checkpoint-*"):
            m = d / MARKER
            if d.is_dir() and m.exists():
                try:
                    info = CheckpointInfo.model_validate(read_json(m))
                    info.path = str(d)  # directory may have been moved
                    out.append(info)
                except Exception:
                    log.warning("unreadable checkpoint marker", extra={"path": str(m)})
        return sorted(out, key=lambda c: c.step)

    def incomplete(self) -> builtins.list[Path]:
        if not self.dir.exists():
            return []
        return sorted(d for d in self.dir.glob("checkpoint-*") if d.is_dir() and not (d / MARKER).exists())

    def latest(self) -> CheckpointInfo | None:
        items = self.list()
        return items[-1] if items else None

    def best(self) -> CheckpointInfo | None:
        f = self.dir / BEST_FILE
        if not f.exists():
            return None
        target = Path(read_json(f)["path"])
        for c in self.list():
            if Path(c.path).resolve() == target.resolve() or Path(c.path).name == target.name:
                return c
        return None

    def resumable(self) -> CheckpointInfo | None:
        for d in self.incomplete():
            log.warning("ignoring incomplete checkpoint (no completion marker)", extra={"path": str(d)})
        items = [c for c in self.list() if c.resumable]
        return items[-1] if items else None

    # ----------------------------------------------------------------- retention
    def apply_retention(self) -> builtins.list[Path]:
        keep_last = self.retention.keep_last
        if keep_last is None:
            return []  # explicit configuration is required before anything is deleted
        items = self.list()
        protected = {c.path for c in items[-keep_last:]}
        if self.retention.keep_best:
            b = self.best()
            if b is not None:
                protected.add(b.path)
        protected.update(c.path for c in items if c.pinned)
        deleted: list[Path] = []
        for c in items:
            if c.path not in protected:
                shutil.rmtree(c.path, ignore_errors=True)
                deleted.append(Path(c.path))
                log.info("retention policy removed checkpoint", extra={"path": c.path, "keep_last": keep_last})
        return deleted
