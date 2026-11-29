"""RunRecord (everything needed to understand and reproduce a run) and the RunStore locator."""

from __future__ import annotations

import os
import re
import secrets
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from forgellm import __version__
from forgellm.errors import ConfigError, RunExistsError, RunNotFoundError
from forgellm.utils.io import read_json, write_json

RunStatus = Literal["created", "running", "completed", "failed", "interrupted"]
RUNS_DIR_ENV = "FORGELLM_RUNS_DIR"
DEFAULT_RUNS_DIR = "runs"


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def resolve_runs_dir(explicit: str | Path | None = None) -> Path:
    """Run registry location: ``--runs-dir`` > ``$FORGELLM_RUNS_DIR`` > ``./runs`` (always printed by the CLI)."""
    if explicit:
        return Path(explicit).expanduser().resolve()
    env = os.environ.get(RUNS_DIR_ENV)
    return Path(env).expanduser().resolve() if env else Path(DEFAULT_RUNS_DIR).resolve()


RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,119}$")


def validate_run_id(run_id: str) -> str:
    """Run IDs become directory and object-key names: allow only a safe, bounded character set."""
    if not RUN_ID_RE.match(run_id) or ".." in run_id:
        raise ConfigError(
            f"invalid run id {run_id!r}: use 1-120 characters from [A-Za-z0-9_.-], starting with a letter or digit "
            "(no path separators, spaces or '..')"
        )
    return run_id


def new_run_id(experiment_name: str) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return f"{experiment_name}-{stamp}-{secrets.token_hex(3)}"


class RunRecord(BaseModel):
    run_id: str
    experiment_name: str
    status: RunStatus = "created"
    kind: Literal["train", "benchmark"] = "train"
    forgellm_version: str = __version__

    # --- identity / reproducibility
    model_id: str | None = None
    model_revision: str | None = None
    model_family: str | None = None
    tokenizer_fingerprint: str | None = None
    dataset_fingerprint: str | None = None
    dataset_version: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    config_hash: str | None = None
    seed: int | None = None
    git_commit: str | None = None
    git_dirty: bool | None = None

    # --- hardware / software
    hardware_profile: str | None = None
    resolved_hardware: dict[str, Any] = Field(default_factory=dict)
    gpu_info: list[dict[str, Any]] = Field(default_factory=list)
    software_versions: dict[str, str | None] = Field(default_factory=dict)

    # --- timing
    start_time: str | None = None
    end_time: str | None = None
    duration_s: float | None = None

    # --- progress / results
    global_step: int = 0
    epoch: float | None = None
    train_loss: float | None = None
    eval_loss: float | None = None
    best_eval_loss: float | None = None
    eval_metrics: dict[str, Any] = Field(default_factory=dict)
    last_metrics: dict[str, float] = Field(default_factory=dict)

    # --- paths
    run_dir: str = ""
    checkpoint_paths: list[str] = Field(default_factory=list)
    best_checkpoint: str | None = None
    last_checkpoint: str | None = None
    artifact_paths: dict[str, list[str]] = Field(default_factory=dict)
    evaluation_report: str | None = None
    data_report: str | None = None
    remote_uri: str | None = None

    # --- lifecycle
    resume_count: int = 0
    failure: dict[str, Any] | None = None
    tags: dict[str, str] = Field(default_factory=dict)
    tracking: dict[str, Any] = Field(default_factory=dict)
    events: list[dict[str, str]] = Field(default_factory=list)

    def event(self, kind: str, message: str = "") -> None:
        self.events.append({"ts": now_iso(), "type": kind, "message": message})


class RunStore:
    """Creates, finds and updates runs.

    The registry directory holds one pointer file per run (``<run_id>.json``) so a run can be found
    from its ID alone, without the config that created it. Run directories themselves live at
    ``output.directory/<run_id>`` and contain the canonical ``run.json``.
    """

    def __init__(self, runs_dir: str | Path | None = None, *, read_only: bool = False) -> None:
        self.registry = resolve_runs_dir(runs_dir)
        self.read_only = read_only  # non-main ranks in distributed runs never write run state

    # ----------------------------------------------------------------- locating
    def _pointer(self, run_id: str) -> Path:
        return self.registry / f"{run_id}.json"

    def locate(self, run_id_or_path: str) -> Path:
        p = Path(run_id_or_path)
        if p.is_dir() and (p / "run.json").exists():
            return p.resolve()
        ptr = self._pointer(run_id_or_path)
        if ptr.exists():
            run_dir = Path(read_json(ptr)["run_dir"])
            if (run_dir / "run.json").exists():
                return run_dir
            raise RunNotFoundError(
                f"run '{run_id_or_path}' is registered in {self.registry} but its directory is missing: {run_dir}"
            )
        known = sorted(x.stem for x in self.registry.glob("*.json"))[-5:] if self.registry.exists() else []
        raise RunNotFoundError(
            f"run '{run_id_or_path}' not found in run registry {self.registry}"
            + (f" (recent runs: {known})" if known else " (registry is empty or missing)")
            + ". Use --runs-dir or $FORGELLM_RUNS_DIR to point at the registry used for training."
        )

    # ----------------------------------------------------------------- lifecycle
    def create(self, record: RunRecord, run_dir: Path) -> Path:
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise RunExistsError(
                f"run directory already exists: {run_dir} (run id '{record.run_id}'). Runs are never overwritten: "
                "choose another --run-id, or use `finetune resume` to continue it."
            ) from exc
        record.run_dir = str(run_dir.resolve())
        self.save(record)
        self.registry.mkdir(parents=True, exist_ok=True)
        write_json(
            self._pointer(record.run_id),
            {"run_id": record.run_id, "run_dir": record.run_dir, "experiment": record.experiment_name, "created": now_iso()},
        )
        return run_dir

    def attach(self, run_id: str, *, wait_s: float = 0.0) -> Path:
        """Locate an existing run, optionally waiting for rank 0 to create it (multi-process)."""
        deadline = time.monotonic() + wait_s
        while True:
            try:
                return self.locate(run_id)
            except RunNotFoundError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.5)

    def save(self, record: RunRecord) -> None:
        if self.read_only:
            return
        write_json(Path(record.run_dir) / "run.json", record.model_dump(mode="json"))

    def load(self, run_id_or_path: str) -> RunRecord:
        return RunRecord.model_validate(read_json(self.locate(run_id_or_path) / "run.json"))

    def update(self, record: RunRecord, **fields: Any) -> RunRecord:
        for k, v in fields.items():
            setattr(record, k, v)
        self.save(record)
        return record

    def list_runs(self) -> list[RunRecord]:
        runs: list[RunRecord] = []
        if not self.registry.exists():
            return runs
        for ptr in sorted(self.registry.glob("*.json")):
            try:
                runs.append(self.load(ptr.stem))
            except Exception:
                continue
        runs.sort(key=lambda r: r.start_time or "")
        return runs
