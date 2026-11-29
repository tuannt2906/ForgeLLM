"""Local tracker: always on, writes ``metrics.jsonl`` into the run directory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from forgellm.experiments.records import now_iso
from forgellm.experiments.trackers.base import Tracker, numeric_metrics
from forgellm.utils.io import append_jsonl


class LocalTracker(Tracker):
    name = "local"

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)
        self.metrics_path = self.run_dir / "metrics.jsonl"

    def start_run(self, run_id: str, experiment_name: str, params: dict[str, Any], tags: dict[str, str]) -> dict[str, Any]:
        return {"local_metrics": str(self.metrics_path)}

    def log_params(self, params: dict[str, Any]) -> None:  # params live in run.json
        return None

    def log_metrics(self, metrics: dict[str, Any], step: int) -> None:
        clean = numeric_metrics(metrics)
        if clean:
            append_jsonl(self.metrics_path, {"ts": now_iso(), "step": step, **clean})

    def log_artifact(self, path: str | Path, artifact_path: str | None = None) -> None:
        return None

    def set_tags(self, tags: dict[str, str]) -> None:
        return None

    def end_run(self, status: str) -> None:
        return None
