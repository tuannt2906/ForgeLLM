"""Experiment tracking backends."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from forgellm.config.root import ForgeConfig
from forgellm.experiments.trackers.base import Tracker
from forgellm.experiments.trackers.local import LocalTracker
from forgellm.log import get_logger

log = get_logger("tracking")


class CompositeTracker(Tracker):
    """Fan-out to several trackers. A failing *mirror* backend never aborts training."""

    name = "composite"

    def __init__(self, primary: Tracker, mirrors: list[Tracker] | None = None) -> None:
        self.primary = primary
        self.mirrors = mirrors or []

    def _each(self, op: str, *args: Any, **kwargs: Any) -> Any:
        result = getattr(self.primary, op)(*args, **kwargs)
        for m in self.mirrors:
            try:
                getattr(m, op)(*args, **kwargs)
            except Exception as exc:
                log.warning("tracker backend failed", extra={"backend": m.name, "op": op, "error": str(exc)})
        return result

    def start_run(self, run_id: str, experiment_name: str, params: dict[str, Any], tags: dict[str, str]) -> dict[str, Any]:
        info = self.primary.start_run(run_id, experiment_name, params, tags)
        for m in self.mirrors:
            try:
                info[m.name] = m.start_run(run_id, experiment_name, params, tags)
            except Exception as exc:
                log.warning("tracker backend failed to start", extra={"backend": m.name, "error": str(exc)})
                info[m.name] = {"error": str(exc)}
        return info

    def log_params(self, params: dict[str, Any]) -> None:
        self._each("log_params", params)

    def log_metrics(self, metrics: dict[str, Any], step: int) -> None:
        self._each("log_metrics", metrics, step)

    def log_artifact(self, path: str | Path, artifact_path: str | None = None) -> None:
        self._each("log_artifact", path, artifact_path)

    def set_tags(self, tags: dict[str, str]) -> None:
        self._each("set_tags", tags)

    def end_run(self, status: str) -> None:
        self._each("end_run", status)


def build_tracker(cfg: ForgeConfig, run_dir: str | Path) -> CompositeTracker:
    """Local tracker is always the primary; MLflow (if configured) is a mirror."""
    mirrors: list[Tracker] = []
    if cfg.tracking.backend == "mlflow":
        from forgellm.experiments.trackers.mlflow_tracker import MLflowTracker

        mirrors.append(MLflowTracker(cfg.tracking, cfg.output.directory, cfg.experiment.name))
    return CompositeTracker(LocalTracker(run_dir), mirrors)


__all__ = ["CompositeTracker", "LocalTracker", "Tracker", "build_tracker"]
