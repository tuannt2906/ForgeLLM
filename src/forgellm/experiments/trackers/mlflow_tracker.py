"""MLflow backend (optional). Uses ``MlflowClient`` so there is no global active-run state."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from forgellm.config.runtime import TrackingConfig
from forgellm.errors import ForgeError
from forgellm.experiments.trackers.base import Tracker, flatten, is_finite, numeric_metrics
from forgellm.log import get_logger
from forgellm.utils.imports import module_available, require

log = get_logger("tracking.mlflow")
MAX_PARAM_LEN = 500
_BATCH = 90  # MLflow allows at most 100 params per log_batch call


def resolve_tracking_uri(cfg: TrackingConfig, output_dir: str | Path) -> str:
    """Explicit URI > $MLFLOW_TRACKING_URI > SQLite file in the output dir > (maintenance-mode) file store.

    MLflow >= 3 refuses the plain file store unless ``MLFLOW_ALLOW_FILE_STORE=true``; we only opt in for
    the *default* local fallback (no SQLAlchemy available) and say so. Prefer a server or SQLite.
    """
    if cfg.tracking_uri:
        return cfg.tracking_uri
    env = os.environ.get("MLFLOW_TRACKING_URI")
    if env:
        return env
    base = Path(output_dir).resolve()
    if module_available("sqlalchemy"):
        return f"sqlite:///{(base / 'mlflow.db').as_posix()}"
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    log.warning(
        "MLflow file store is in maintenance mode and SQLAlchemy is not installed; using it as the local default. "
        "Install the full 'mlflow' package (SQLite backend) or set tracking.tracking_uri to a server."
    )
    return (base / "mlruns").as_uri()


class MLflowTracker(Tracker):
    name = "mlflow"

    def __init__(self, cfg: TrackingConfig, output_dir: str | Path, default_experiment: str) -> None:
        mlflow = require("mlflow", extra="tracking", purpose="MLflow tracking", package="mlflow")
        self._mlflow = mlflow
        self.uri = resolve_tracking_uri(cfg, output_dir)
        self.experiment_name = cfg.experiment_name or default_experiment
        self.log_artifacts = cfg.log_artifacts
        try:
            self.client = mlflow.MlflowClient(tracking_uri=self.uri)
        except Exception as exc:
            raise ForgeError(f"cannot initialise MLflow client for {self.uri}: {exc}") from exc
        self.run_id: str | None = None

    def start_run(self, run_id: str, experiment_name: str, params: dict[str, Any], tags: dict[str, str]) -> dict[str, Any]:
        try:
            exp = self.client.get_experiment_by_name(self.experiment_name)
            exp_id = exp.experiment_id if exp is not None else self.client.create_experiment(self.experiment_name)
            run = self.client.create_run(exp_id, tags={**tags, "mlflow.runName": run_id, "forgellm.run_id": run_id})
        except Exception as exc:
            raise ForgeError(f"MLflow start_run failed at {self.uri}: {exc}") from exc
        self.run_id = run.info.run_id
        self.log_params(params)
        log.info("MLflow tracking enabled", extra={"uri": self.uri, "experiment": self.experiment_name, "mlflow_run_id": self.run_id})
        return {"backend": "mlflow", "uri": self.uri, "experiment": self.experiment_name, "mlflow_run_id": self.run_id}

    def log_params(self, params: dict[str, Any]) -> None:
        if self.run_id is None:
            return
        Param = self._mlflow.entities.Param
        items = [Param(k[:250], v[:MAX_PARAM_LEN]) for k, v in flatten(params).items()]
        for i in range(0, len(items), _BATCH):
            self.client.log_batch(self.run_id, params=items[i : i + _BATCH])

    def log_metrics(self, metrics: dict[str, Any], step: int) -> None:
        if self.run_id is None:
            return
        Metric = self._mlflow.entities.Metric
        ts = int(time.time() * 1000)
        ms = [Metric(k, v, ts, step) for k, v in numeric_metrics(metrics).items() if is_finite(v)]
        for i in range(0, len(ms), 900):
            self.client.log_batch(self.run_id, metrics=ms[i : i + 900])

    def log_artifact(self, path: str | Path, artifact_path: str | None = None) -> None:
        if self.run_id is None or not self.log_artifacts:
            return
        p = Path(path)
        if p.is_dir():
            self.client.log_artifacts(self.run_id, str(p), artifact_path)
        elif p.exists():
            self.client.log_artifact(self.run_id, str(p), artifact_path)

    def set_tags(self, tags: dict[str, str]) -> None:
        if self.run_id is None:
            return
        for k, v in tags.items():
            self.client.set_tag(self.run_id, k, v)

    def end_run(self, status: str) -> None:
        if self.run_id is None:
            return
        mapped = {"completed": "FINISHED", "failed": "FAILED", "interrupted": "KILLED"}.get(status, "FINISHED")
        self.client.set_terminated(self.run_id, mapped)
