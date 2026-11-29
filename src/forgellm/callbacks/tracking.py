"""Forward training metrics to the tracker and keep ``run.json`` progress up to date."""

from __future__ import annotations

import time
from typing import Any

from transformers import TrainerCallback

from forgellm.experiments.records import RunRecord, RunStore
from forgellm.experiments.trackers.base import Tracker, numeric_metrics
from forgellm.monitoring.gpu import GPUMonitor

_SKIP = {"epoch", "step"}


class TrackingCallback(TrainerCallback):
    def __init__(self, tracker: Tracker, store: RunStore, record: RunRecord, monitor: GPUMonitor | None = None) -> None:
        self.tracker, self.store, self.record, self.monitor = tracker, store, record, monitor
        self._last_save = 0.0

    def _persist(self, force: bool = False) -> None:
        now = time.monotonic()
        if force or now - self._last_save > 3.0:
            self.store.save(self.record)
            self._last_save = now

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
        if not state.is_world_process_zero or not logs:
            return
        metrics = {k: v for k, v in numeric_metrics(logs).items() if k not in _SKIP}
        if self.monitor is not None:
            metrics.update(self.monitor.snapshot())
        if state.epoch is not None:
            metrics["epoch"] = float(state.epoch)
        self.tracker.log_metrics(metrics, step=state.global_step)
        r = self.record
        r.global_step, r.epoch = state.global_step, state.epoch
        if "loss" in logs and isinstance(logs["loss"], int | float):
            r.train_loss = float(logs["loss"])
        r.last_metrics = {k: v for k, v in metrics.items() if not k.startswith("gpu_") and k != "ram_used_gb"}
        self._persist()

    def on_evaluate(self, args: Any, state: Any, control: Any, metrics: dict[str, Any] | None = None, **kwargs: Any) -> None:
        if not state.is_world_process_zero or not metrics:
            return
        clean = numeric_metrics(metrics)
        self.tracker.log_metrics(clean, step=state.global_step)
        r = self.record
        if "eval_loss" in clean:
            r.eval_loss = clean["eval_loss"]
            r.best_eval_loss = clean["eval_loss"] if r.best_eval_loss is None else min(r.best_eval_loss, clean["eval_loss"])
        r.eval_metrics.update({k: v for k, v in clean.items() if k.startswith("eval_")})
        self._persist(force=True)

    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self._persist(force=True)
