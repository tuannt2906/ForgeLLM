"""Register finished checkpoints (completion marker), track best/last, apply retention, optional upload."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from transformers import TrainerCallback

from forgellm.checkpoints.manager import CheckpointManager
from forgellm.experiments.records import RunRecord, RunStore
from forgellm.log import get_logger
from forgellm.storage.base import StorageBackend
from forgellm.storage.publish import publish_directory

log = get_logger("callbacks.checkpoint")


class CheckpointCallback(TrainerCallback):
    def __init__(
        self,
        manager: CheckpointManager,
        store: RunStore,
        record: RunRecord,
        *,
        remote: tuple[StorageBackend, str] | None = None,
    ) -> None:
        self.manager, self.store, self.record, self.remote = manager, store, record, remote

    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if not state.is_world_process_zero:
            return
        path = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        if not path.is_dir():
            log.warning("expected checkpoint directory not found", extra={"path": str(path)})
            return
        metrics: dict[str, Any] = {}
        for entry in reversed(state.log_history):
            if "eval_loss" in entry and "eval_loss" not in metrics:
                metrics["eval_loss"] = entry["eval_loss"]
            if "loss" in entry and "loss" not in metrics:
                metrics["loss"] = entry["loss"]
            if len(metrics) == 2:
                break
        info = self.manager.register(path, step=state.global_step, epoch=state.epoch, metrics=metrics)
        self.manager.set_best(getattr(state, "best_model_checkpoint", None))
        self.manager.apply_retention()
        items = self.manager.list()
        best = self.manager.best()
        r = self.record
        r.checkpoint_paths = [c.path for c in items]
        r.last_checkpoint = info.path
        r.best_checkpoint = best.path if best else None
        self.store.save(r)
        log.info("checkpoint saved", extra={"path": info.path, "step": info.step, "size_mb": round(info.size_bytes / 2**20, 1)})
        if self.remote is not None:
            backend, prefix = self.remote
            try:
                publish_directory(
                    backend, path, f"{prefix}/checkpoints/{path.name}",
                    metadata={"run_id": r.run_id, "step": info.step}, overwrite=True,
                )
            except Exception as exc:
                log.error("checkpoint upload failed (local copy is intact)", extra={"path": str(path), "error": str(exc)})
                r.event("upload_failed", f"{path.name}: {exc}")
                self.store.save(r)
