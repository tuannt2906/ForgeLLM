"""Structured progress logging (works the same in a TTY, a pipe and a log file)."""

from __future__ import annotations

import time
from typing import Any

from transformers import TrainerCallback

from forgellm.log import get_logger

log = get_logger("train")


def format_eta(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}"


class StructuredProgressCallback(TrainerCallback):
    def __init__(self) -> None:
        self._t0: float | None = None
        self._step0 = 0

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self._t0 = time.monotonic()
        self._step0 = state.global_step
        if state.is_world_process_zero:
            log.info("training started", extra={"max_steps": state.max_steps, "resumed_from_step": state.global_step})

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
        if not state.is_world_process_zero or not logs or self._t0 is None:
            return
        done = state.global_step - self._step0
        elapsed = time.monotonic() - self._t0
        eta = elapsed / done * (state.max_steps - state.global_step) if done > 0 and state.max_steps else 0.0
        fields: dict[str, Any] = {"step": f"{state.global_step}/{state.max_steps}", "eta": format_eta(eta)}
        if state.epoch is not None:
            fields["epoch"] = round(state.epoch, 3)
        for k in ("loss", "eval_loss", "learning_rate", "grad_norm"):
            if k in logs:
                v = logs[k]
                fields[k] = f"{v:.4g}" if isinstance(v, float) else v
        if "train_runtime" in logs:
            fields["train_runtime_s"] = round(logs["train_runtime"], 2)
        if getattr(state, "num_input_tokens_seen", 0) and elapsed > 0:
            fields["tok_per_s"] = int((state.num_input_tokens_seen) / elapsed)
        log.info("progress", extra=fields)

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if state.is_world_process_zero:
            log.info("training finished", extra={"global_step": state.global_step})
