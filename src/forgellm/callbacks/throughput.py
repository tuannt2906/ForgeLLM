"""Throughput / step-time measurement (used by ``finetune benchmark``)."""

from __future__ import annotations

import time
from typing import Any

from transformers import TrainerCallback


class ThroughputCallback(TrainerCallback):
    def __init__(self, warmup_steps: int = 1) -> None:
        self.warmup_steps = warmup_steps
        self.step_times: list[float] = []
        self._t: float | None = None
        self.tokens_start = 0
        self.tokens_end = 0
        self._t_after_warmup: float | None = None

    def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self._t = time.perf_counter()

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if self._t is None:
            return
        dt = time.perf_counter() - self._t
        self.step_times.append(dt)
        if len(self.step_times) == self.warmup_steps:
            self._t_after_warmup = time.perf_counter()
            self.tokens_start = getattr(state, "num_input_tokens_seen", 0)
        self.tokens_end = getattr(state, "num_input_tokens_seen", 0)

    def summary(self) -> dict[str, float]:
        steady = self.step_times[self.warmup_steps :]
        if not steady:
            steady = self.step_times
        mean = sum(steady) / len(steady) if steady else 0.0
        tokens = max(0, self.tokens_end - self.tokens_start) if len(self.step_times) > self.warmup_steps else self.tokens_end
        total = sum(steady)
        return {
            "steps_measured": float(len(steady)),
            "mean_step_time_s": round(mean, 4),
            "tokens_per_second": round(tokens / total, 1) if total > 0 and tokens else 0.0,
        }
