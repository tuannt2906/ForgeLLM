"""Memory timeline and (optional) torch profiler for ``finetune benchmark``."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from transformers import TrainerCallback

from forgellm.log import get_logger
from forgellm.monitoring.gpu import GPUMonitor

log = get_logger("callbacks.profiling")


class ProfilingCallback(TrainerCallback):
    """Records host/GPU memory at train begin, after the first step and at the end, and optionally profiles a window of steps.

    The profiler window is ``wait`` + ``warmup`` + ``active`` steps (adapted to short runs); its Chrome trace is written to
    ``out_dir/profile/`` and the heaviest operators are summarised in ``top_ops``.
    """

    def __init__(self, monitor: GPUMonitor, out_dir: Path, *, profile: bool = False) -> None:
        self.monitor = monitor
        self.out_dir = Path(out_dir)
        self.profile = profile
        self.memory_timeline: list[dict[str, Any]] = []
        self.top_ops: list[dict[str, Any]] = []
        self.trace_path: str | None = None
        self._prof: Any = None
        self._t0 = time.monotonic()

    def _mark(self, label: str, step: int) -> None:
        self.memory_timeline.append({"event": label, "step": step, "t_s": round(time.monotonic() - self._t0, 3), **self.monitor.snapshot()})

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self._t0 = time.monotonic()
        self._mark("train_begin", state.global_step)
        if not self.profile:
            return
        import torch
        from torch.profiler import ProfilerActivity, profile, schedule

        total = max(1, state.max_steps or 1)
        wait, warm = (1, 1) if total >= 5 else (0, 0)
        active = max(1, min(3, total - wait - warm))
        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() and self.monitor.enabled else [])
        self._prof = profile(
            activities=acts, schedule=schedule(wait=wait, warmup=warm, active=active, repeat=1), profile_memory=True, record_shapes=False,
        )
        self._prof.__enter__()

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if state.global_step == 1:
            self._mark("after_first_step", 1)
        if self._prof is not None:
            self._prof.step()

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self._mark("train_end", state.global_step)
        if self._prof is None:
            return
        prof, self._prof = self._prof, None
        try:
            prof.__exit__(None, None, None)
            d = self.out_dir / "profile"
            d.mkdir(parents=True, exist_ok=True)
            trace = d / "trace.json"
            prof.export_chrome_trace(str(trace))
            self.trace_path = str(trace)
            rows = []
            for e in prof.key_averages():
                cpu_us = float(getattr(e, "self_cpu_time_total", 0.0))
                dev_us = float(getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0.0)))
                rows.append({"op": e.key, "calls": int(e.count), "self_cpu_ms": round(cpu_us / 1000, 3), "self_device_ms": round(dev_us / 1000, 3)})
            rows.sort(key=lambda r: r["self_cpu_ms"] + r["self_device_ms"], reverse=True)
            self.top_ops = rows[:15]
        except Exception as exc:  # a profiler problem must never fail the benchmark itself
            log.warning("profiler summary unavailable", extra={"error": str(exc)})
