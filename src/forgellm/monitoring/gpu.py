"""GPU / host memory monitoring (torch counters + NVML/nvidia-smi for device-wide numbers)."""

from __future__ import annotations

from typing import Any

import psutil

from forgellm.hardware.detect import GB, detect_gpus


class GPUMonitor:
    def __init__(self, device_index: int | None = None, *, enabled: bool = True) -> None:
        self.device_index = device_index
        self.enabled = enabled  # False for CPU runs: never report CUDA numbers for a run that does not use CUDA

    def _torch(self) -> Any | None:
        if not self.enabled:
            return None
        try:
            import torch
        except ImportError:
            return None
        if not torch.cuda.is_available():
            return None
        # explicit-index memory APIs fail ("Invalid device argument") before CUDA is initialised (torch 2.8);
        # initialising here is safe: monitors are only used after config/preflight validation.
        torch.cuda.init()
        return torch

    def reset_peak(self) -> None:
        torch = self._torch()
        if torch is not None:
            torch.cuda.reset_peak_memory_stats(self.device_index)

    def snapshot(self) -> dict[str, float]:
        snap: dict[str, float] = {"ram_used_gb": round(psutil.Process().memory_info().rss / GB, 3)}
        torch = self._torch()
        if torch is None:
            return snap
        idx = self.device_index if self.device_index is not None else torch.cuda.current_device()
        snap["gpu_mem_allocated_gb"] = round(torch.cuda.memory_allocated(idx) / GB, 3)
        snap["gpu_mem_reserved_gb"] = round(torch.cuda.memory_reserved(idx) / GB, 3)
        snap["gpu_mem_peak_gb"] = round(torch.cuda.max_memory_allocated(idx) / GB, 3)
        try:
            free, total = torch.cuda.mem_get_info(idx)
            snap["gpu_mem_free_gb"] = round(free / GB, 3)
            snap["gpu_mem_total_gb"] = round(total / GB, 3)
        except Exception:
            pass
        return snap

    def peak_gb(self) -> float | None:
        torch = self._torch()
        if torch is None:
            return None
        return float(torch.cuda.max_memory_allocated(self.device_index) / GB)

    @staticmethod
    def device_wide() -> list[dict[str, Any]]:
        gpus, _, _ = detect_gpus()
        return [g.model_dump() for g in gpus]
