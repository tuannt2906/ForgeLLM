"""Tracker abstraction (so MLflow is one backend among several)."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = str(v)
    return out


def numeric_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in metrics.items():
        if isinstance(v, bool) or not isinstance(v, int | float):
            continue
        out[k] = float(v)
    return out


def is_finite(x: float) -> bool:
    return not (math.isnan(x) or math.isinf(x))


class Tracker(ABC):
    name: str = "tracker"

    @abstractmethod
    def start_run(self, run_id: str, experiment_name: str, params: dict[str, Any], tags: dict[str, str]) -> dict[str, Any]:
        """Begin tracking; returns backend info to store in the run record."""

    @abstractmethod
    def log_params(self, params: dict[str, Any]) -> None: ...

    @abstractmethod
    def log_metrics(self, metrics: dict[str, Any], step: int) -> None: ...

    @abstractmethod
    def log_artifact(self, path: str | Path, artifact_path: str | None = None) -> None: ...

    @abstractmethod
    def set_tags(self, tags: dict[str, str]) -> None: ...

    @abstractmethod
    def end_run(self, status: str) -> None: ...
