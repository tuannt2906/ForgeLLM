"""Evaluation subsystem (independent of trainers)."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS = {
    "EvaluationEngine": "forgellm.evaluation.engine",
    "EvaluationReport": "forgellm.evaluation.engine",
    "SetResult": "forgellm.evaluation.engine",
    "EvalSet": "forgellm.evaluation.sets",
    "build_eval_sets": "forgellm.evaluation.sets",
    "perplexity": "forgellm.evaluation.metrics",
}
__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        return getattr(importlib.import_module(_EXPORTS[name]), name)
    raise AttributeError(name)
