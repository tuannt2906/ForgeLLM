"""Dataset subsystem: ingestion, validation, splitting, tokenization, reports.

Names are resolved lazily so that ``forgellm.tokenization`` (which needs ``data.formats``) and
``forgellm.data.pipeline`` (which needs the tokenization encoder) never import each other cyclically.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS = {
    "DataPipeline": "forgellm.data.pipeline",
    "PreparedData": "forgellm.data.pipeline",
    "load_prepared": "forgellm.data.pipeline",
    "DatasetVersion": "forgellm.data.quality",
    "QualityReport": "forgellm.data.quality",
    "SplitReport": "forgellm.data.quality",
    "Reason": "forgellm.data.formats",
    "RecordProcessor": "forgellm.data.formats",
    "Rejection": "forgellm.data.formats",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        return getattr(importlib.import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module 'forgellm.data' has no attribute {name!r}")
