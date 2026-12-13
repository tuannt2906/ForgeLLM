"""Trainer registry. Trainer modules import transformers/TRL lazily (only when a trainer class is requested)."""

from __future__ import annotations

import importlib
from typing import Any

from forgellm.errors import ConfigError

# objective -> (module, class). Lazy so that `import forgellm.trainers` stays light.
_BUILTIN: dict[str, tuple[str, str]] = {
    "sft": ("forgellm.trainers.sft", "SFTTrainerImpl"),
    "cpt": ("forgellm.trainers.sft", "CPTTrainerImpl"),
    "dpo": ("forgellm.trainers.preference", "DPOTrainerImpl"),
    "orpo": ("forgellm.trainers.preference", "ORPOTrainerImpl"),
    "kto": ("forgellm.trainers.preference", "KTOTrainerImpl"),
}
_CUSTOM: dict[str, Any] = {}


def register_trainer(objective: str, trainer_cls: Any, *, override: bool = False) -> None:
    """Register a custom objective (it must implement ``forgellm.trainers.base.Trainer``)."""
    if (objective in _BUILTIN or objective in _CUSTOM) and not override:
        raise ValueError(f"trainer for objective '{objective}' is already registered")
    _CUSTOM[objective] = trainer_cls


_SEQ2SEQ: dict[str, tuple[str, str]] = {"sft": ("forgellm.trainers.seq2seq", "Seq2SeqSFTTrainerImpl")}


def get_trainer_class(objective: str, task: str = "causal_lm") -> Any:
    if objective in _CUSTOM:
        return _CUSTOM[objective]
    if task == "seq2seq":
        if objective not in _SEQ2SEQ:
            raise ConfigError(f"encoder-decoder models support only objectives {sorted(_SEQ2SEQ)} (got '{objective}')")
        mod, name = _SEQ2SEQ[objective]
        return getattr(importlib.import_module(mod), name)
    if objective in _BUILTIN:
        mod, name = _BUILTIN[objective]
        return getattr(importlib.import_module(mod), name)
    raise ConfigError(f"no trainer registered for objective '{objective}' (available: {sorted({*_BUILTIN, *_CUSTOM})})")


def available_objectives() -> list[str]:
    return sorted({*_BUILTIN, *_CUSTOM})


__all__ = ["available_objectives", "get_trainer_class", "register_trainer"]
