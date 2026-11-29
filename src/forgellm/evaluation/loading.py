"""Load a trained run's model for evaluation / export checks (adapter or full weights)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from forgellm.config.root import ForgeConfig
from forgellm.errors import CheckpointNotFoundError
from forgellm.hardware.profiles import ResolvedHardware
from forgellm.models.adapters.base import ModelAdapter
from forgellm.models.loader import load_model
from forgellm.utils.imports import require


def device_for(resolved: ResolvedHardware) -> str:
    if resolved.device == "cuda" and resolved.gpus:
        return f"cuda:{resolved.gpus[0].index}"
    return "cpu"


def load_base_model(cfg: ForgeConfig, resolved: ResolvedHardware, adapter: ModelAdapter, tokenizer: Any) -> Any:
    loaded = load_model(cfg, resolved, adapter, tokenizer, for_training=False)
    model = loaded.model
    if not loaded.quantized and cfg.model.device_map != "auto":
        model.to(device_for(resolved))
    model.eval()
    return model


def load_tuned_model(
    cfg: ForgeConfig, resolved: ResolvedHardware, adapter: ModelAdapter, tokenizer: Any, checkpoint: Path
) -> Any:
    """Base + adapter (LoRA/QLoRA) or the full-weights checkpoint (full fine-tuning)."""
    if not Path(checkpoint).is_dir():
        raise CheckpointNotFoundError(f"checkpoint not found: {checkpoint}")
    if cfg.training.method == "full":
        # the checkpoint *is* the model: load it instead of the original weights
        c2 = cfg.model_copy(deep=True)
        c2.model.name_or_path = str(checkpoint)
        c2.model.revision = None
        c2.model.local_files_only = True
        return load_base_model(c2, resolved, adapter, tokenizer)
    peft = require("peft", extra="train", purpose="loading LoRA adapters")
    base = load_base_model(cfg, resolved, adapter, tokenizer)
    model = peft.PeftModel.from_pretrained(base, str(checkpoint), is_trainable=False)
    model.eval()
    return model
