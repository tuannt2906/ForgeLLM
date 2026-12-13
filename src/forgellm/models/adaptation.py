"""Training *method* handling: full fine-tuning, LoRA, QLoRA (PEFT)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from forgellm.config.root import ForgeConfig
from forgellm.log import get_logger
from forgellm.models.adapters.base import ModelAdapter
from forgellm.utils.imports import require

log = get_logger("models.adaptation")


@dataclass
class AdaptationResult:
    model: Any
    method: str
    trainable_params: int
    total_params: int
    target_modules: list[str] = field(default_factory=list)
    peft_config: Any | None = None

    @property
    def trainable_fraction(self) -> float:
        return self.trainable_params / max(1, self.total_params)


def linear_leaf_names(model: Any) -> set[str]:
    torch = require("torch", extra="train", purpose="LoRA")
    out: set[str] = set()
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) or type(mod).__name__ in {"Linear4bit", "Linear8bitLt"}:
            out.add(name.split(".")[-1])
    return out


def count_params(model: Any) -> tuple[int, int]:
    """(trainable, total) logical parameter counts (bitsandbytes 4-bit params are packed 2-per-byte)."""
    trainable = total = 0
    for p in model.parameters():
        n = p.numel() * (2 if type(p).__name__ == "Params4bit" else 1)
        total += n
        if p.requires_grad:
            trainable += n
    return trainable, total


def build_peft_config(cfg: ForgeConfig, adapter: ModelAdapter, model: Any) -> tuple[Any, list[str]]:
    peft = require("peft", extra="train", purpose="LoRA/QLoRA")
    names = linear_leaf_names(model)
    targets = adapter.resolve_lora_targets(names, cfg.lora.target_modules)
    missing = [t for t in targets if t not in names]
    if missing or not targets:
        raise ValueError(f"LoRA target modules {missing or targets} not found in the model (available Linear layers: {sorted(names)})")
    lc = cfg.lora
    peft_cfg = peft.LoraConfig(
        r=lc.r,
        lora_alpha=lc.alpha,
        lora_dropout=lc.dropout,
        target_modules=targets,
        bias=lc.bias,
        task_type="SEQ_2_SEQ_LM" if "seq2seq" in adapter.capabilities.task_types else "CAUSAL_LM",
        use_rslora=lc.use_rslora,
        use_dora=lc.use_dora,
        modules_to_save=lc.modules_to_save,
    )
    return peft_cfg, targets


def apply_adaptation(model: Any, cfg: ForgeConfig, adapter: ModelAdapter, *, wrap: bool = True) -> AdaptationResult:
    """Prepare ``model`` for the configured method.

    ``wrap=False`` (used by TRL preference trainers) only builds the PEFT config and lets TRL wrap the model.
    """
    method = cfg.training.method
    gc = cfg.training.gradient_checkpointing
    if method == "full":
        for p in model.parameters():
            p.requires_grad_(True)
        tr, tot = count_params(model)
        return AdaptationResult(model, method, tr, tot)

    peft = require("peft", extra="train", purpose="LoRA/QLoRA")
    peft_cfg, targets = build_peft_config(cfg, adapter, model)
    if not wrap:
        tr, tot = count_params(model)
        return AdaptationResult(model, method, tr, tot, targets, peft_cfg)
    if method == "qlora" or getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False):
        model = peft.prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=gc, gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    elif gc:
        model.enable_input_require_grads()
    model = peft.get_peft_model(model, peft_cfg)
    tr, tot = count_params(model)
    log.info(
        "adapters attached",
        extra={"method": method, "trainable": tr, "total": tot, "pct": round(100 * tr / max(1, tot), 4), "targets": targets},
    )
    return AdaptationResult(model, method, tr, tot, targets, peft_cfg)
