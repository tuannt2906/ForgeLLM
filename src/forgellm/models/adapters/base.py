"""ModelAdapter interface.

Adapters hold *knowledge about an architecture family*. The training engine never contains
model-specific branches; it asks the adapter. Most families need no code at all - a
``ModelCapabilities`` declaration is enough - so the default implementations here cover them.
"""

from __future__ import annotations

from typing import Any

from forgellm.checks import CheckReport
from forgellm.config.root import ForgeConfig
from forgellm.models.capabilities import ModelCapabilities
from forgellm.utils.imports import package_version, parse_version


class ModelAdapter:
    def __init__(self, capabilities: ModelCapabilities) -> None:
        self.capabilities = capabilities

    # ------------------------------------------------------------------ identity
    @property
    def family(self) -> str:
        return self.capabilities.family

    def matches(self, model_type: str, architectures: list[str] | None = None) -> bool:
        return model_type in self.capabilities.model_types

    def auto_class_name(self, task: str = "causal_lm") -> str:
        return {"causal_lm": "AutoModelForCausalLM", "seq2seq": "AutoModelForSeq2SeqLM"}.get(task, "AutoModel")

    # ------------------------------------------------------------------ loading hooks
    def loading_kwargs(self, cfg: ForgeConfig) -> dict[str, Any]:
        """Extra ``from_pretrained`` kwargs required by the family (default: none)."""
        return {}

    def tokenizer_warnings(self, tokenizer: Any) -> list[str]:
        """Warnings about a loaded tokenizer, derived from the family's declared tokenizer requirements."""
        req = self.capabilities.tokenizer
        out: list[str] = []
        if req.needs_fast and not getattr(tokenizer, "is_fast", False):
            out.append(f"{self.capabilities.display_name}: a fast tokenizer is required (loss masking uses character offsets)")
        return out

    # ------------------------------------------------------------------ LoRA
    def resolve_lora_targets(self, linear_leaf_names: set[str], requested: list[str] | str = "auto") -> list[str]:
        """Return target module names that actually exist in the model.

        ``auto`` -> intersection of the family defaults with the model's Linear layers; if that is
        empty, every Linear except the output head (flagged by the compatibility report).
        """
        if isinstance(requested, list):
            return sorted(requested)
        defaults = [m for m in self.capabilities.lora_target_modules if m in linear_leaf_names]
        if defaults:
            return defaults
        return sorted(n for n in linear_leaf_names if n not in {"lm_head", "embed_out", "output"})

    # ------------------------------------------------------------------ compatibility
    def check_compatibility(self, cfg: ForgeConfig, precision: str | None = None) -> CheckReport:
        cap = self.capabilities
        rep = CheckReport(title="model compatibility")
        t, q = cfg.training, cfg.quantization
        tag = f"{cap.display_name} ({cap.family})"

        if cap.validation == "generic_unvalidated":
            rep.add(
                "model.unvalidated",
                "warn",
                f"architecture is handled by the generic causal-LM adapter: {cap.model_types} is NOT validated "
                "for LoRA targets, chat templates or quantization",
                "Run `finetune inspect-model --model ... --validate` and a short smoke run before a long job",
            )
        if cap.tier != 1:
            rep.add(
                "model.tier",
                "fail" if not cap.training_methods else "warn",
                f"{tag} is Tier {cap.tier}: " + (
                    "training is not implemented for this tier in this version" if not cap.training_methods
                    else "supported for supervised fine-tuning only (see the family notes)"
                ),
                "Use a Tier-1 decoder-only causal LM",
            )
        if cap.task_types == ["seq2seq"] and cfg.dataset.format not in {"instruction", "prompt_completion"}:
            rep.add(
                "model.seq2seq_format", "fail",
                f"encoder-decoder models train on source->target pairs: use dataset.format instruction or prompt_completion (got '{cfg.dataset.format}')",
            )
        if t.method not in cap.training_methods and cap.training_methods:
            rep.add("model.method", "fail", f"{tag} does not declare support for training.method '{t.method}' (supported: {cap.training_methods})")
        if t.objective not in cap.objectives and cap.training_methods:
            rep.add("model.objective", "fail", f"{tag} does not declare support for objective '{t.objective}' (supported: {cap.objectives})")
        if precision is not None and precision not in cap.precisions:
            rep.add("model.precision", "fail", f"{tag} does not declare support for precision '{precision}' (supported: {cap.precisions})")
        if q.enabled and q.bits not in cap.quantization_bits:
            rep.add("model.quantization", "fail", f"{tag} does not declare support for {q.bits}-bit quantization (supported: {cap.quantization_bits})")

        # remote code must be an explicit decision
        if cap.remote_code == "required" and not (cfg.model.trust_remote_code):
            rep.add(
                "model.remote_code",
                "fail",
                f"{tag} requires custom code from the model repository; set model.trust_remote_code: true explicitly "
                "(and pin model.revision to a reviewed commit)",
            )
        elif cap.remote_code == "never" and cfg.model.trust_remote_code:
            rep.add("model.remote_code", "info", f"{tag} is natively supported by transformers; trust_remote_code is not needed")

        if cap.min_transformers:
            have = package_version("transformers")
            if have and parse_version(have) < parse_version(cap.min_transformers):
                rep.add("model.transformers_version", "fail", f"{tag} needs transformers >= {cap.min_transformers}, found {have}")
        if cap.recommended_attention and cfg.hardware.attention not in {"auto", cap.recommended_attention}:
            rep.add("model.attention", "warn", f"{tag}: '{cap.recommended_attention}' attention is recommended for training (configured: {cfg.hardware.attention})")
        for n in cap.notes:
            rep.add("model.note", "info", n)
        if cap.validation == "declared":
            rep.add("model.validation", "info", "capabilities are DECLARED, not empirically validated for this checkpoint (structure check via inspect-model --validate)")
        return rep
