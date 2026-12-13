"""Model inspection: HF config, parameter counting on the meta device, adapter resolution,
LoRA target discovery, compatibility report and per-method memory estimates.

No weights are downloaded or allocated: only the config (and optionally tokenizer files) are read.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from forgellm.checks import CheckReport
from forgellm.errors import ModelCompatibilityError
from forgellm.hardware.memory import GB, MemoryEstimate, ModelDims, estimate_memory
from forgellm.log import get_logger
from forgellm.models.adapters.base import ModelAdapter
from forgellm.models.capabilities import ModelCapabilities
from forgellm.models.registry import ModelRegistry, Resolution, default_registry
from forgellm.utils.imports import require

log = get_logger("models.inspection")


class ModelReport(BaseModel):
    name_or_path: str
    revision: str | None = None
    model_type: str | None = None
    architectures: list[str] = Field(default_factory=list)
    family: str | None = None
    tier: int | None = None
    support_level: str = "unsupported"  # declared | generic_unvalidated | unsupported
    resolution_reason: str = ""
    n_params: int | None = None
    dims: ModelDims | None = None
    capabilities: ModelCapabilities | None = None
    lora_targets: list[str] = Field(default_factory=list)
    structure_validated: bool = False
    structure_notes: list[str] = Field(default_factory=list)
    checks: CheckReport = Field(default_factory=lambda: CheckReport(title="model"))
    tokenizer: dict[str, Any] | None = None
    memory_estimates: dict[str, MemoryEstimate] = Field(default_factory=dict)
    caveat: str = (
        "Support is based on DECLARED capabilities plus a structural check of the model configuration "
        "(meta-device instantiation, LoRA targets). It does not prove tokenizer/chat-template behaviour or "
        "training quality for the real checkpoint."
    )


def load_hf_config(
    name_or_path: str,
    *,
    revision: str | None,
    trust_remote_code: bool,
    local_files_only: bool,
    cache_dir: str | None = None,
) -> Any:
    transformers = require("transformers", extra="train", purpose="Model inspection")
    try:
        return transformers.AutoConfig.from_pretrained(
            name_or_path,
            revision=revision,
            trust_remote_code=bool(trust_remote_code),
            local_files_only=bool(local_files_only),
            cache_dir=cache_dir,
        )
    except Exception as exc:
        raise ModelCompatibilityError(
            f"cannot load the model configuration for '{name_or_path}' (revision={revision}): {exc}\n"
            "If the architecture is new, upgrade transformers; if it needs custom code, set "
            "model.trust_remote_code: true explicitly."
        ) from exc


def _text_config(config: Any) -> Any:
    getter = getattr(config, "get_text_config", None)
    return getter() if callable(getter) else config


def _first_attr(cfg: Any, names: tuple[str, ...], default: Any = None) -> Any:
    for n in names:
        v = getattr(cfg, n, None)
        if v is not None:
            return v
    return default


def build_dims_from_config(config: Any, adapter: ModelAdapter | None, task: str | None = None, *, trust_remote_code: bool = False) -> tuple[ModelDims, list[str], list[str]]:
    """Instantiate on the meta device -> exact parameter counts. Returns (dims, lora_targets, notes)."""
    transformers = require("transformers", extra="train", purpose="Model inspection")
    torch = require("torch", extra="train", purpose="Model inspection")
    accelerate = require("accelerate", extra="train", purpose="Model inspection")
    nn = torch.nn
    text = _text_config(config)
    task = task or (adapter.capabilities.task_types[0] if adapter and adapter.capabilities.task_types else "causal_lm")
    hidden = int(_first_attr(text, ("hidden_size", "n_embd", "d_model"), 0))
    layers = int(_first_attr(text, ("num_hidden_layers", "n_layer", "num_layers", "encoder_layers"), 0))
    if task == "seq2seq":  # encoder + decoder stacks both hold activations
        layers += int(_first_attr(text, ("num_decoder_layers", "decoder_layers"), 0) or layers)
    heads = int(_first_attr(text, ("num_attention_heads", "n_head", "num_heads", "encoder_attention_heads"), 1))
    inter = int(_first_attr(text, ("intermediate_size", "ffn_hidden_size", "n_inner", "d_ff", "encoder_ffn_dim"), 4 * hidden) or 4 * hidden)
    vocab = int(_first_attr(text, ("vocab_size",), 0))
    max_pos = _first_attr(text, ("max_position_embeddings", "n_positions", "max_sequence_length"))
    rope = getattr(text, "rope_scaling", None) or getattr(text, "rope_parameters", None)
    rope_scaled = bool(rope) and (rope.get("rope_type", rope.get("type", "default")) not in {"default", None} if isinstance(rope, dict) else True)
    notes: list[str] = []
    auto_name = adapter.auto_class_name(task) if adapter else "AutoModelForCausalLM"
    auto_cls = getattr(transformers, auto_name)
    try:
        with accelerate.init_empty_weights():
            model = auto_cls.from_config(config, trust_remote_code=bool(trust_remote_code))
    except Exception as exc:
        notes.append(f"meta-device instantiation failed ({type(exc).__name__}: {exc}); dimensions are approximate")
        n = 12 * layers * hidden * hidden + vocab * hidden
        dims = ModelDims(
            n_params=n, n_linear_params=12 * layers * hidden * hidden, n_embedding_params=vocab * hidden,
            hidden_size=hidden, num_layers=layers, num_heads=heads, intermediate_size=inter, vocab_size=vocab,
            max_position_embeddings=int(max_pos) if max_pos else None, rope_scaled=rope_scaled,
        )
        return dims, [], notes

    n_params = sum(p.numel() for p in model.parameters())
    linear_params = 0
    emb_params = 0
    leaf_names: set[str] = set()
    linears: list[tuple[str, int, int]] = []
    for name, mod in model.named_modules():
        leaf = name.split(".")[-1]
        if isinstance(mod, nn.Linear):
            leaf_names.add(leaf)
            linears.append((leaf, mod.in_features, mod.out_features))
            if leaf not in {"lm_head", "embed_out"}:
                linear_params += mod.weight.numel()
        elif isinstance(mod, nn.Embedding):
            emb_params += mod.weight.numel()
    targets = adapter.resolve_lora_targets(leaf_names, "auto") if adapter else sorted(leaf_names - {"lm_head"})
    per_rank = sum(i + o for leaf, i, o in linears if leaf in set(targets))
    tied = bool(getattr(text, "tie_word_embeddings", False))
    dims = ModelDims(
        n_params=n_params,
        n_linear_params=linear_params,
        n_embedding_params=emb_params,
        hidden_size=hidden,
        num_layers=layers,
        num_heads=heads,
        intermediate_size=inter,
        vocab_size=vocab,
        max_position_embeddings=int(max_pos) if max_pos else None,
        lora_params_per_rank=per_rank,
        tied_embeddings=tied,
        rope_scaled=rope_scaled,
    )
    return dims, targets, notes


def detect_task(model_cfg: Any, registry: ModelRegistry | None = None) -> str:
    """``causal_lm`` (tier 1) or ``seq2seq`` (tier 2) for a configured model; ``causal_lm`` if it cannot be determined."""
    registry = registry or default_registry()
    try:
        config = load_hf_config(
            model_cfg.name_or_path, revision=model_cfg.revision, trust_remote_code=model_cfg.trust_remote_code,
            local_files_only=model_cfg.local_files_only, cache_dir=model_cfg.cache_dir,
        )
        res = registry.resolve(getattr(config, "model_type", "") or "", list(getattr(config, "architectures", None) or []), forced=model_cfg.adapter)
    except Exception:
        return "causal_lm"
    if res.adapter is not None and res.adapter.capabilities.task_types:
        return res.adapter.capabilities.task_types[0]
    return "causal_lm"


def inspect_model(
    name_or_path: str,
    *,
    revision: str | None = None,
    trust_remote_code: bool = False,
    local_files_only: bool = False,
    cache_dir: str | None = None,
    adapter_family: str | None = None,
    validate: bool = False,
    registry: ModelRegistry | None = None,
    budget_gb: float | None = None,
    seq_len: int = 2048,
    batch_size: int = 1,
    precision: str = "bf16",
    with_tokenizer: bool = True,
) -> ModelReport:
    """Inspect a model without loading weights; always returns a report (never raises on 'unknown')."""
    registry = registry or default_registry()
    report = ModelReport(name_or_path=name_or_path, revision=revision)
    try:
        config = load_hf_config(
            name_or_path, revision=revision, trust_remote_code=trust_remote_code,
            local_files_only=local_files_only, cache_dir=cache_dir,
        )
    except ModelCompatibilityError as exc:
        report.checks.add("model.config", "fail", str(exc))
        return report

    model_type = getattr(config, "model_type", None)
    archs = list(getattr(config, "architectures", None) or [])
    report.model_type, report.architectures = model_type, archs
    res: Resolution = registry.resolve(model_type or "", archs, forced=adapter_family)
    report.resolution_reason = res.reason
    report.support_level = res.level
    adapter = res.adapter
    if adapter is None:
        report.checks.add(
            "model.unknown_architecture", "fail",
            f"{res.reason}. Registered families: {[a.family for a in registry.adapters()]}",
            "Register a ModelAdapter (entry-point group 'forgellm.model_adapters') or choose a supported model",
        )
        return report
    caps = adapter.capabilities
    report.family, report.tier, report.capabilities = caps.family, caps.tier, caps

    if caps.tier in (1, 2):
        dims, targets, notes = build_dims_from_config(config, adapter, trust_remote_code=trust_remote_code)
        report.dims, report.n_params, report.lora_targets = dims, dims.n_params, targets
        report.structure_notes.extend(notes)
        report.structure_validated = not notes and bool(targets)
        if not targets and not notes:
            report.structure_notes.append("no LoRA target modules found")
        defaults_found = [m for m in caps.lora_target_modules if m in targets]
        if caps.validation == "declared" and not defaults_found:
            report.checks.add("model.lora_targets", "warn", f"none of the declared LoRA targets {caps.lora_target_modules} exist; fell back to {targets}")
        elif not targets:
            report.checks.add("model.lora_targets", "fail", "no Linear layers found to attach LoRA adapters to")
        else:
            report.checks.add("model.lora_targets", "pass", f"LoRA targets resolved: {targets}")
        if validate and dims.n_params > 0:
            report.checks.add(
                "model.structure",
                "pass" if report.structure_validated else "warn",
                f"meta-device structure check {'passed' if report.structure_validated else 'incomplete'}: "
                f"{dims.n_params / 1e6:.1f}M params, {dims.num_layers} layers, hidden {dims.hidden_size}",
            )

        budget = int((budget_gb or 80) * GB)
        for method in caps.training_methods:
            bits = 4 if method == "qlora" else None
            report.memory_estimates[method] = estimate_memory(
                dims, method=method, objective="sft", precision=precision, quant_bits=bits,
                batch_size=batch_size, seq_len=min(seq_len, dims.max_position_embeddings or seq_len),
                gradient_checkpointing=True, attention="sdpa", budget_bytes=budget,
            )

    if with_tokenizer:
        try:
            from forgellm.config import ModelConfig, TokenizerConfig
            from forgellm.tokenization.loader import load_tokenizer, validate_special_tokens

            bundle = load_tokenizer(
                TokenizerConfig(trust_remote_code=trust_remote_code),
                ModelConfig(name_or_path=name_or_path, revision=revision, local_files_only=local_files_only, cache_dir=cache_dir),
            )
            report.tokenizer = bundle.info()
            report.tokenizer["has_chat_template"] = bundle.has_chat_template
            report.checks.extend(validate_special_tokens(bundle.tokenizer, need_eos=True))
            if not bundle.has_chat_template:
                report.checks.add("tokenizer.chat_template", "warn", "tokenizer has no chat template: chat-format data needs tokenizer.chat_template (e.g. chatml)")
        except Exception as exc:
            report.checks.add("tokenizer.load", "warn", f"tokenizer could not be inspected: {exc}")
    if res.level == "generic_unvalidated":
        report.checks.add("model.unvalidated", "warn", res.reason)
    if not caps.training_methods:
        report.checks.add("model.tier", "fail", f"{caps.display_name}: Tier {caps.tier} - training is not implemented in this version")
    for n in caps.notes:
        report.checks.add("model.note", "info", n)
    return report
