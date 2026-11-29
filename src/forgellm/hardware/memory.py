"""GPU/CPU memory estimation for training runs.

This is an *estimate*, deliberately conservative, with explicit components so that users and
the benchmark command can compare it against measured peaks. Confidence is never "high".

Components: weights, gradients, optimizer states, activations, logits (``B*S*V`` - the term
most often forgotten), reference model (full-FT preference training) and fixed overhead.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

GB = 1024**3
MB = 1024**2
DTYPE_BYTES = {"fp32": 4, "bf16": 2, "fp16": 2}
CUDA_CONTEXT_OVERHEAD = int(1.2 * GB)
FRAGMENTATION = 0.10

Verdict = Literal["fits", "tight", "exceeds"]


class ModelDims(BaseModel):
    """Architecture facts needed for estimation (filled by ``models.inspect``)."""

    n_params: int
    n_linear_params: int = Field(description="Params inside quantizable nn.Linear layers (excl. lm_head)")
    n_embedding_params: int = 0
    hidden_size: int
    num_layers: int
    num_heads: int
    intermediate_size: int
    vocab_size: int
    max_position_embeddings: int | None = None
    lora_params_per_rank: int = Field(
        default=0, description="Sum of (in_features + out_features) over LoRA target modules"
    )
    tied_embeddings: bool = False
    rope_scaled: bool = False


class MemoryEstimate(BaseModel):
    weights: int
    gradients: int
    optimizer: int
    activations: int
    logits: int
    reference_model: int
    overhead: int
    total: int
    budget: int
    ratio: float
    verdict: Verdict
    confidence: Literal["low", "medium"] = "low"
    trainable_params: int
    notes: list[str] = Field(default_factory=list)
    inputs: dict[str, str | int | float | bool] = Field(default_factory=dict)

    def as_gb(self) -> dict[str, float]:
        return {
            k: round(getattr(self, k) / GB, 3)
            for k in (
                "weights",
                "gradients",
                "optimizer",
                "activations",
                "logits",
                "reference_model",
                "overhead",
                "total",
                "budget",
            )
        }


def quantized_bytes_per_param(bits: int, quant_type: str, double_quant: bool) -> float:
    """Storage per quantized weight including block-wise scale metadata."""
    if bits == 4:
        # 64-element blocks: fp32 absmax (0.0625 B/param); double-quant compresses it ~4x.
        return 0.5 + (0.0156 if double_quant else 0.0625) + (0.001 if quant_type == "nf4" else 0.0)
    return 1.0 + 0.004  # LLM.int8(): int8 weights + per-row scale


def resolve_load_dtype(load_dtype: str, precision: str, method: str) -> str:
    """Stored weight dtype (see TD-08)."""
    if load_dtype != "auto":
        return load_dtype
    if method == "full":
        return "fp32" if precision == "fp16" else precision
    return precision if precision != "fp32" else "fp32"


def _optimizer_bytes(optimizer: str, trainable: int, param_bytes: int) -> int:
    if optimizer in {"adamw_8bit", "paged_adamw_8bit"}:
        return trainable * 2
    if optimizer == "lion_8bit":
        return trainable * 1
    if optimizer == "adafactor":
        return int(trainable * 0.5)
    if optimizer == "sgd":
        return 0
    return trainable * 2 * param_bytes  # AdamW: two states in the parameter dtype


def estimate_memory(
    dims: ModelDims,
    *,
    method: str,
    objective: str,
    precision: str,
    load_dtype: str = "auto",
    quant_bits: int | None = None,
    quant_type: str = "nf4",
    double_quant: bool = True,
    lora_r: int = 16,
    batch_size: int,
    seq_len: int,
    gradient_checkpointing: bool,
    attention: str = "sdpa",
    optimizer: str = "adamw_torch",
    budget_bytes: int,
    max_trainable_override: int | None = None,
) -> MemoryEstimate:
    notes: list[str] = []
    cb = DTYPE_BYTES[precision]  # compute dtype bytes
    stored = resolve_load_dtype(load_dtype, precision, method)
    wb = DTYPE_BYTES[stored]

    # ---- weights
    if quant_bits:
        qb = quantized_bytes_per_param(quant_bits, quant_type, double_quant)
        other = dims.n_params - dims.n_linear_params
        weights = int(dims.n_linear_params * qb + other * cb)
        notes.append(f"{quant_bits}-bit base: {dims.n_linear_params / 1e9:.2f}B linear params quantized")
    else:
        weights = dims.n_params * wb

    # ---- trainable / grads / optimizer
    if method == "full":
        trainable = dims.n_params
        grad_bytes = wb
        opt_param_bytes = wb
        if stored == "bf16":
            notes.append("full FT with bf16 weights = pure-bf16 training (lower memory, weaker numerics)")
    else:
        trainable = lora_r * dims.lora_params_per_rank
        grad_bytes = 4  # PEFT keeps adapter weights in fp32
        opt_param_bytes = 4
    if max_trainable_override is not None:
        trainable = max_trainable_override
    gradients = trainable * grad_bytes
    opt = _optimizer_bytes(optimizer, trainable, opt_param_bytes)

    # ---- reference model for preference objectives (full FT copies the model)
    reference = 0
    if objective in {"dpo", "kto"} and method == "full":
        reference = dims.n_params * wb
        notes.append("DPO/KTO with full FT keeps a frozen reference copy of the model")

    # ---- activations (rough, Korthikanti-style, with checkpointing / attention awareness)
    mult = 2 if objective in {"dpo", "orpo", "kto"} else 1  # chosen + rejected sequences
    tokens = batch_size * seq_len * mult
    hid, inter, n_layers = dims.hidden_size, dims.intermediate_size, dims.num_layers
    per_layer = tokens * (14 * hid + 6 * inter) * (cb / 2)
    eager_scores = 0
    if attention == "eager":
        eager_scores = batch_size * mult * dims.num_heads * seq_len * seq_len * (cb * 2 + 1)
        notes.append("eager attention materializes S*S scores per layer (consider sdpa/flash)")
    if gradient_checkpointing:
        activations = int(n_layers * tokens * hid * cb + per_layer + eager_scores)
    else:
        activations = int(n_layers * (per_layer + eager_scores))
    # LoRA/QLoRA still backprops through the whole frozen base: activations unchanged.

    # ---- logits (+ fp32 upcast and its gradient)
    logits = int(tokens * dims.vocab_size * (cb + 8))

    subtotal = weights + gradients + opt + activations + logits + reference
    total = int(subtotal * (1 + FRAGMENTATION)) + CUDA_CONTEXT_OVERHEAD
    ratio = total / budget_bytes if budget_bytes > 0 else float("inf")
    verdict: Verdict = "fits" if ratio <= 0.85 else ("tight" if ratio <= 1.0 else "exceeds")
    return MemoryEstimate(
        weights=weights,
        gradients=gradients,
        optimizer=opt,
        activations=activations,
        logits=logits,
        reference_model=reference,
        overhead=total - subtotal,
        total=total,
        budget=budget_bytes,
        ratio=round(ratio, 3),
        verdict=verdict,
        confidence="low",
        trainable_params=trainable,
        notes=notes,
        inputs={
            "method": method,
            "objective": objective,
            "precision": precision,
            "stored_dtype": stored,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "gradient_checkpointing": gradient_checkpointing,
            "attention": attention,
            "optimizer": optimizer,
        },
    )


def estimate_checkpoint_bytes(
    dims: ModelDims, *, method: str, precision: str, load_dtype: str, lora_r: int, optimizer: str, with_optimizer: bool
) -> int:
    """Approximate size of one saved checkpoint (adapter-only for LoRA, full weights otherwise)."""
    stored = resolve_load_dtype(load_dtype, precision, method)
    wb = DTYPE_BYTES[stored]
    if method == "full":
        size = dims.n_params * wb
        trainable, pb = dims.n_params, wb
    else:
        trainable = lora_r * dims.lora_params_per_rank
        size = trainable * 4
        pb = 4
    if with_optimizer:
        size += _optimizer_bytes(optimizer, trainable, pb)
    return int(size)
