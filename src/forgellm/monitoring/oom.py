"""CUDA OOM diagnostics. The original exception is never hidden: it is chained and quoted."""

from __future__ import annotations

from typing import Any

from forgellm.config.root import ForgeConfig
from forgellm.hardware.memory import GB, MemoryEstimate


def is_oom(exc: BaseException) -> bool:
    try:
        import torch

        if isinstance(exc, torch.OutOfMemoryError):
            return True
    except (ImportError, AttributeError):
        pass
    return "out of memory" in str(exc).lower() and "cuda" in str(exc).lower()


def suggestions(cfg: ForgeConfig) -> list[str]:
    t, d = cfg.training, cfg.dataset
    tips: list[str] = []
    if not t.gradient_checkpointing:
        tips.append("enable training.gradient_checkpointing: true (largest activation-memory saving)")
    if t.per_device_train_batch_size > 1:
        tips.append(
            f"lower training.per_device_train_batch_size ({t.per_device_train_batch_size}) and raise "
            "gradient_accumulation_steps to keep the effective batch size"
        )
    if d.max_seq_length > 1024:
        tips.append(f"reduce dataset.max_seq_length ({d.max_seq_length}); logits memory scales with batch*seq*vocab")
    if t.method == "full":
        tips.append("switch training.method to lora or qlora (no optimizer states for the frozen base)")
    if t.method == "lora":
        tips.append("switch training.method to qlora with quantization.enabled: true (4-bit base weights)")
    if t.optimizer in {"adamw_torch", "adamw_torch_fused"}:
        tips.append("use an 8-bit optimizer (training.optimizer: paged_adamw_8bit) - needs bitsandbytes")
    if cfg.hardware.attention == "eager":
        tips.append("use hardware.attention: sdpa or flash_attention_2 instead of eager")
    tips.append("set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to reduce fragmentation")
    tips.append("check for other processes using the GPU (nvidia-smi)")
    return tips


def diagnose_oom(exc: BaseException, cfg: ForgeConfig, estimate: MemoryEstimate | None = None) -> dict[str, Any]:
    diag: dict[str, Any] = {
        "error": f"{type(exc).__name__}: {exc}",
        "config": {
            "method": cfg.training.method,
            "objective": cfg.training.objective,
            "per_device_train_batch_size": cfg.training.per_device_train_batch_size,
            "gradient_accumulation_steps": cfg.training.gradient_accumulation_steps,
            "max_seq_length": cfg.dataset.max_seq_length,
            "gradient_checkpointing": cfg.training.gradient_checkpointing,
            "optimizer": cfg.training.optimizer,
            "precision": cfg.hardware.precision,
            "attention": cfg.hardware.attention,
            "quantization": cfg.quantization.model_dump() if cfg.quantization.enabled else None,
        },
        "estimate_gb": estimate.as_gb() if estimate else None,
        "suggestions": suggestions(cfg),
    }
    try:
        import torch

        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            diag["device"] = {"index": idx, "name": props.name, "total_gb": round(props.total_memory / GB, 2)}
            diag["torch_memory_gb"] = {
                "allocated": round(torch.cuda.memory_allocated(idx) / GB, 3),
                "reserved": round(torch.cuda.memory_reserved(idx) / GB, 3),
                "peak_allocated": round(torch.cuda.max_memory_allocated(idx) / GB, 3),
            }
            diag["memory_summary"] = torch.cuda.memory_summary(idx, abbreviated=True)
    except Exception as inner:
        diag["diagnostics_error"] = str(inner)
    return diag
