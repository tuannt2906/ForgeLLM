"""Hardware & configuration preflight: validate everything *before* touching the GPU."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field

from forgellm.checks import CheckReport
from forgellm.config.root import ForgeConfig
from forgellm.config.training import EIGHT_BIT_OPTIMIZERS
from forgellm.hardware.compat import check_versions
from forgellm.hardware.detect import (
    GB,
    SystemInfo,
    detect_system,
    nearest_existing,
    world_size_from_env,
)
from forgellm.hardware.memory import (
    MemoryEstimate,
    ModelDims,
    estimate_checkpoint_bytes,
    estimate_memory,
)
from forgellm.hardware.profiles import ResolvedHardware, resolve_hardware
from forgellm.utils.imports import module_available


class PreflightResult(BaseModel):
    report: CheckReport
    system: SystemInfo
    resolved: ResolvedHardware | None = None
    memory: MemoryEstimate | None = None
    checkpoint_bytes: int | None = None
    notes: list[str] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.report.ok


def required_libraries(cfg: ForgeConfig) -> set[str]:
    req = {"torch", "transformers", "datasets", "accelerate"}
    if cfg.training.method in {"lora", "qlora"}:
        req.add("peft")
    if cfg.training.objective in {"dpo", "orpo", "kto"}:
        req.add("trl")
    if cfg.quantization.enabled or cfg.training.optimizer in EIGHT_BIT_OPTIMIZERS:
        req.add("bitsandbytes")
    if cfg.tracking.backend == "mlflow":
        req.add("mlflow")
    return req


def memory_budget_bytes(resolved: ResolvedHardware, system: SystemInfo, device_map: str, headroom: float) -> int:
    if resolved.device == "cpu":
        return int(system.ram_available_gb * GB * (1 - headroom))
    budgets = []
    for g in resolved.gpus:
        total = g.total_memory_mb * 1024 * 1024
        free = (g.free_memory_mb or g.total_memory_mb) * 1024 * 1024
        budgets.append(min(int(total * (1 - headroom)), free))
    if not budgets:
        return 0
    return sum(budgets) if device_map == "auto" else min(budgets)


def run_preflight(
    cfg: ForgeConfig,
    *,
    system: SystemInfo | None = None,
    dims: ModelDims | None = None,
    model_checks: CheckReport | None = None,
    adapter_attn_support: list[str] | None = None,
    adapter_recommended_attention: str | None = None,
    num_train_examples: int | None = None,
    model_is_remote: bool | None = None,
) -> PreflightResult:
    """Run all checks. Returns the result; callers decide whether to raise (``raise_if_failed``)."""
    out_dir = Path(cfg.output.directory)
    system = system or detect_system(probe_torch=True, disk_path=out_dir)
    report = CheckReport(title="preflight")
    t, q, d = cfg.training, cfg.quantization, cfg.dataset
    notes: list[str] = []

    resolved = resolve_hardware(
        cfg.hardware, system, report, model_attention=adapter_attn_support, recommended_attention=adapter_recommended_attention
    )
    notes.extend(resolved.selection_notes)

    # ---- libraries
    check_versions(report, required_libraries(cfg))

    if d.packing:
        if resolved.attention == "flash_attention_2":
            report.add("packing_attention", "info", "packing with FlashAttention-2: examples are separated through position_ids")
        else:
            report.add(
                "packing_attention", "info",
                f"packing with '{resolved.attention}' attention: a block-diagonal attention mask keeps packed examples from "
                "attending to each other (costs an S x S mask per row; FlashAttention-2 avoids it)",
            )

    # ---- quantization runtime
    if q.enabled:
        if resolved.device != "cuda":
            report.add("quantization", "fail", "bitsandbytes 4/8-bit quantization requires a CUDA GPU", "Disable quantization on CPU")
        elif not module_available("bitsandbytes"):
            report.add("quantization", "fail", "quantization.enabled but 'bitsandbytes' is not installed", "pip install 'forgellm[quant]'")
        else:
            report.add("quantization", "pass", f"{q.bits}-bit {q.quant_type} quantization available")
            low = [g for g in resolved.gpus if g.compute_capability and g.compute_capability < (7, 5)]
            if low:
                report.add("quantization_cc", "warn", f"GPU compute capability {low[0].compute_capability} < 7.5: bitsandbytes may be unsupported")
    if t.optimizer in EIGHT_BIT_OPTIMIZERS and not module_available("bitsandbytes"):
        report.add("optimizer", "fail", f"optimizer '{t.optimizer}' needs bitsandbytes", "pip install 'forgellm[quant]' or use adamw_torch")

    # ---- model-derived checks
    if model_checks is not None:
        report.extend(model_checks)
    if dims is not None:
        if dims.max_position_embeddings and d.max_seq_length > dims.max_position_embeddings:
            report.add(
                "sequence_length",
                "warn" if dims.rope_scaled else "fail",
                f"dataset.max_seq_length={d.max_seq_length} exceeds the model's max_position_embeddings="
                f"{dims.max_position_embeddings}" + (" (rope scaling configured)" if dims.rope_scaled else ""),
                "Lower dataset.max_seq_length or use a model/config with a longer context",
            )
        else:
            report.add("sequence_length", "pass", f"max_seq_length {d.max_seq_length} within model context")
        if resolved.device == "cpu" and dims.n_params > 2_000_000_000:
            report.add("cpu_large_model", "warn", f"training a {dims.n_params / 1e9:.1f}B model on CPU will be extremely slow")

        # ---- memory estimate
        batch = t.per_device_train_batch_size
        budget = memory_budget_bytes(resolved, system, cfg.model.device_map, resolved.profile.vram_headroom_fraction)
        est = estimate_memory(
            dims,
            method=t.method,
            objective=t.objective,
            precision=resolved.precision,
            load_dtype=cfg.model.load_dtype,
            quant_bits=q.bits if q.enabled else None,
            quant_type=q.quant_type,
            double_quant=q.double_quant,
            lora_r=cfg.lora.r,
            batch_size=batch,
            seq_len=d.max_seq_length,
            gradient_checkpointing=t.gradient_checkpointing,
            attention=resolved.attention,
            optimizer=t.optimizer,
            budget_bytes=budget,
        )
        msg = (
            f"estimated {est.total / GB:.1f} GB vs budget {budget / GB:.1f} GB "
            f"({est.ratio:.0%}; {est.confidence} confidence)"
        )
        remedy = (
            "Reduce per_device_train_batch_size / max_seq_length, enable gradient_checkpointing, "
            "use qlora, or an 8-bit optimizer"
        )
        mode = cfg.hardware.memory_check
        if mode == "off":
            report.add("memory", "info", msg + " [memory_check: off]")
        elif est.verdict == "exceeds":
            report.add("memory", "fail" if mode == "enforce" else "warn", "memory estimate EXCEEDS budget: " + msg, remedy, estimate=est.as_gb())
        elif est.verdict == "tight":
            report.add("memory", "warn", "memory estimate is tight: " + msg, remedy, estimate=est.as_gb())
        else:
            report.add("memory", "pass", msg, estimate=est.as_gb())

        ckpt = estimate_checkpoint_bytes(
            dims,
            method=t.method,
            precision=resolved.precision,
            load_dtype=cfg.model.load_dtype,
            lora_r=cfg.lora.r,
            optimizer=t.optimizer,
            with_optimizer=cfg.output.save_optimizer_state,
        )
        n_keep = cfg.output.retention.keep_last or 3
        needed = ckpt * n_keep + int(cfg.hardware.min_free_disk_gb * GB)
    else:
        est, ckpt, needed = None, None, int(cfg.hardware.min_free_disk_gb * GB)
        report.add("memory", "info", "no model dimensions available; memory estimate skipped")

    # ---- disk
    free = system.disk_free_gb
    if free is None:
        free = __import__("shutil").disk_usage(nearest_existing(out_dir)).free / GB
    if free * GB < needed:
        report.add(
            "disk",
            "fail",
            f"only {free:.1f} GB free at {nearest_existing(out_dir)}; need ~{needed / GB:.1f} GB "
            f"(checkpoint ~{(ckpt or 0) / GB:.2f} GB x {cfg.output.retention.keep_last or 3} + {cfg.hardware.min_free_disk_gb:g} GB reserve)",
            "Free disk space, point output.directory elsewhere, or set output.retention.keep_last",
        )
    else:
        report.add("disk", "pass", f"{free:.1f} GB free (need ~{needed / GB:.1f} GB)")

    # ---- batch / dataset size
    eff = t.per_device_train_batch_size * t.gradient_accumulation_steps * max(1, world_size_from_env())
    if num_train_examples is not None and num_train_examples < eff:
        report.add(
            "batch_size",
            "warn",
            f"effective batch size {eff} exceeds the number of training examples ({num_train_examples})",
            "Lower gradient_accumulation_steps or add data",
        )

    # ---- hyperparameter safety heuristics
    lr = t.learning_rate
    if t.method == "full" and lr > 1e-4:
        report.add("learning_rate", "warn", f"learning_rate {lr:g} is high for full fine-tuning (typical 1e-6..5e-5)")
    elif t.method in {"lora", "qlora"} and lr > 1e-3:
        report.add("learning_rate", "warn", f"learning_rate {lr:g} is very high even for LoRA (typical 1e-4..3e-4)")
    elif lr < 1e-7:
        report.add("learning_rate", "warn", f"learning_rate {lr:g} is extremely small")
    if t.method == "qlora" and resolved.precision == "fp32":
        report.add("qlora_precision", "warn", "QLoRA with fp32 compute wastes memory; prefer bf16/fp16")
    if (
        not t.gradient_checkpointing
        and dims is not None
        and d.max_seq_length >= 2048
        and dims.n_params > 1_000_000_000
    ):
        report.add("gradient_checkpointing", "warn", "gradient checkpointing is off for a >1B model with long sequences")
    if cfg.model.trust_remote_code or cfg.tokenizer.trust_remote_code:
        report.add("trust_remote_code", "warn", "trust_remote_code is enabled: remote Python code will be executed. Pin model.revision to a reviewed commit.")
    remote = model_is_remote if model_is_remote is not None else not Path(cfg.model.name_or_path).exists()
    if remote and (cfg.model.revision in (None, "main", "master")):
        report.add("revision_pinning", "warn", "model.revision is not pinned to a tag/commit: runs may not be reproducible", "Set model.revision to a commit hash")

    # ---- distributed
    ws = world_size_from_env()
    if ws > 1 and cfg.distributed.backend == "none":
        report.add("distributed", "fail", f"launched with {ws} processes but distributed.backend is 'none'", "Set distributed.backend: accelerate")
    elif cfg.distributed.backend == "accelerate" and not module_available("accelerate"):
        report.add("distributed", "fail", "distributed.backend 'accelerate' requires the accelerate package", "pip install 'forgellm[train]'")
    elif cfg.distributed.backend == "accelerate" and resolved.device == "cuda" and len(resolved.gpus) < ws:
        report.add("distributed", "fail", f"{ws} processes launched but only {len(resolved.gpus)} GPU(s) selected")
    elif ws > 1:
        report.add("distributed", "pass", f"{ws} processes via accelerate")
    if ws > 1 and cfg.model.device_map == "auto":
        report.add("distributed_device_map", "fail", "model.device_map: auto (model sharding) cannot be combined with multi-process DDP", "Use device_map: single")

    # ---- output dir writable
    probe = nearest_existing(out_dir)
    if not os.access(probe, os.W_OK):
        report.add("output_dir", "fail", f"output directory location {probe} is not writable")

    return PreflightResult(
        report=report,
        system=system,
        resolved=resolved,
        memory=est,
        checkpoint_bytes=ckpt,
        notes=notes,
    )
