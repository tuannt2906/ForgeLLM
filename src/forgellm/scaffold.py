"""``finetune init``: turn (model, dataset) into a validated, ready-to-run configuration.

The recommendation is derived from the *detected* hardware and the model's real dimensions (no weights are
loaded): it picks the cheapest method whose memory estimate fits, the largest micro-batch that fits, learning rate,
optimizer and evaluation/save cadence. Every decision is recorded as a note and written into the YAML header, and the
result is validated with the same schema as any config before it is written.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from forgellm.checks import CheckReport
from forgellm.config import ForgeConfig, config_from_dict
from forgellm.config.hardware import HardwareConfig
from forgellm.errors import ConfigError, ModelCompatibilityError
from forgellm.hardware.detect import SystemInfo, detect_system
from forgellm.hardware.memory import GB, MemoryEstimate, ModelDims, estimate_memory
from forgellm.hardware.preflight import memory_budget_bytes
from forgellm.hardware.profiles import resolve_hardware
from forgellm.models.capabilities import ModelCapabilities
from forgellm.utils.imports import module_available

DEFAULT_LR = {
    ("sft", "full"): 1e-5, ("sft", "lora"): 2e-4, ("sft", "qlora"): 2e-4,
    ("cpt", "full"): 2e-5, ("cpt", "lora"): 1e-4, ("cpt", "qlora"): 1e-4,
    ("dpo", "full"): 5e-7, ("dpo", "lora"): 5e-6, ("dpo", "qlora"): 5e-6,
    ("orpo", "full"): 5e-7, ("orpo", "lora"): 8e-6, ("orpo", "qlora"): 8e-6,
    ("kto", "full"): 5e-7, ("kto", "lora"): 5e-6, ("kto", "qlora"): 5e-6,
}
FORMAT_FOR = {"sft": None, "cpt": "text", "dpo": "preference", "orpo": "preference", "kto": "kto"}


@dataclass
class Recommendation:
    method: str
    per_device_batch: int
    grad_accum: int
    gradient_checkpointing: bool
    learning_rate: float
    optimizer: str
    fits: bool
    estimate: MemoryEstimate | None
    notes: list[str] = field(default_factory=list)


def recommend_training(
    dims: ModelDims,
    caps: ModelCapabilities,
    *,
    budget_bytes: int,
    seq_len: int,
    precision: str,
    attention: str,
    objective: str = "sft",
    method: str = "auto",
    bnb_available: bool = False,
    cuda: bool = False,
    target_effective_batch: int = 16,
    lora_r: int = 16,
) -> Recommendation:
    """Pure function: cheapest method + largest micro-batch whose estimate "fits" the memory budget."""
    notes: list[str] = []
    if method != "auto":
        candidates = [method]
    else:
        candidates = ["lora", "qlora"]  # full fine-tuning is never chosen implicitly
    allowed = [m for m in candidates if m in caps.training_methods]
    if not allowed:
        raise ModelCompatibilityError(f"model family '{caps.family}' declares no support for methods {candidates}")
    gc = dims.n_params > 1_000_000_000 or seq_len >= 2048
    if gc:
        notes.append("gradient checkpointing on (model >1B parameters or sequence >= 2048)")

    def estimate(m: str, bs: int) -> MemoryEstimate:
        return estimate_memory(
            dims, method=m, objective=objective, precision=precision, quant_bits=4 if m == "qlora" else None,
            lora_r=lora_r, batch_size=bs, seq_len=seq_len, gradient_checkpointing=gc, attention=attention,
            optimizer="paged_adamw_8bit" if (m == "qlora" or (m == "full" and bnb_available and cuda)) else "adamw_torch",
            budget_bytes=budget_bytes,
        )

    chosen: tuple[str, int, MemoryEstimate] | None = None
    for m in allowed:
        if m == "qlora" and not (bnb_available and cuda):
            notes.append("qlora skipped: needs a CUDA GPU and the optional bitsandbytes package (pip install 'forgellm[quant]')")
            continue
        for bs in (8, 4, 2, 1):
            e = estimate(m, bs)
            if e.verdict == "fits":
                chosen = (m, bs, e)
                break
        if chosen:
            break
        notes.append(f"{m}: no micro-batch (8..1) fits the {budget_bytes / GB:.1f} GB budget at seq {seq_len}")
    fits = chosen is not None
    if chosen is None:
        usable = [m for m in allowed if not (m == "qlora" and not (bnb_available and cuda))] or allowed[:1]
        frugal = usable[-1]  # the most memory-frugal candidate we are allowed to use
        chosen = (frugal, 1, estimate(frugal, 1))
        notes.append(
            f"WARNING: even {frugal} with micro-batch 1 is '{chosen[2].verdict}' ({chosen[2].total / GB:.1f} GB vs "
            f"{budget_bytes / GB:.1f} GB). Lower dataset.max_seq_length, use a smaller model or a larger GPU."
        )
    sel, bs, est = chosen
    notes.append(f"method '{sel}', micro-batch {bs}: estimate {est.total / GB:.1f} GB of {budget_bytes / GB:.1f} GB budget ({est.verdict})")
    optimizer = "paged_adamw_8bit" if (sel == "qlora" or (sel == "full" and bnb_available and cuda)) else "adamw_torch"
    return Recommendation(
        method=sel, per_device_batch=bs, grad_accum=max(1, target_effective_batch // bs), gradient_checkpointing=gc,
        learning_rate=DEFAULT_LR.get((objective, sel), 2e-4), optimizer=optimizer, fits=fits, estimate=est, notes=notes,
    )


def resolve_revision(model: str, revision: str | None, *, offline: bool) -> tuple[str | None, str | None]:
    """Pin a Hub model to a commit hash (reproducibility). Local directories need no revision."""
    if Path(model).exists() or offline:
        return revision, None
    try:
        from huggingface_hub import HfApi

        sha = HfApi().model_info(model, revision=revision or "main").sha
    except Exception as exc:
        return revision or "main", f"could not resolve a commit hash for {model} ({type(exc).__name__}): pin model.revision yourself"
    return sha, f"model.revision pinned to commit {str(sha)[:12]}"


def count_jsonl_rows(path: str) -> int | None:
    p = Path(path)
    if "://" in path or p.suffix.lower() not in {".jsonl", ".ndjson"} or not p.is_file():
        return None
    with open(p, "rb") as fh:
        return sum(1 for line in fh if line.strip())


def _slug(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(text.rstrip("/\\")).name or text).strip("_.-")
    return s or "run"


def build_config(
    *,
    model: str,
    train: str,
    data_format: str = "chat",
    validation: str | None = None,
    test: str | None = None,
    objective: str = "sft",
    method: str = "auto",
    name: str | None = None,
    seq_len: int = 2048,
    revision: str | None = None,
    pin_revision: bool = True,
    offline: bool = False,
    trust_remote_code: bool = False,
    output_dir: str | None = None,
    system: SystemInfo | None = None,
) -> tuple[dict[str, Any], Recommendation, ForgeConfig, list[str]]:
    """Return ``(config_dict, recommendation, validated_config, notes)``; raises on an invalid result."""
    from forgellm.models.inspection import inspect_model

    expected = FORMAT_FOR.get(objective, "chat")
    if expected is not None and data_format != expected:
        raise ConfigError(f"objective '{objective}' needs --format {expected} (got '{data_format}')")
    if expected is None and data_format not in {"chat", "instruction", "prompt_completion"}:
        raise ConfigError(f"objective 'sft' needs --format chat | instruction | prompt_completion (got '{data_format}')")

    system = system or detect_system(probe_torch=True, disk_path=".")
    notes: list[str] = []
    rep = inspect_model(model, revision=revision, trust_remote_code=trust_remote_code, local_files_only=offline, validate=True,
                        with_tokenizer=True)
    if not rep.checks.ok or rep.dims is None or rep.capabilities is None:
        raise ModelCompatibilityError("cannot build a configuration for this model:\n" + (rep.checks.format_failures() or rep.resolution_reason))
    caps, dims = rep.capabilities, rep.dims
    if rep.support_level == "generic_unvalidated":
        notes.append("model family is NOT validated (generic causal-LM adapter): run a short smoke train first")

    hw_report = CheckReport()
    resolved = resolve_hardware(HardwareConfig(), system, hw_report, model_attention=list(caps.attn_implementations),
                                recommended_attention=caps.recommended_attention)
    if not hw_report.ok:
        notes.append(
            "hardware is not usable as configured on THIS machine (" + hw_report.format_failures() + "). The config keeps "
            "hardware.profile: auto so it stays portable; fix the environment (e.g. install a CUDA build of PyTorch) or set "
            "hardware.profile: cpu_test for tiny models."
        )
    budget = memory_budget_bytes(resolved, system, "single", resolved.profile.vram_headroom_fraction)
    seq = min(seq_len, dims.max_position_embeddings or seq_len)
    if seq < seq_len:
        notes.append(f"max_seq_length capped to the model context ({seq})")
    rec = recommend_training(
        dims, caps, budget_bytes=budget, seq_len=seq, precision=resolved.precision, attention=resolved.attention,
        objective=objective, method=method, bnb_available=module_available("bitsandbytes"), cuda=resolved.device == "cuda",
    )
    notes = [*rec.notes, *notes]
    if resolved.device == "cpu":
        notes.append("no usable GPU detected: this configuration is only practical for tiny models")

    rev = revision
    if pin_revision:
        rev, rev_note = resolve_revision(model, revision, offline=offline)
        if rev_note:
            notes.append(rev_note)

    has_template = bool(rep.tokenizer and rep.tokenizer.get("has_chat_template"))
    tokenizer: dict[str, Any] = {}
    if data_format == "chat" and not has_template:
        tokenizer["chat_template"] = "chatml"
        notes.append("tokenizer has no chat template: tokenizer.chat_template: chatml was added (new special tokens have untrained embeddings)")
    elif data_format in {"instruction", "prompt_completion"} and not has_template:
        notes.append("tokenizer has no chat template: dataset.prompt_mode: plain was set")

    exp_name = _slug(name or model)
    n_rows = count_jsonl_rows(train)
    val_split = 0.0 if validation else 0.05
    steps_per_epoch = None
    if n_rows:
        n_train = int(n_rows * (1 - val_split))
        steps_per_epoch = max(1, math.ceil(n_train / (rec.per_device_batch * rec.grad_accum)))
        notes.append(f"{n_rows} training rows -> about {steps_per_epoch} optimizer steps per epoch")
    cadence = max(1, min(200, steps_per_epoch or 200))

    dataset: dict[str, Any] = {"format": data_format, "train_path": train, "max_seq_length": seq}
    if validation:
        dataset["validation_path"] = validation
    else:
        dataset["validation_split"] = val_split
        notes.append("no validation file given: 5% of the training data is held out by a deterministic content hash")
    if test:
        dataset["test_path"] = test
    if data_format in {"instruction", "prompt_completion"} and not has_template:
        dataset["prompt_mode"] = "plain"

    cfg: dict[str, Any] = {
        "experiment": {"name": exp_name, "seed": 42},
        "hardware": {"profile": "auto", "precision": "auto", "attention": "auto", "memory_check": "enforce"},
        "model": {"name_or_path": model, "revision": rev, "trust_remote_code": trust_remote_code, "local_files_only": offline},
        "tokenizer": tokenizer,
        "dataset": dataset,
        "training": {
            "objective": objective, "method": rec.method, "epochs": 3, "learning_rate": rec.learning_rate,
            "per_device_train_batch_size": rec.per_device_batch, "gradient_accumulation_steps": rec.grad_accum,
            "gradient_checkpointing": rec.gradient_checkpointing, "optimizer": rec.optimizer, "warmup_ratio": 0.03,
            "lr_scheduler": "cosine", "eval_strategy": "steps", "eval_steps": cadence, "logging_steps": 10,
        },
        "evaluation": {"enabled": True, "num_samples": 3, "compare_with_base": True},
        "output": {
            "directory": output_dir or f"outputs/{exp_name}", "save_strategy": "steps", "save_steps": cadence,
            "retention": {"keep_last": 3, "keep_best": True},
            "export_on_finish": ["full"] if rec.method == "full" else ["adapter"],
        },
    }
    if rec.method in {"lora", "qlora"}:
        cfg["lora"] = {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": "auto"}
    if rec.method == "qlora":
        cfg["quantization"] = {"enabled": True, "bits": 4, "quant_type": "nf4", "double_quant": True}
    if cfg["model"]["revision"] is None:
        cfg["model"].pop("revision")
    if not cfg["tokenizer"]:
        cfg.pop("tokenizer")
    validated = config_from_dict(cfg)  # the generated file is guaranteed to pass the same validation as any config
    return cfg, rec, validated, notes


def render_yaml(cfg: dict[str, Any], notes: list[str], *, model: str) -> str:
    header = [
        f"# Generated by `finetune init` for {model}.",
        "# Decisions (derived from the detected hardware and the model's real dimensions; estimates are LOW confidence):",
        *[f"#  - {n}" for n in notes],
        "# Next: finetune train -c <this file> --dry-run   (then without --dry-run)",
        "",
    ]
    return "\n".join(header) + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
