"""Hardware profiles (data, not code) and resolution of precision / attention / device.

The core never branches on a GPU model. A profile only states *preferences*; the
resolver checks them against what was actually detected and reports every conflict.
Explicit user choices that the hardware cannot honour are **failures**, never silent downgrades.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from forgellm.checks import CheckReport, Status
from forgellm.config.hardware import BUILTIN_PROFILES, HardwareConfig
from forgellm.errors import ConfigError
from forgellm.hardware.detect import GPUInfo, SystemInfo
from forgellm.utils.imports import module_available

PrecisionName = Literal["bf16", "fp16", "fp32"]


class HardwareProfile(BaseModel):
    name: str
    description: str = ""
    device: Literal["cuda", "cpu"] = "cuda"
    min_vram_gb: float = Field(default=0.0, ge=0)
    preferred_precision: PrecisionName = "bf16"
    fallback_precisions: list[PrecisionName] = Field(default=["fp16", "fp32"])
    attention_priority: list[Literal["flash_attention_2", "sdpa", "eager"]] = Field(
        default=["flash_attention_2", "sdpa", "eager"]
    )
    tf32: bool = True
    vram_headroom_fraction: float = Field(default=0.10, ge=0.0, lt=0.9)
    dataloader_workers: int = Field(default=0, ge=0)
    match_gpu_names: list[str] = Field(default_factory=list)


_BUILTIN: dict[str, HardwareProfile] = {
    "a100_80gb": HardwareProfile(
        name="a100_80gb",
        description="NVIDIA A100 80GB reference profile: prefer BF16 + FlashAttention-2 -> SDPA.",
        device="cuda",
        min_vram_gb=70.0,
        preferred_precision="bf16",
        fallback_precisions=["fp16", "fp32"],
        attention_priority=["flash_attention_2", "sdpa", "eager"],
        tf32=True,
        vram_headroom_fraction=0.08,
        dataloader_workers=4,
        match_gpu_names=["A100"],
    ),
    "generic_cuda": HardwareProfile(
        name="generic_cuda",
        description="Any CUDA GPU: BF16 when supported, otherwise FP16; SDPA preferred.",
        device="cuda",
        preferred_precision="bf16",
        fallback_precisions=["fp16", "fp32"],
        attention_priority=["flash_attention_2", "sdpa", "eager"],
        tf32=True,
        vram_headroom_fraction=0.12,
        dataloader_workers=2,
    ),
    "cpu_test": HardwareProfile(
        name="cpu_test",
        description="CPU-only profile for tests and tiny models. Never use for real training.",
        device="cpu",
        preferred_precision="fp32",
        fallback_precisions=[],
        attention_priority=["sdpa", "eager"],
        tf32=False,
        vram_headroom_fraction=0.20,
        dataloader_workers=0,
    ),
}


def builtin_profiles() -> dict[str, HardwareProfile]:
    return {k: v.model_copy(deep=True) for k, v in _BUILTIN.items()}


def load_profile_file(path: str | Path) -> dict[str, HardwareProfile]:
    """Load one profile (mapping with ``name``) or several (``profiles:`` list) from YAML."""
    try:
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read hardware profile file {path}: {exc}") from exc
    items: list[Any] = list(raw["profiles"]) if isinstance(raw, dict) and raw.get("profiles") else [raw]
    out: dict[str, HardwareProfile] = {}
    for item in items:
        try:
            p = HardwareProfile.model_validate(item)
        except Exception as exc:
            raise ConfigError(f"invalid hardware profile in {path}: {exc}") from exc
        out[p.name] = p
    return out


class ResolvedHardware(BaseModel):
    profile: HardwareProfile
    device: Literal["cuda", "cpu"]
    gpus: list[GPUInfo] = Field(default_factory=list)
    precision: PrecisionName
    attention: Literal["flash_attention_2", "sdpa", "eager"]
    tf32: bool
    selection_notes: list[str] = Field(default_factory=list)

    @property
    def gpu_indices(self) -> list[int]:
        return [g.index for g in self.gpus]

    @property
    def min_vram_gb(self) -> float | None:
        return min((g.total_gb for g in self.gpus), default=None)


def select_profile(cfg: HardwareConfig, system: SystemInfo) -> HardwareProfile:
    profiles = builtin_profiles()
    if cfg.profile_path:
        profiles.update(load_profile_file(cfg.profile_path))
    if cfg.profile != "auto":
        if cfg.profile not in profiles:
            raise ConfigError(
                f"unknown hardware profile '{cfg.profile}'",
                issues=[f"available: {sorted(profiles)}; built-in: {list(BUILTIN_PROFILES)}"],
            )
        return profiles[cfg.profile]
    if cfg.device == "cpu" or not system.has_cuda_gpu:
        return profiles["cpu_test"]
    for p in profiles.values():
        if p.device == "cuda" and p.match_gpu_names:
            for g in system.gpus:
                if any(n.lower() in g.name.lower() for n in p.match_gpu_names) and g.total_gb >= p.min_vram_gb:
                    return p
    return profiles["generic_cuda"]


def _precision_supported(prec: str, device: str, gpus: list[GPUInfo]) -> tuple[bool, str]:
    if prec == "fp32":
        return True, ""
    if device == "cpu":
        if prec == "bf16":
            return True, "bf16 on CPU is supported but slow"
        return False, "fp16 is not supported for training on CPU"
    for g in gpus:
        if prec == "bf16" and g.supports_bf16 is False:
            return False, f"GPU {g.index} ({g.name}, cc {g.compute_capability}) has no native bf16 (needs cc >= 8.0)"
    return True, ""


def resolve_hardware(
    cfg: HardwareConfig,
    system: SystemInfo,
    report: CheckReport | None = None,
    *,
    model_attention: list[str] | None = None,
    recommended_attention: str | None = None,
) -> ResolvedHardware:
    """Resolve profile, device, precision and attention. Conflicts are added to ``report``.

    ``model_attention`` (the attention backends the model family supports) restricts ``attention: auto`` to the
    intersection with the profile's priority list; ``recommended_attention`` (e.g. eager for Gemma 2) is tried first.
    """
    report = report if report is not None else CheckReport(title="hardware")
    profile = select_profile(cfg, system)
    notes: list[str] = [f"profile '{profile.name}' ({'auto-selected' if cfg.profile == 'auto' else 'explicit'})"]

    # ---- device
    want = cfg.device if cfg.device != "auto" else profile.device
    device: Literal["cuda", "cpu"] = "cuda" if want == "cuda" else "cpu"
    gpus: list[GPUInfo] = []
    if device == "cuda":
        if not system.has_cuda_gpu:
            report.add(
                "device",
                "fail",
                f"profile '{profile.name}' needs a CUDA GPU but none was detected",
                "Run `finetune doctor`; use hardware.profile: cpu_test (tiny models only) or fix the driver/CUDA install",
            )
        elif system.torch_version is not None and system.torch_cuda_available is False:
            gpus = list(system.gpus)  # still used for precision/profile diagnostics below
            report.add(
                "device",
                "fail",
                f"{system.gpu_count} NVIDIA GPU(s) detected but PyTorch ({system.torch_version}) has no CUDA support",
                "Install a CUDA build of PyTorch matching your driver (see docs/installation)",
            )
        else:
            by_idx = {g.index: g for g in system.gpus}
            if cfg.gpu_ids is not None:
                ids = list(cfg.gpu_ids)
            else:
                ids = sorted(by_idx)
                if cfg.gpu_selection == "most_free":
                    ids = sorted(by_idx, key=lambda i: (-(by_idx[i].free_memory_mb or 0), i))
                if cfg.num_gpus is not None:
                    if cfg.num_gpus > len(ids):
                        report.add("device", "fail", f"hardware.num_gpus={cfg.num_gpus} but only {len(ids)} GPU(s) detected")
                    ids = ids[: cfg.num_gpus]
            missing = [i for i in ids if i not in by_idx]
            if missing:
                report.add("device", "fail", f"hardware.gpu_ids {missing} not present (detected {sorted(by_idx)})")
            gpus = [by_idx[i] for i in ids if i in by_idx]
            for g in gpus:  # other processes already hold memory on this GPU: say so (the budget uses *free* memory)
                if g.free_memory_mb is not None and g.free_memory_mb < 0.9 * g.total_memory_mb:
                    report.add(
                        f"gpu_busy.{g.index}", "warn",
                        f"GPU {g.index} ({g.name}) has only {g.free_memory_mb / 1024:.1f} of {g.total_gb:.1f} GB free: another process is using it",
                        "Pick other GPUs (hardware.gpu_selection: most_free / gpu_ids) or stop the other process",
                    )
            report.add("device", "pass", f"using {len(gpus)} GPU(s): " + ", ".join(f"{g.index}:{g.name}" for g in gpus))
    else:
        report.add("device", "info" if profile.device == "cpu" else "warn", "running on CPU")

    # ---- profile expectations
    if gpus and profile.min_vram_gb:
        low = [g for g in gpus if g.total_gb < profile.min_vram_gb]
        if low:
            status: Status = "fail" if cfg.memory_check == "enforce" else "warn"
            report.add(
                "profile_expectation",
                status,
                f"profile '{profile.name}' expects >= {profile.min_vram_gb:g} GB VRAM per GPU; "
                f"found {', '.join(f'{g.name} {g.total_gb:.0f} GB' for g in low)}",
                "Use hardware.profile: auto or generic_cuda for this GPU",
            )
    if gpus and profile.match_gpu_names:
        if not any(any(n.lower() in g.name.lower() for n in profile.match_gpu_names) for g in gpus):
            report.add(
                "profile_match",
                "warn",
                f"profile '{profile.name}' targets {profile.match_gpu_names} but detected {[g.name for g in gpus]}",
            )

    # ---- precision
    candidates: list[PrecisionName] = [profile.preferred_precision, *profile.fallback_precisions]
    precision: PrecisionName
    if cfg.precision == "auto":
        precision = "fp32"
        for cand in candidates:
            ok, why = _precision_supported(cand, device, gpus)
            if ok:
                precision = cand
                if cand != profile.preferred_precision:
                    notes.append(f"precision {profile.preferred_precision} unavailable, using {cand}")
                break
            notes.append(f"precision {cand} skipped: {why}")
        report.add("precision", "pass", f"precision resolved to {precision} (auto)")
    else:
        precision = cfg.precision
        ok, why = _precision_supported(precision, device, gpus)
        if not ok:
            report.add(
                "precision",
                "fail",
                f"hardware.precision '{precision}' is not supported: {why}",
                "Set hardware.precision: auto (or fp16/fp32) - it will not be downgraded silently",
            )
        else:
            report.add("precision", "warn" if why else "pass", why or f"precision {precision}")

    # ---- attention
    def usable(impl: str) -> tuple[bool, str]:
        if impl == "flash_attention_2":
            if device != "cuda":
                return False, "FlashAttention-2 needs CUDA"
            if not module_available("flash_attn"):
                return False, "package 'flash-attn' is not installed"
            if any(g.supports_flash_attention is False for g in gpus):
                return False, "GPU compute capability < 8.0"
            if precision == "fp32":
                return False, "FlashAttention-2 needs bf16/fp16"
            return True, ""
        return True, ""

    attention: Literal["flash_attention_2", "sdpa", "eager"] = "eager"
    if cfg.attention == "auto":
        order: list[str] = list(profile.attention_priority)
        if recommended_attention in order:
            order.remove(recommended_attention)
            order.insert(0, recommended_attention)  # the family's recommendation beats the profile's preference
        chosen: str | None = None
        for impl in order:
            if model_attention is not None and impl not in model_attention:
                notes.append(f"attention {impl} skipped: not supported by the model family")
                continue
            ok, why = usable(impl)
            if ok:
                chosen = impl
                break
            notes.append(f"attention {impl} skipped: {why}")
        if chosen is None:
            report.add(
                "attention",
                "fail",
                f"no attention backend satisfies both the hardware profile {profile.attention_priority} and the model "
                f"family ({model_attention})",
                "Install the missing component or choose a model family/profile with a common backend",
            )
        else:
            attention = chosen  # type: ignore[assignment]
            report.add("attention", "pass", f"attention backend resolved to {attention} (auto)"
                       + ("; recommended by the model family" if chosen == recommended_attention else ""))
    else:
        attention = cfg.attention
        ok, why = usable(attention)
        if not ok:
            report.add(
                "attention",
                "fail",
                f"hardware.attention '{attention}' is unavailable: {why}",
                "Set hardware.attention: auto (falls back to sdpa) or install the missing component",
            )
        elif model_attention is not None and attention not in model_attention:
            report.add(
                "attention",
                "fail",
                f"hardware.attention '{attention}' is not supported by the model family (supported: {model_attention})",
                "Set hardware.attention: auto or one of the supported backends",
            )
        else:
            report.add("attention", "pass", f"attention backend {attention}")

    return ResolvedHardware(
        profile=profile,
        device=device,
        gpus=gpus,
        precision=precision,
        attention=attention,
        tf32=profile.tf32 and device == "cuda",
        selection_notes=notes,
    )
