"""Hardware configuration section."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from forgellm.config.base import StrictModel
from forgellm.config.model import Precision

BUILTIN_PROFILES = ("auto", "a100_80gb", "generic_cuda", "cpu_test")
AttentionImpl = Literal["auto", "flash_attention_2", "sdpa", "eager"]


class HardwareConfig(StrictModel):
    profile: str = Field(default="auto", description="auto | a100_80gb | generic_cuda | cpu_test | custom name")
    profile_path: str | None = Field(default=None, description="YAML file defining/overriding a profile")
    precision: Precision = "auto"
    attention: AttentionImpl = "auto"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    gpu_ids: list[int] | None = Field(default=None, description="Explicit GPU indices to use (overrides num_gpus/gpu_selection)")
    num_gpus: int | None = Field(default=None, ge=1, description="Use this many GPUs (default: all detected)")
    gpu_selection: Literal["index", "most_free"] = Field(
        default="index", description="Which GPUs to take when not listed in gpu_ids: lowest indices, or those with the most free VRAM"
    )
    memory_check: Literal["enforce", "warn", "off"] = Field(
        default="enforce", description="enforce: fail when the estimate exceeds free VRAM"
    )
    min_free_disk_gb: float = Field(default=2.0, ge=0)

    @model_validator(mode="after")
    def _gpu_selection(self) -> HardwareConfig:
        if self.gpu_ids is not None and self.num_gpus is not None and len(self.gpu_ids) != self.num_gpus:
            raise ValueError(f"hardware.num_gpus ({self.num_gpus}) disagrees with hardware.gpu_ids ({self.gpu_ids})")
        if self.gpu_ids is not None and len(set(self.gpu_ids)) != len(self.gpu_ids):
            raise ValueError("hardware.gpu_ids contains duplicates")
        return self
