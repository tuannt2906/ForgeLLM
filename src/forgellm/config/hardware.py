"""Hardware configuration section."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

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
    gpu_ids: list[int] | None = None
    memory_check: Literal["enforce", "warn", "off"] = Field(
        default="enforce", description="enforce: fail when the estimate exceeds free VRAM"
    )
    min_free_disk_gb: float = Field(default=2.0, ge=0)
