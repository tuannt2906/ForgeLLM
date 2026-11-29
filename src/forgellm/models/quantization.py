"""QuantizationAdapter: bitsandbytes 4/8-bit configuration (NF4, double quantization, compute dtype)."""

from __future__ import annotations

from typing import Any

from forgellm.config.model import QuantizationConfig
from forgellm.errors import PreflightError
from forgellm.utils.imports import module_available, package_version, require


class QuantizationAdapter:
    """Builds the quantization config and verifies the runtime can honour it."""

    def __init__(self, cfg: QuantizationConfig, compute_precision: str) -> None:
        self.cfg = cfg
        self.compute_precision = compute_precision if cfg.compute_dtype == "auto" else cfg.compute_dtype

    def verify_runtime(self) -> None:
        if not module_available("bitsandbytes"):
            raise PreflightError("quantization requires 'bitsandbytes' (pip install 'forgellm[quant]')")
        torch = require("torch", extra="train", purpose="Quantization")
        if not torch.cuda.is_available():
            raise PreflightError("bitsandbytes quantization requires a CUDA GPU (torch.cuda.is_available() is False)")

    def build(self) -> Any:
        self.verify_runtime()
        transformers = require("transformers", extra="train", purpose="Quantization")
        torch = require("torch", extra="train", purpose="Quantization")
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[self.compute_precision]
        c = self.cfg
        if c.bits == 4:
            return transformers.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=c.quant_type,
                bnb_4bit_use_double_quant=c.double_quant,
                bnb_4bit_compute_dtype=dtype,
                llm_int8_skip_modules=c.skip_modules or None,
            )
        return transformers.BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=c.skip_modules or None)

    def describe(self) -> dict[str, Any]:
        c = self.cfg
        return {
            "bits": c.bits,
            "quant_type": c.quant_type if c.bits == 4 else None,
            "double_quant": c.double_quant if c.bits == 4 else None,
            "compute_dtype": self.compute_precision,
            "bitsandbytes": package_version("bitsandbytes"),
        }
