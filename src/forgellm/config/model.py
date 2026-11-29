"""Model, tokenizer, quantization and LoRA configuration sections."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, field_validator, model_validator

from forgellm.config.base import StrictModel

Precision = Literal["auto", "bf16", "fp16", "fp32"]
LoadDType = Literal["auto", "fp32", "bf16", "fp16"]


class ModelConfig(StrictModel):
    name_or_path: str = Field(min_length=1, description="HF model id or local directory")
    revision: str | None = Field(default=None, description="Branch, tag or commit hash (pin for reproducibility)")
    trust_remote_code: bool = False
    local_files_only: bool = Field(default=False, description="Offline loading (never touch the network)")
    cache_dir: str | None = None
    load_dtype: LoadDType = Field(
        default="auto",
        description="Stored weight dtype. auto: bf16/fp16 for frozen bases, fp32 master weights for fp16 full FT",
    )
    adapter: str | None = Field(default=None, description="Force a registered model adapter family")
    device_map: Literal["single", "auto"] = Field(
        default="single", description="single: one device per process; auto: shard layers over GPUs"
    )

    @field_validator("name_or_path")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip()


class TokenizerConfig(StrictModel):
    name_or_path: str | None = Field(default=None, description="Defaults to model.name_or_path")
    revision: str | None = None
    trust_remote_code: bool = False
    chat_template: str | None = Field(
        default=None, description="Inline Jinja template or builtin alias ('chatml'); None = use the tokenizer's own"
    )
    chat_template_file: str | None = None
    padding_side: Literal["left", "right"] = "right"
    pad_token: str | None = None
    pad_token_fallback: Literal["eos", "unk", "error"] = "eos"
    add_eos: bool = Field(default=True, description="Append EOS in plain-text (non-chat) encoding")
    add_bos: Literal["auto", "always", "never"] = "auto"
    assistant_mask: Literal["auto", "template_diff", "content_anchor", "generation_markers"] = Field(
        default="auto",
        description="auto: generation markers if the template has them, else template_diff, else content_anchor fallback",
    )

    @model_validator(mode="after")
    def _one_template_source(self) -> TokenizerConfig:
        if self.chat_template and self.chat_template_file:
            raise ValueError("set only one of tokenizer.chat_template and tokenizer.chat_template_file")
        return self


class QuantizationConfig(StrictModel):
    enabled: bool = False
    bits: Literal[4, 8] = 4
    quant_type: Literal["nf4", "fp4"] = "nf4"
    double_quant: bool = True
    compute_dtype: Precision = "auto"
    skip_modules: list[str] = Field(default_factory=list, description="Module names kept unquantized")


class LoRAConfig(StrictModel):
    r: int = Field(default=16, ge=1)
    alpha: int = Field(default=32, ge=1)
    dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    target_modules: list[str] | Literal["auto"] = "auto"
    bias: Literal["none", "all", "lora_only"] = "none"
    use_rslora: bool = False
    use_dora: bool = False
    modules_to_save: list[str] | None = None
