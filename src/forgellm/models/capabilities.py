"""Declarative model capabilities (data, not code).

A capability declaration says what a family is *expected* to support. It is **not** proof:
``validation`` stays ``"declared"`` until a structural check (``inspect-model --validate`` or the
test-suite's tiny-model validation) has actually been executed for a concrete configuration.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class TokenizerRequirements(BaseModel):
    needs_fast: bool = True
    pad_token_fallback: Literal["eos", "unk", "error"] = "eos"
    padding_side: Literal["left", "right"] = "right"
    notes: list[str] = Field(default_factory=list)


class ChatTemplateRequirements(BaseModel):
    required_for_chat: bool = True
    notes: list[str] = Field(default_factory=list)


class ModelCapabilities(BaseModel):
    family: str
    display_name: str
    tier: Literal[1, 2, 3] = 1
    model_types: list[str]
    task_types: list[str] = Field(default=["causal_lm"])
    training_methods: list[Literal["full", "lora", "qlora"]] = Field(default=["full", "lora", "qlora"])
    objectives: list[Literal["sft", "cpt", "dpo", "orpo", "kto"]] = Field(
        default=["sft", "cpt", "dpo", "orpo", "kto"]
    )
    precisions: list[Literal["bf16", "fp16", "fp32"]] = Field(default=["bf16", "fp16", "fp32"])
    quantization_bits: list[Literal[4, 8]] = Field(default=[4, 8])
    lora_target_modules: list[str] = Field(default_factory=list)
    attn_implementations: list[Literal["flash_attention_2", "sdpa", "eager"]] = Field(
        default=["flash_attention_2", "sdpa", "eager"]
    )
    recommended_attention: str | None = None
    tokenizer: TokenizerRequirements = Field(default_factory=TokenizerRequirements)
    chat_template: ChatTemplateRequirements = Field(default_factory=ChatTemplateRequirements)
    special_loading: list[str] = Field(default_factory=list)
    remote_code: Literal["never", "sometimes", "required"] = "never"
    min_transformers: str | None = None
    notes: list[str] = Field(default_factory=list)
    validation: Literal["declared", "generic_unvalidated", "unsupported"] = "declared"
