"""Training and distributed configuration sections."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, field_validator, model_validator

from forgellm.config.base import StrictModel

Objective = Literal["sft", "cpt", "dpo", "orpo", "kto"]
Method = Literal["full", "lora", "qlora"]

OPTIMIZERS = {
    "adamw_torch",
    "adamw_torch_fused",
    "adamw_8bit",
    "paged_adamw_8bit",
    "paged_adamw_32bit",
    "adafactor",
    "sgd",
    "lion_8bit",
}
EIGHT_BIT_OPTIMIZERS = {"adamw_8bit", "paged_adamw_8bit", "lion_8bit"}


class EarlyStoppingConfig(StrictModel):
    enabled: bool = False
    patience: int = Field(default=3, ge=1)
    threshold: float = Field(default=0.0, ge=0.0)
    metric: str = "eval_loss"
    greater_is_better: bool = False


class PreferenceConfig(StrictModel):
    beta: float = Field(default=0.1, gt=0)
    loss_type: str | None = Field(default=None, description="TRL loss variant (DPO/KTO); None = TRL default")
    max_prompt_length: int | None = Field(default=None, ge=1)
    label_smoothing: float = Field(default=0.0, ge=0.0, lt=0.5)
    desirable_weight: float = Field(default=1.0, gt=0)
    undesirable_weight: float = Field(default=1.0, gt=0)
    precompute_ref_log_probs: bool = False


class TrainingConfig(StrictModel):
    objective: Objective = "sft"
    method: Method
    epochs: float = Field(default=3.0, gt=0)
    max_steps: int | None = Field(default=None, ge=1, description="Overrides epochs when set")
    learning_rate: float = Field(gt=0)
    per_device_train_batch_size: int = Field(default=1, ge=1)
    per_device_eval_batch_size: int | None = Field(default=None, ge=1)
    gradient_accumulation_steps: int = Field(default=1, ge=1)
    gradient_checkpointing: bool = False
    warmup_ratio: float = Field(default=0.03, ge=0.0, lt=1.0)
    warmup_steps: int | None = Field(default=None, ge=0, description="Overrides warmup_ratio when set")
    weight_decay: float = Field(default=0.0, ge=0.0)
    lr_scheduler: Literal[
        "linear",
        "cosine",
        "cosine_with_restarts",
        "polynomial",
        "constant",
        "constant_with_warmup",
        "inverse_sqrt",
    ] = "cosine"
    optimizer: str = "adamw_torch"
    max_grad_norm: float = Field(default=1.0, ge=0.0)
    eval_strategy: Literal["no", "steps", "epoch"] = "no"
    eval_steps: int | None = Field(default=None, ge=1)
    logging_steps: int = Field(default=10, ge=1)
    early_stopping: EarlyStoppingConfig = Field(default_factory=EarlyStoppingConfig)
    preference: PreferenceConfig = Field(default_factory=PreferenceConfig)
    dataloader_num_workers: int = Field(default=0, ge=0)
    stop_on_nonfinite: bool = True
    deterministic: bool = False
    group_by_length: bool = False

    @field_validator("optimizer")
    @classmethod
    def _optimizer_known(cls, v: str) -> str:
        if v not in OPTIMIZERS:
            raise ValueError(f"unknown optimizer '{v}'. Supported: {sorted(OPTIMIZERS)}")
        return v

    @model_validator(mode="after")
    def _eval(self) -> TrainingConfig:
        if self.eval_strategy == "steps" and self.eval_steps is None:
            raise ValueError("training.eval_steps is required when eval_strategy is 'steps'")
        return self

    @property
    def effective_batch_size_per_device(self) -> int:
        return self.per_device_train_batch_size * self.gradient_accumulation_steps


class DistributedConfig(StrictModel):
    backend: Literal["none", "accelerate", "deepspeed", "fsdp"] = "none"
    ddp_find_unused_parameters: bool = False
    ddp_timeout_s: int = Field(default=1800, ge=60)

    @field_validator("backend")
    @classmethod
    def _planned(cls, v: str) -> str:
        if v in {"deepspeed", "fsdp"}:
            raise ValueError(
                f"distributed.backend '{v}' is reserved for a future release and is not implemented in v0.1. "
                "Use 'accelerate' (single/multi-GPU DDP) or 'none'."
            )
        return v
