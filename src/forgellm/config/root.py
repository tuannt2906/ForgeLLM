"""Root configuration object with cross-section validation."""

from __future__ import annotations

from typing import Any

from pydantic import Field, model_validator

from forgellm import CONFIG_SCHEMA_VERSION
from forgellm.config.base import StrictModel
from forgellm.config.dataset import DatasetConfig
from forgellm.config.hardware import HardwareConfig
from forgellm.config.model import LoRAConfig, ModelConfig, QuantizationConfig, TokenizerConfig
from forgellm.config.runtime import (
    EvaluationConfig,
    ExperimentConfig,
    OutputConfig,
    StorageConfig,
    TrackingConfig,
)
from forgellm.config.training import DistributedConfig, TrainingConfig
from forgellm.utils.hashing import sha256_obj

OBJECTIVE_FORMATS: dict[str, set[str]] = {
    "sft": {"chat", "instruction", "prompt_completion"},
    "cpt": {"text"},
    "dpo": {"preference"},
    "orpo": {"preference"},
    "kto": {"kto"},
}


class ForgeConfig(StrictModel):
    """The complete, validated configuration of a ForgeLLM run."""

    schema_version: int = CONFIG_SCHEMA_VERSION
    experiment: ExperimentConfig
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    model: ModelConfig
    tokenizer: TokenizerConfig = Field(default_factory=TokenizerConfig)
    dataset: DatasetConfig
    training: TrainingConfig
    lora: LoRAConfig = Field(default_factory=LoRAConfig)
    quantization: QuantizationConfig = Field(default_factory=QuantizationConfig)
    distributed: DistributedConfig = Field(default_factory=DistributedConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    output: OutputConfig

    @model_validator(mode="after")
    def _cross_validate(self) -> ForgeConfig:
        issues: list[str] = []
        t, q, d = self.training, self.quantization, self.dataset

        if self.schema_version != CONFIG_SCHEMA_VERSION:
            issues.append(
                f"schema_version {self.schema_version} is not supported (this release reads {CONFIG_SCHEMA_VERSION})"
            )

        # method <-> quantization
        if t.method == "qlora" and not q.enabled:
            issues.append("training.method 'qlora' requires quantization.enabled: true")
        if t.method == "lora" and q.enabled:
            issues.append(
                "quantization.enabled is true but training.method is 'lora'; use method 'qlora' for a quantized base"
            )
        if t.method == "full" and q.enabled:
            issues.append("full fine-tuning cannot use quantization (set quantization.enabled: false)")

        # objective <-> dataset format
        allowed = OBJECTIVE_FORMATS[t.objective]
        if d.format not in allowed:
            issues.append(
                f"training.objective '{t.objective}' needs dataset.format in {sorted(allowed)}, got '{d.format}'"
            )
        if t.objective in {"dpo", "orpo", "kto"} and d.packing:
            issues.append("dataset.packing is not supported for preference objectives")

        # streaming
        if d.streaming and t.max_steps is None:
            issues.append("dataset.streaming: true requires training.max_steps (stream length is unknown)")

        # evaluation data
        if t.eval_strategy != "no" and not d.has_validation:
            issues.append(
                "training.eval_strategy is enabled but no validation data is configured "
                "(set dataset.validation_path or dataset.validation_split)"
            )

        # early stopping needs aligned eval/save
        if t.early_stopping.enabled:
            o = self.output
            if t.eval_strategy == "no":
                issues.append("training.early_stopping requires training.eval_strategy != 'no'")
            elif o.save_strategy != t.eval_strategy:
                issues.append(
                    "early stopping / best-checkpoint tracking requires output.save_strategy "
                    f"('{o.save_strategy}') == training.eval_strategy ('{t.eval_strategy}')"
                )
            elif (
                t.eval_strategy == "steps"
                and o.save_steps is not None
                and t.eval_steps is not None
                and o.save_steps % t.eval_steps != 0
            ):
                issues.append("output.save_steps must be a multiple of training.eval_steps for early stopping")

        if issues:
            raise ValueError("\n".join(issues))
        return self

    # ------------------------------------------------------------------ helpers
    @property
    def split_seed(self) -> int:
        return self.dataset.split_seed if self.dataset.split_seed is not None else self.experiment.seed

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def config_hash(self) -> str:
        """sha256 of the fully resolved config (stable across key order)."""
        return sha256_obj(self.to_dict())
