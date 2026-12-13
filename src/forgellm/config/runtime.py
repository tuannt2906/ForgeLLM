"""Experiment, tracking, output, storage and evaluation configuration sections."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from forgellm.config.base import StrictModel, reject_secret_keys, reject_url_userinfo
from forgellm.config.dataset import DataFormat


class ExperimentConfig(StrictModel):
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    seed: int = 42
    description: str | None = None
    tags: dict[str, str] = Field(default_factory=dict)


class TrackingConfig(StrictModel):
    backend: Literal["none", "mlflow"] = "none"
    experiment_name: str | None = None
    tracking_uri: str | None = Field(
        default=None, description="MLflow URI; falls back to $MLFLOW_TRACKING_URI, then <output.directory>/mlruns"
    )
    log_artifacts: bool = False

    @model_validator(mode="before")
    @classmethod
    def _no_secrets(cls, data: Any) -> Any:
        return reject_secret_keys(data, "tracking")

    @field_validator("tracking_uri")
    @classmethod
    def _no_userinfo(cls, v: str | None) -> str | None:
        return reject_url_userinfo(v, "tracking.tracking_uri")


class RetentionConfig(StrictModel):
    keep_last: int | None = Field(
        default=None, ge=1, description="None = keep every checkpoint (never delete implicitly)"
    )
    keep_best: bool = True


class OutputConfig(StrictModel):
    directory: str = Field(min_length=1)
    save_strategy: Literal["steps", "epoch", "no"] = "steps"
    save_steps: int | None = Field(default=None, ge=1)
    retention: RetentionConfig = Field(default_factory=RetentionConfig)
    save_optimizer_state: bool = True
    export_on_finish: list[Literal["adapter", "merged", "full"]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _steps(self) -> OutputConfig:
        if self.save_strategy == "steps" and self.save_steps is None:
            raise ValueError("output.save_steps is required when save_strategy is 'steps'")
        return self


class StorageConfig(StrictModel):
    artifact_uri: str | None = Field(default=None, description="e.g. s3://bucket/prefix, hdfs://nn/path, file:///x")
    endpoint_url: str | None = Field(default=None, description="S3-compatible endpoint (MinIO)")
    region: str | None = None
    profile: str | None = Field(default=None, description="AWS shared-credentials profile name (not a secret)")
    addressing_style: Literal["auto", "path", "virtual"] = "auto"
    verify_ssl: bool = True
    upload_checkpoints: bool = False
    upload_artifacts: bool = True

    @model_validator(mode="before")
    @classmethod
    def _no_secrets(cls, data: Any) -> Any:
        return reject_secret_keys(data, "storage")

    @field_validator("artifact_uri", "endpoint_url")
    @classmethod
    def _no_userinfo(cls, v: str | None) -> str | None:
        return reject_url_userinfo(v, "storage URL")


class GenerationConfig(StrictModel):
    max_new_tokens: int = Field(default=128, ge=1)
    do_sample: bool = False
    temperature: float = Field(default=1.0, gt=0)
    top_p: float = Field(default=1.0, gt=0, le=1.0)
    top_k: int = Field(default=50, ge=0)
    num_beams: int = Field(default=1, ge=1)
    repetition_penalty: float = Field(default=1.0, gt=0)
    seed: int = 0


class EvalDatasetConfig(StrictModel):
    name: str = Field(min_length=1)
    path: str
    format: DataFormat | None = Field(default=None, description="Defaults to dataset.format")
    max_samples: int | None = Field(default=None, ge=1)
    metrics: list[Literal["loss", "perplexity", "exact_match", "contains", "token_f1", "rouge_l", "accuracy", "accuracy_norm"]] | None = Field(
        default=None,
        description="default: loss+perplexity; for format multiple_choice: accuracy+accuracy_norm (log-likelihood scoring)",
    )


class EvaluationConfig(StrictModel):
    enabled: bool = True
    use_splits: list[Literal["validation", "test"]] = Field(default=["validation", "test"])
    datasets: list[EvalDatasetConfig] = Field(default_factory=list)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    num_samples: int = Field(default=5, ge=0, description="Qualitative samples per evaluation set")
    generation_prompts: list[str] = Field(default_factory=list)
    compare_with_base: bool = True
    batch_size: int = Field(default=4, ge=1)
    max_eval_samples: int | None = Field(default=None, ge=1)
