"""Dataset configuration section."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from forgellm.config.base import StrictModel

DataFormat = Literal["chat", "instruction", "prompt_completion", "preference", "kto", "text", "multiple_choice"]
FileFormat = Literal["auto", "json", "jsonl", "csv", "parquet"]


class QualityRules(StrictModel):
    strip_whitespace: bool = True
    unicode_normalization: Literal["none", "NFC", "NFKC"] = "NFC"
    normalize_newlines: bool = True
    min_chars: int = Field(default=1, ge=0, description="Minimum chars of each required text field")
    max_chars: int | None = Field(default=None, ge=1)
    dedup: Literal["none", "exact", "normalized"] = "exact"
    dedup_backend: Literal["memory", "disk"] = Field(
        default="memory", description="disk: SQLite-backed duplicate index with constant RAM, for corpora of 100M+ records"
    )
    max_invalid_fraction: float = Field(default=0.05, ge=0.0, le=1.0)
    min_valid_records: int = Field(default=1, ge=0)
    allowed_roles: list[str] = Field(default_factory=lambda: ["system", "user", "assistant", "tool"])
    require_assistant_reply: bool = True
    min_tokens: int | None = Field(default=None, ge=1)
    on_fully_masked: Literal["drop", "keep", "error"] = "drop"
    leakage_policy: Literal["error", "warn", "remove_from_train"] = "error"


class DatasetConfig(StrictModel):
    format: DataFormat
    train_path: str = Field(min_length=1, description="Path or URI: local, s3://, hdfs://, hf://org/name[:split]")
    validation_path: str | None = None
    test_path: str | None = None
    file_format: FileFormat = "auto"
    column_mapping: dict[str, str] = Field(default_factory=dict, description="source column -> canonical field")
    max_seq_length: int = Field(default=2048, ge=8)
    truncation: Literal["right", "left", "drop", "error"] = "right"
    loss_masking: Literal["assistant_only", "all_tokens"] = "assistant_only"
    packing: bool = False
    prompt_mode: Literal["chat_template", "plain"] = Field(
        default="chat_template",
        description="How instruction / prompt_completion records are rendered",
    )
    plain_template_with_input: str = "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n"
    plain_template_no_input: str = "### Instruction:\n{instruction}\n\n### Response:\n"
    validation_split: float = Field(default=0.0, ge=0.0, lt=0.5)
    test_split: float = Field(default=0.0, ge=0.0, lt=0.5)
    split_seed: int | None = Field(default=None, description="Defaults to experiment.seed")
    streaming: bool = False
    chunk_size: int = Field(default=5000, ge=1)
    max_samples: int | None = Field(default=None, ge=1, description="Debug cap per split")
    cache_dir: str = ".forgellm_cache/data"
    version: str | None = Field(default=None, description="User-supplied dataset version label")
    hf_revision: str | None = None
    hf_config_name: str | None = None
    quality: QualityRules = Field(default_factory=QualityRules)

    @model_validator(mode="after")
    def _splits(self) -> DatasetConfig:
        if self.validation_path and self.validation_split > 0:
            raise ValueError("use either dataset.validation_path or dataset.validation_split, not both")
        if self.test_path and self.test_split > 0:
            raise ValueError("use either dataset.test_path or dataset.test_split, not both")
        return self

    @property
    def has_validation(self) -> bool:
        return bool(self.validation_path) or self.validation_split > 0

    @property
    def has_test(self) -> bool:
        return bool(self.test_path) or self.test_split > 0
