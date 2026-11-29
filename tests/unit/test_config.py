"""Configuration system: validation, composition, interpolation, secrets, cross-section rules."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from forgellm.config import ForgeConfig, apply_overrides, config_from_dict, deep_merge, load_config
from forgellm.errors import ConfigError

REPO = Path(__file__).resolve().parents[2]

MINIMAL: dict[str, Any] = {
    "experiment": {"name": "t"},
    "model": {"name_or_path": "some/model"},
    "dataset": {"train_path": "x.jsonl", "format": "chat"},
    "training": {"method": "lora", "learning_rate": 1e-4},
    "output": {"directory": "out", "save_steps": 10},
}


def make(**over: Any) -> dict[str, Any]:
    return deep_merge(MINIMAL, over)


def test_requirements_example_loads_unchanged() -> None:
    """requirements.MD section 15 example must load as-is (including tracking/output sections)."""
    cfg = load_config(REPO / "examples" / "requirements_example.yaml")
    assert cfg.experiment.name == "qwen_sft_a100" and cfg.hardware.profile == "a100_80gb"
    assert cfg.model.name_or_path == "Qwen/Qwen3-8B" and cfg.model.trust_remote_code is False
    assert cfg.training.method == "qlora" and cfg.quantization.quant_type == "nf4" and cfg.quantization.double_quant
    assert cfg.tracking.backend == "mlflow" and cfg.output.save_steps == 200
    assert cfg.lora.r == 16 and cfg.dataset.max_seq_length == 4096


def test_minimal_valid_and_hash_is_stable() -> None:
    a, b = config_from_dict(make()), config_from_dict(make())
    assert a.config_hash() == b.config_hash()
    assert config_from_dict(make(training={"learning_rate": 2e-4})).config_hash() != a.config_hash()
    assert a.split_seed == a.experiment.seed


def test_unknown_keys_and_type_errors_are_reported_together() -> None:
    with pytest.raises(ConfigError) as ei:
        config_from_dict(make(training={"learning_rate": "fast", "epohcs": 3}, model={"name_or_path": ""}))
    msg = str(ei.value)
    assert "training.learning_rate" in msg and "training.epohcs: unknown key" in msg and "model.name_or_path" in msg
    assert len(ei.value.issues) >= 3


@pytest.mark.parametrize(
    "over,needle",
    [
        ({"training": {"method": "qlora"}}, "requires quantization.enabled"),
        ({"training": {"method": "lora"}, "quantization": {"enabled": True}}, "use method 'qlora'"),
        ({"training": {"method": "full"}, "quantization": {"enabled": True}}, "full fine-tuning cannot use quantization"),
        ({"training": {"objective": "dpo"}}, "needs dataset.format"),
        ({"training": {"objective": "cpt"}}, "needs dataset.format"),
        ({"dataset": {"streaming": True}}, "requires training.max_steps"),
        ({"training": {"eval_strategy": "epoch"}}, "no validation data"),
        ({"training": {"eval_strategy": "steps"}, "dataset": {"validation_split": 0.1}}, "eval_steps is required"),
        ({"output": {"save_strategy": "steps", "save_steps": None}}, "save_steps is required"),
        ({"dataset": {"validation_path": "v.jsonl", "validation_split": 0.1}}, "either dataset.validation_path or"),
        ({"dataset": {"validation_split": 0.6, "validation_path": None}}, "less than 0.5"),
        ({"tokenizer": {"chat_template": "chatml", "chat_template_file": "t.jinja"}}, "only one of"),
        ({"distributed": {"backend": "deepspeed"}}, "not implemented"),
        ({"distributed": {"backend": "fsdp"}}, "not implemented"),
        ({"training": {"optimizer": "adam_typo"}}, "unknown optimizer"),
        ({"experiment": {"name": "bad name!"}}, "experiment.name"),
        ({"schema_version": 99}, "schema_version"),
        ({"training": {"eval_strategy": "steps", "eval_steps": 7, "early_stopping": {"enabled": True}}, "dataset": {"validation_split": 0.1},
          "output": {"save_strategy": "steps", "save_steps": 10}}, "multiple of"),
    ],
)
def test_cross_section_validation(over: dict[str, Any], needle: str) -> None:
    with pytest.raises(ConfigError, match=needle):
        config_from_dict(make(**over))


def test_credentials_in_yaml_are_rejected() -> None:
    with pytest.raises(ConfigError, match="credential"):
        config_from_dict(make(storage={"artifact_uri": "s3://b/p", "aws_secret_access_key": "x"}))
    with pytest.raises(ConfigError, match="credential"):
        config_from_dict(make(tracking={"backend": "mlflow", "password": "x"}))
    with pytest.raises(ConfigError, match="user:password"):
        config_from_dict(make(storage={"artifact_uri": "s3://AKIA:secret@bucket/p"}))
    with pytest.raises(ConfigError, match="user:password"):
        config_from_dict(make(tracking={"backend": "mlflow", "tracking_uri": "https://bob:pw@mlflow.example.com"}))
    cfg = config_from_dict(make(storage={"artifact_uri": "s3://bucket/p", "endpoint_url": "http://minio:9000", "profile": "dev"}))
    assert cfg.storage.endpoint_url == "http://minio:9000"


def test_extends_composition_and_cycle_detection(tmp_path: Path) -> None:
    (tmp_path / "base.yaml").write_text(yaml.safe_dump({**MINIMAL, "training": {"method": "lora", "learning_rate": 1e-4, "epochs": 2}}), encoding="utf-8")
    (tmp_path / "mid.yaml").write_text(yaml.safe_dump({"extends": "base.yaml", "training": {"epochs": 5}, "lora": {"r": 4}}), encoding="utf-8")
    (tmp_path / "top.yaml").write_text(yaml.safe_dump({"extends": ["mid.yaml"], "training": {"learning_rate": 3e-4}}), encoding="utf-8")
    cfg = load_config(tmp_path / "top.yaml")
    assert cfg.training.epochs == 5 and cfg.training.learning_rate == 3e-4 and cfg.lora.r == 4
    (tmp_path / "a.yaml").write_text("extends: b.yaml\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="circular"):
        load_config(tmp_path / "a.yaml")


def test_env_interpolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = make(model={"name_or_path": "${MODEL_DIR}/m"}, experiment={"name": "${EXP:-fallback}"})
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    monkeypatch.setenv("MODEL_DIR", "/models")
    monkeypatch.delenv("EXP", raising=False)
    cfg = load_config(p)
    assert cfg.model.name_or_path == "/models/m" and cfg.experiment.name == "fallback"
    monkeypatch.delenv("MODEL_DIR")
    with pytest.raises(ConfigError, match="MODEL_DIR"):
        load_config(p)
    p.write_text(yaml.safe_dump(make(model={"name_or_path": "a$${NOT_A_VAR}b"})), encoding="utf-8")
    assert load_config(p).model.name_or_path == "a${NOT_A_VAR}b"  # $${ escapes interpolation


def test_cli_style_overrides(tmp_path: Path) -> None:
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(MINIMAL), encoding="utf-8")
    cfg = load_config(p, ["training.learning_rate=1e-3", "lora.r=32", "lora.target_modules=[q_proj,v_proj]",
                          "training.gradient_checkpointing=true", "experiment.tags.owner=team"])
    assert cfg.training.learning_rate == 1e-3 and cfg.lora.r == 32 and cfg.lora.target_modules == ["q_proj", "v_proj"]
    assert cfg.training.gradient_checkpointing is True and cfg.experiment.tags == {"owner": "team"}
    with pytest.raises(ConfigError, match="expected key.path=value"):
        apply_overrides({}, ["novalue"])


def test_file_errors(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("a: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(bad)
    lst = tmp_path / "list.yaml"
    lst.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(lst)


def test_all_shipped_example_configs_validate() -> None:
    """Every YAML under configs/ and examples/ that is a full experiment must validate."""
    n = 0
    for p in sorted(list((REPO / "configs" / "experiments").glob("*.yaml")) + list((REPO / "examples").rglob("*.yaml"))):
        cfg = load_config(p)
        assert isinstance(cfg, ForgeConfig), p
        n += 1
    assert n >= 3
