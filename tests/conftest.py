"""Shared fixtures. All tests run offline (HF_HUB_OFFLINE=1) on CPU with tiny local models."""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

from pathlib import Path
from typing import Any

import pytest

from forgellm.testing import (
    build_tiny_tokenizer,
    make_tiny_model,
    synthetic_chat_rows,
    synthetic_preference_rows,
    write_jsonl,
)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    try:
        import torch

        has_cuda = torch.cuda.is_available()
    except ImportError:
        has_cuda = False
    if not has_cuda:
        skip = pytest.mark.skip(reason="requires CUDA-enabled PyTorch and an NVIDIA GPU")
        for item in items:
            if "gpu" in item.keywords:
                item.add_marker(skip)


@pytest.fixture(scope="session")
def tiny_tokenizer() -> Any:
    return build_tiny_tokenizer()


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return make_tiny_model(tmp_path_factory.mktemp("models") / "tiny-llama", family="llama")


@pytest.fixture(scope="session")
def tiny_llama_style_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return make_tiny_model(tmp_path_factory.mktemp("models") / "tiny-llama-style", family="llama", style="llama")


@pytest.fixture()
def chat_data(tmp_path: Path) -> dict[str, Path]:
    rows = synthetic_chat_rows(60, seed=1)
    return {
        "train": write_jsonl(tmp_path / "data" / "train.jsonl", rows[:48]),
        "validation": write_jsonl(tmp_path / "data" / "validation.jsonl", rows[48:56]),
        "test": write_jsonl(tmp_path / "data" / "test.jsonl", rows[56:]),
    }


@pytest.fixture()
def pref_data(tmp_path: Path) -> dict[str, Path]:
    rows = synthetic_preference_rows(30)
    return {
        "train": write_jsonl(tmp_path / "pref" / "train.jsonl", rows[:24]),
        "validation": write_jsonl(tmp_path / "pref" / "validation.jsonl", rows[24:]),
    }


def make_config_dict(tmp_path: Path, model_dir: Path, data: dict[str, Path], **over: Any) -> dict[str, Any]:
    """A minimal valid CPU config; ``over`` is deep-merged on top."""
    from forgellm.config import deep_merge

    base: dict[str, Any] = {
        "experiment": {"name": "tiny_test", "seed": 7},
        "hardware": {"profile": "cpu_test", "precision": "fp32", "attention": "sdpa", "memory_check": "warn"},
        "model": {"name_or_path": str(model_dir), "local_files_only": True},
        "tokenizer": {},
        "dataset": {
            "train_path": str(data["train"]),
            "validation_path": str(data["validation"]),
            **({"test_path": str(data["test"])} if "test" in data else {}),
            "format": "chat",
            "max_seq_length": 64,
            "cache_dir": str(tmp_path / "cache"),
        },
        "training": {
            "method": "lora",
            "epochs": 1,
            "max_steps": 4,
            "learning_rate": 5e-3,
            "per_device_train_batch_size": 4,
            "gradient_accumulation_steps": 1,
            "logging_steps": 1,
            "eval_strategy": "steps",
            "eval_steps": 2,
        },
        "lora": {"r": 4, "alpha": 8, "dropout": 0.0},
        "evaluation": {
            "enabled": True,
            "num_samples": 2,
            "compare_with_base": True,
            "generation": {"max_new_tokens": 8, "do_sample": False},
        },
        "output": {
            "directory": str(tmp_path / "outputs"),
            "save_strategy": "steps",
            "save_steps": 2,
        },
    }
    return deep_merge(base, over)


@pytest.fixture()
def cfg_factory(tmp_path: Path, tiny_model_dir: Path, chat_data: dict[str, Path]) -> Any:
    from forgellm.config import config_from_dict

    def factory(**over: Any) -> Any:
        return config_from_dict(make_config_dict(tmp_path, tiny_model_dir, chat_data, **over))

    return factory
