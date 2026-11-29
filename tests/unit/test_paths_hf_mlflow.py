"""Path absolutization, hf:// reader (stand-in for the Hub), MLflow default store selection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from forgellm.config import config_from_dict
from forgellm.config.paths import absolutize_local_paths
from forgellm.config.runtime import TrackingConfig
from forgellm.data.readers import describe_source, iter_raw
from forgellm.experiments.trackers import mlflow_tracker
from forgellm.experiments.trackers.mlflow_tracker import resolve_tracking_uri


def _cfg(**over: Any) -> Any:
    from forgellm.config import deep_merge

    base = {
        "experiment": {"name": "t"}, "model": {"name_or_path": "Qwen/Qwen3-8B"},
        "dataset": {"train_path": "data/train.jsonl", "format": "chat"}, "training": {"method": "lora", "learning_rate": 1e-4},
        "output": {"directory": "out/run", "save_steps": 10},
    }
    return config_from_dict(deep_merge(base, over))


def test_absolutize_resolves_local_paths_only(tmp_path: Path) -> None:
    (tmp_path / "models" / "m").mkdir(parents=True)
    cfg = _cfg(
        model={"name_or_path": "models/m"},
        dataset={"validation_path": "s3://bkt/v.jsonl", "test_path": "hf://org/name:test", "cache_dir": ".cache/d"},
        evaluation={"datasets": [{"name": "x", "path": "bench/x.jsonl"}, {"name": "y", "path": "hdfs://nn/y.jsonl"}]},
    )
    out = absolutize_local_paths(cfg, tmp_path)
    assert Path(out.dataset.train_path) == (tmp_path / "data" / "train.jsonl").resolve()
    assert Path(out.output.directory) == (tmp_path / "out" / "run").resolve()
    assert Path(out.dataset.cache_dir) == (tmp_path / ".cache" / "d").resolve()
    assert Path(out.model.name_or_path) == (tmp_path / "models" / "m").resolve()
    assert out.dataset.validation_path == "s3://bkt/v.jsonl" and out.dataset.test_path == "hf://org/name:test"
    assert out.evaluation.datasets[1].path == "hdfs://nn/y.jsonl" and Path(out.evaluation.datasets[0].path).is_absolute()
    assert _cfg().model.name_or_path == "Qwen/Qwen3-8B"
    assert absolutize_local_paths(_cfg(), tmp_path).model.name_or_path == "Qwen/Qwen3-8B"  # a Hub id stays an id
    assert cfg.dataset.train_path == "data/train.jsonl"  # the input config is not mutated


def test_hf_reader_streams_rows_and_pins_by_revision(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Stand-in for datasets.load_dataset (no network): verifies the call contract and fingerprint semantics."""
    import datasets

    calls: list[dict[str, Any]] = []

    def fake_load(name: str, config: Any, **kw: Any) -> Any:
        calls.append({"name": name, "config": config, **kw})
        return iter([{"prompt": "a", "completion": "b"}, {"prompt": "c", "completion": "d"}])

    monkeypatch.setattr(datasets, "load_dataset", fake_load)
    rows = list(iter_raw("hf://org/ds:validation", hf_revision="abc123", hf_config_name="en", max_samples=1))
    assert [r.data for r in rows] == [{"prompt": "a", "completion": "b"}]
    assert calls[0] == {"name": "org/ds", "config": "en", "split": "validation", "revision": "abc123", "streaming": True}
    a = describe_source("hf://org/ds", file_format="auto", storage_cfg=None, cache_dir=tmp_path, hf_revision="abc123")
    b = describe_source("hf://org/ds", file_format="auto", storage_cfg=None, cache_dir=tmp_path, hf_revision="def456")
    u = describe_source("hf://org/ds", file_format="auto", storage_cfg=None, cache_dir=tmp_path)
    assert a.fingerprint != b.fingerprint and a.pinned and not u.pinned and a.kind == "hf"
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: (_ for _ in ()).throw(ConnectionError("offline")))
    from forgellm.errors import DataError

    with pytest.raises(DataError, match="cannot load Hugging Face dataset"):
        list(iter_raw("hf://org/ds"))


def test_mlflow_default_store_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_ALLOW_FILE_STORE", raising=False)
    cfg = TrackingConfig(backend="mlflow")
    assert resolve_tracking_uri(TrackingConfig(backend="mlflow", tracking_uri="http://srv:5000"), tmp_path) == "http://srv:5000"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://env:5000")
    assert resolve_tracking_uri(cfg, tmp_path) == "http://env:5000"
    monkeypatch.delenv("MLFLOW_TRACKING_URI")
    monkeypatch.setattr(mlflow_tracker, "module_available", lambda name: True)  # SQLAlchemy present -> SQLite
    uri = resolve_tracking_uri(cfg, tmp_path)
    assert uri.startswith("sqlite:///") and uri.endswith("/mlflow.db")
    import os

    assert "MLFLOW_ALLOW_FILE_STORE" not in os.environ
    monkeypatch.setattr(mlflow_tracker, "module_available", lambda name: False)  # no SQLAlchemy -> opt-in file store + warning
    uri2 = resolve_tracking_uri(cfg, tmp_path)
    assert uri2.startswith("file:") and os.environ["MLFLOW_ALLOW_FILE_STORE"] == "true"
    monkeypatch.delenv("MLFLOW_ALLOW_FILE_STORE")


def test_missing_local_dataset_is_a_data_error_not_a_storage_error(tmp_path: Path) -> None:
    """`validate-data`/`train` must exit 4 (DataError) for a missing dataset file, not 7 (StorageError)."""
    from forgellm.errors import DataError

    with pytest.raises(DataError, match="dataset file not found"):
        describe_source(str(tmp_path / "nope.jsonl"), file_format="auto", storage_cfg=None, cache_dir=tmp_path)
