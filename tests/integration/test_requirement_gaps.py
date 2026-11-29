"""Requirements that were previously only declared: OOM handling, best/early-stopping, retention, streaming,
merged export on finish, dtype honouring, and data gates being authoritative."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from forgellm.checkpoints import CheckpointManager
from forgellm.core.engine import TrainingEngine
from forgellm.errors import DataError, OutOfMemoryDiagnostic
from forgellm.experiments import RunStore
from forgellm.testing import synthetic_chat_rows, write_jsonl

pytestmark = pytest.mark.integration


@pytest.fixture()
def engine(tmp_path: Path) -> TrainingEngine:
    return TrainingEngine(runs_dir=tmp_path / "registry")


def test_cuda_oom_is_diagnosed_chained_and_attributed(engine: TrainingEngine, cfg_factory: Any) -> None:
    import torch
    from transformers import TrainerCallback

    class Oom(TrainerCallback):
        def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> Any:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 GiB (simulated)")

    with pytest.raises(OutOfMemoryDiagnostic) as ei:
        engine.train(cfg_factory(training={"per_device_train_batch_size": 8, "gradient_checkpointing": False}), extra_callbacks=[Oom()])
    exc = ei.value
    assert isinstance(exc.__cause__, torch.OutOfMemoryError) and "simulated" in str(exc.__cause__)  # original never hidden
    assert "oom_report.json" in str(exc) and "simulated" in str(exc)
    rid = exc.forge_run_id  # type: ignore[attr-defined]
    rec = RunStore(engine.runs_dir).load(rid)
    assert rec.status == "failed" and rec.failure and rec.failure["kind"] == "cuda_oom"
    diag = json.loads((Path(rec.run_dir) / "oom_report.json").read_text(encoding="utf-8"))
    assert "simulated" in diag["error"] and diag["config"]["per_device_train_batch_size"] == 8
    assert any("gradient_checkpointing" in s for s in diag["suggestions"]) and diag["estimate_gb"] is not None


def test_cli_reports_run_id_on_failure() -> None:
    import io
    from contextlib import redirect_stderr

    from forgellm.cli.main import _print_error

    e = RuntimeError("boom")
    e.forge_run_id = "exp-123"  # type: ignore[attr-defined]
    buf = io.StringIO()
    with redirect_stderr(buf):
        _print_error(e)
    assert "Run ID: exp-123" in buf.getvalue() and "boom" in buf.getvalue()


def test_best_checkpoint_tracking_and_early_stopping_with_load_best(engine: TrainingEngine, cfg_factory: Any) -> None:
    cfg = cfg_factory(
        training={"max_steps": 12, "eval_strategy": "steps", "eval_steps": 2, "learning_rate": 5e-2,
                  "early_stopping": {"enabled": True, "patience": 1, "threshold": 1e9}},  # huge threshold: never "improves" -> stops early
        output={"save_strategy": "steps", "save_steps": 2},
        evaluation={"enabled": False},
    )
    rec = engine.train(cfg)
    assert rec.status == "completed", rec.failure
    assert rec.global_step < 12, "early stopping must have ended training before max_steps"
    assert rec.best_checkpoint is not None and Path(rec.best_checkpoint).is_dir()
    mgr = CheckpointManager(Path(rec.run_dir) / "checkpoints", cfg.output.retention)
    assert mgr.best() is not None and mgr.best().path == rec.best_checkpoint  # type: ignore[union-attr]
    assert rec.best_eval_loss is not None and rec.eval_loss is not None


def test_best_checkpoint_set_after_normal_eval_run(engine: TrainingEngine, cfg_factory: Any) -> None:
    rec = engine.train(cfg_factory(evaluation={"enabled": False}))
    assert rec.best_checkpoint is not None and rec.last_checkpoint is not None


def test_retention_policy_inside_a_real_run(engine: TrainingEngine, cfg_factory: Any) -> None:
    cfg = cfg_factory(
        training={"max_steps": 8, "eval_steps": 2, "learning_rate": 5e-3}, evaluation={"enabled": False},
        output={"save_steps": 2, "retention": {"keep_last": 1, "keep_best": True}},
    )
    rec = engine.train(cfg)
    assert rec.status == "completed"
    steps = [c.step for c in CheckpointManager(Path(rec.run_dir) / "checkpoints", cfg.output.retention).list()]
    assert 8 in steps and len(steps) <= 2, f"keep_last=1 + best must leave at most 2 checkpoints, got {steps}"
    assert rec.last_checkpoint and Path(rec.last_checkpoint).name == "checkpoint-8"
    # default policy deletes nothing
    keep_all = engine.train(cfg_factory(training={"max_steps": 6}, evaluation={"enabled": False}, output={"save_steps": 2}))
    assert len(CheckpointManager(Path(keep_all.run_dir) / "checkpoints", cfg.output.retention).list()) == 3


def test_streaming_dataset_trains(engine: TrainingEngine, cfg_factory: Any) -> None:
    cfg = cfg_factory(dataset={"streaming": True}, training={"max_steps": 4}, evaluation={"enabled": False})
    rec = engine.train(cfg)
    assert rec.status == "completed", rec.failure
    assert rec.global_step == 4


def test_export_on_finish_adapter_and_merged(engine: TrainingEngine, cfg_factory: Any) -> None:
    rec = engine.train(cfg_factory(evaluation={"enabled": False}, output={"export_on_finish": ["adapter", "merged"]}))
    assert set(rec.artifact_paths) == {"adapter", "merged"}
    meta = json.loads((Path(rec.artifact_paths["merged"][0]) / "model_metadata.json").read_text(encoding="utf-8"))
    assert meta["artifact_kind"] == "merged" and meta["merge"]["max_abs_logit_diff"] < 1e-3


def test_load_model_honours_requested_dtype(cfg_factory: Any) -> None:
    import torch

    from forgellm.checks import CheckReport
    from forgellm.hardware import detect_system
    from forgellm.hardware.profiles import resolve_hardware
    from forgellm.models import default_registry
    from forgellm.models.loader import load_model
    from forgellm.tokenization.loader import load_tokenizer

    cfg = cfg_factory(hardware={"profile": "cpu_test", "precision": "bf16"}, training={"method": "lora"})
    resolved = resolve_hardware(cfg.hardware, detect_system(probe_torch=False), CheckReport())
    assert resolved.precision == "bf16"
    adapter = default_registry().find("llama")
    assert adapter is not None
    tok = load_tokenizer(cfg.tokenizer, cfg.model).tokenizer
    model = load_model(cfg, resolved, adapter, tok).model
    assert {p.dtype for p in model.parameters()} == {torch.bfloat16}  # NOT silently fp32
    cfg32 = cfg_factory(model={"load_dtype": "fp32"}, hardware={"profile": "cpu_test", "precision": "bf16"})
    assert {p.dtype for p in load_model(cfg32, resolved, adapter, tok).model.parameters()} == {torch.float32}


def test_failed_data_gate_is_never_cached_and_validate_agrees(cfg_factory: Any, tmp_path: Path) -> None:
    from forgellm.data import DataPipeline
    from forgellm.tokenization import load_tokenizer

    bad = write_jsonl(tmp_path / "bad.jsonl", synthetic_chat_rows(10) + [{"messages": None}] * 10)
    cfg = cfg_factory(dataset={"train_path": str(bad), "validation_path": None, "test_path": None, "validation_split": 0.2},
                      training={"eval_strategy": "no"})
    bundle = load_tokenizer(cfg.tokenizer, cfg.model)
    for _ in range(2):  # the second attempt must NOT hit a "complete" cache and slip through
        with pytest.raises(DataError, match="invalid"):
            DataPipeline(cfg, bundle=bundle).run(mode="prepare")
    assert not list(Path(cfg.dataset.cache_dir).rglob("_COMPLETE"))
    assert list(Path(cfg.dataset.cache_dir).glob("prepared/*.failed"))  # kept for diagnosis
    prepared = DataPipeline(cfg, bundle=bundle).run(mode="validate")
    assert prepared.gate_failure and "invalid" in prepared.gate_failure


def test_validate_data_cli_exits_4_on_data_train_would_reject(cfg_factory: Any, tmp_path: Path) -> None:
    bad = write_jsonl(tmp_path / "bad.jsonl", synthetic_chat_rows(10) + [{"messages": None}] * 10)
    cfg = cfg_factory(dataset={"train_path": str(bad), "validation_path": None, "test_path": None, "validation_split": 0.2},
                      training={"eval_strategy": "no"})
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg.to_dict()), encoding="utf-8")
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "MLFLOW_DISABLE_AGENT_HINT": "1"}
    run = lambda *a: subprocess.run([sys.executable, "-m", "forgellm.cli.main", *a], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=300)  # noqa: E731
    r = run("validate-data", "-c", str(p), "--json")
    assert r.returncode == 4, r.stderr
    assert json.loads(r.stdout)["gate_failure"]  # the full report is still printed
    r2 = run("train", "-c", str(p))
    assert r2.returncode == 4  # same verdict as validate-data
