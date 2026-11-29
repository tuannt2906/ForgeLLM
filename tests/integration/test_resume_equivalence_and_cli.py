"""Resume must be *equivalent* to uninterrupted training; CLI end-to-end with real exit codes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from forgellm.core.engine import TrainingEngine
from forgellm.core.stop import StopFlag

pytestmark = pytest.mark.integration


def _adapter_weights(ck: str) -> dict[str, Any]:
    from safetensors.torch import load_file

    return load_file(str(Path(ck) / "adapter_model.safetensors"))


def test_resume_is_equivalent_to_uninterrupted_training(cfg_factory: Any, tmp_path: Path) -> None:
    import torch
    from transformers import TrainerCallback

    over = {
        "training": {"max_steps": 6, "eval_strategy": "no", "per_device_train_batch_size": 4},
        "evaluation": {"enabled": False},
        "output": {"save_steps": 3, "directory": str(tmp_path / "out")},
    }
    straight = TrainingEngine(runs_dir=tmp_path / "reg1").train(cfg_factory(**over))
    assert straight.status == "completed"

    stop = StopFlag()

    class StopAt3(TrainerCallback):
        def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> Any:
            if state.global_step == 3:
                stop.request("test")
            return control

    eng = TrainingEngine(runs_dir=tmp_path / "reg2")
    part = eng.train(cfg_factory(**over), stop=stop, extra_callbacks=[StopAt3()])
    assert part.status == "interrupted" and part.global_step == 3
    done = eng.resume(part.run_id)
    assert done.status == "completed" and done.global_step == 6

    a, b = _adapter_weights(straight.last_checkpoint), _adapter_weights(done.last_checkpoint)  # type: ignore[arg-type]
    assert a.keys() == b.keys()
    worst = max(float((a[k] - b[k]).abs().max()) for k in a)
    assert worst < 1e-6, f"resumed run diverged from uninterrupted run (max |dw| = {worst})"
    assert all(torch.isfinite(v).all() for v in b.values())


def cli(*args: str, env: dict[str, str] | None = None, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    e = {**os.environ, "HF_HUB_OFFLINE": "1", "MLFLOW_DISABLE_AGENT_HINT": "1", "PYTHONIOENCODING": "cp1252", **(env or {})}
    return subprocess.run([sys.executable, "-m", "forgellm.cli.main", *args], capture_output=True, text=True, encoding="utf-8", errors="replace", env=e, cwd=cwd, timeout=600)


def test_cli_full_flow_exit_codes_and_json(cfg_factory: Any, tmp_path: Path) -> None:
    import yaml

    cfg = cfg_factory(output={"directory": str(tmp_path / "out"), "export_on_finish": ["adapter"]}, training={"max_steps": 2, "eval_steps": 2}, evaluation={"num_samples": 1})
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg.to_dict()), encoding="utf-8")
    reg = str(tmp_path / "reg")
    env = {"FORGELLM_RUNS_DIR": reg}

    r = cli("show-config", "-c", str(cfg_path), "--json", env=env)
    assert r.returncode == 0 and json.loads(r.stdout)["config"]["experiment"]["name"] == "tiny_test"

    r = cli("validate-data", "-c", str(cfg_path), "--json", env=env)
    assert r.returncode == 0, r.stderr
    q = json.loads(r.stdout)
    assert q["summary"]["valid_samples"] > 0 and q["splits"]["train"]["token_length"]["mean"] > 0 and q["summary"]["fingerprint"]

    r = cli("train", "-c", str(cfg_path), "--dry-run", env=env)
    assert r.returncode == 0, r.stdout + r.stderr

    r = cli("train", "-c", str(cfg_path), "--json", env=env)
    assert r.returncode == 0, r.stderr
    rec = json.loads(r.stdout)
    rid = rec["run_id"]
    assert rec["status"] == "completed" and rec["run_id"] in r.stderr  # run ID is reported in the structured log too

    r = cli("list-runs", "--json", env=env)
    assert [x["run_id"] for x in json.loads(r.stdout)] == [rid]
    r = cli("list-runs", env=env)  # human table; child runs with a cp1252 stdio hint and must not crash
    assert r.returncode == 0 and "1 run(s)" in r.stdout and "completed" in r.stdout

    r = cli("inspect-run", "--run-id", rid, "--json", env=env)
    info = json.loads(r.stdout)
    assert info["record"]["status"] == "completed" and len(info["checkpoints"]) >= 1 and info["artifacts"]

    r = cli("evaluate", "--run-id", rid, "--json", "--no-compare", env=env)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["tuned"]["validation"]["loss"] > 0

    r = cli("export", "--run-id", rid, "--format", "adapter", "--json", env=env)
    assert r.returncode == 0 and json.loads(r.stdout)["version"] == 2

    # --- exit codes
    assert cli("resume", "--run-id", rid, env=env).returncode == 6  # already completed
    assert cli("inspect-run", "--run-id", "ghost", env=env).returncode == 8
    assert cli("train", "-c", str(cfg_path), "--set", "training.learning_rate=-1", env=env).returncode == 2
    assert cli("train", "-c", str(tmp_path / "missing.yaml"), env=env).returncode == 2
    assert cli("train", env=env).returncode == 2  # usage error
    assert cli("export", "--run-id", rid, "--format", "full", env=env).returncode == 5  # adapter run cannot export 'full'
    bad = cfg_factory(hardware={"profile": "a100_80gb", "precision": "bf16", "memory_check": "enforce"}, output={"directory": str(tmp_path / "out2")})
    bad_path = tmp_path / "bad.yaml"
    bad_path.write_text(yaml.safe_dump(bad.to_dict()), encoding="utf-8")
    r = cli("train", "-c", str(bad_path), env=env)
    assert r.returncode == 3 and "preflight" in r.stderr.lower()  # fails early: nothing was trained
    assert not list(Path(tmp_path / "out2").glob("*/checkpoints"))


def test_cli_doctor_and_inspect_model(tiny_model_dir: Path) -> None:
    r = cli("doctor", "--json")
    d = json.loads(r.stdout)
    assert d["system"]["python_version"] and "checks" in d and d["profiles"]["a100_80gb"]["preferred_precision"] == "bf16"
    r = cli("inspect-model", "--model", str(tiny_model_dir), "--offline", "--json")
    assert r.returncode == 0, r.stderr
    rep = json.loads(r.stdout)
    assert rep["family"] == "llama" and rep["structure_validated"] is True
    r = cli("inspect-model", "--model", str(tiny_model_dir / "nope"), "--offline")
    assert r.returncode == 5
    r = cli("list-models")
    assert r.returncode == 0 and "qwen" in r.stdout and "deepseek" in r.stdout


def test_benchmark_reports_throughput_and_estimate(cfg_factory: Any, tmp_path: Path) -> None:
    from forgellm import sdk

    cfg = cfg_factory(output={"directory": str(tmp_path / "bench_out")})
    rep = sdk.benchmark(cfg, steps=3, runs_dir=tmp_path / "reg")
    assert rep["steps"] == 3 and rep["throughput"]["tokens_per_second"] > 0 and rep["throughput"]["mean_step_time_s"] > 0
    assert rep["estimated_total_gb"] > 0 and rep["peak_gpu_memory_gb"] is None  # CPU run: no GPU peak
    runs = sdk.list_runs(tmp_path / "reg")
    assert runs[-1].kind == "benchmark" and runs[-1].status == "completed"
    assert not list(Path(runs[-1].run_dir).glob("artifacts/*/*"))  # benchmark exports nothing


def test_checkpoint_and_artifact_upload_to_object_storage(cfg_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import forgellm.storage.factory as factory
    from forgellm.storage import fetch_directory, is_complete
    from forgellm.storage.s3 import S3StorageBackend
    from tests.unit.test_storage import FakeS3Client

    client = FakeS3Client()
    monkeypatch.setattr(factory, "_remote_backend", lambda p, cfg: S3StorageBackend(p.netloc, client=client))
    cfg = cfg_factory(
        storage={"artifact_uri": "s3://models/exp", "upload_checkpoints": True, "upload_artifacts": True, "endpoint_url": "http://minio:9000"},
        output={"directory": str(tmp_path / "out"), "export_on_finish": ["adapter"]},
        evaluation={"enabled": False},
    )
    rec = TrainingEngine(runs_dir=tmp_path / "reg").train(cfg)
    assert rec.status == "completed", rec.failure
    backend = S3StorageBackend("models", client=client)
    assert is_complete(backend, f"exp/{rec.run_id}/checkpoints/checkpoint-4")
    assert is_complete(backend, f"exp/{rec.run_id}/artifacts/adapter/v1")
    out = fetch_directory(backend, f"exp/{rec.run_id}/artifacts/adapter/v1", tmp_path / "fetched")
    assert (out / "adapter_model.safetensors").exists() and (out / "tokenizer_config.json").exists()
    assert rec.remote_uri == f"s3://models/exp/{rec.run_id}"
