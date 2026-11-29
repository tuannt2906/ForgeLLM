"""Checkpoint manager, trackers (incl. real MLflow), run store, distributed backend, callbacks, OOM diagnostics."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from forgellm.checkpoints import CheckpointManager
from forgellm.config import DistributedConfig
from forgellm.config.runtime import RetentionConfig, TrackingConfig
from forgellm.distributed import AccelerateBackend, NoDistributed, build_backend
from forgellm.errors import (
    NonFiniteLossError,
    NotImplementedFeatureError,
    RunExistsError,
    RunNotFoundError,
)
from forgellm.experiments import RunRecord, RunStore, new_run_id
from forgellm.experiments.trackers import CompositeTracker, LocalTracker, build_tracker
from forgellm.experiments.trackers.base import Tracker
from forgellm.monitoring import diagnose_oom, is_oom


def mk_ckpt(root: Path, step: int, *, resumable: bool = True) -> Path:
    d = root / f"checkpoint-{step}"
    d.mkdir(parents=True)
    (d / "adapter_model.safetensors").write_bytes(b"w" * 100)
    if resumable:
        (d / "trainer_state.json").write_text("{}", encoding="utf-8")
        (d / "optimizer.pt").write_bytes(b"o")
    return d


# ----------------------------------------------------------------------------- checkpoints
def test_retention_never_deletes_unless_configured(tmp_path: Path) -> None:
    for s in (1, 2, 3, 4):
        mgr = CheckpointManager(tmp_path, RetentionConfig())
        mgr.register(mk_ckpt(tmp_path, s), step=s)
    assert len(mgr.list()) == 4 and mgr.apply_retention() == []  # default: keep everything


def test_retention_keeps_last_and_best(tmp_path: Path) -> None:
    mgr = CheckpointManager(tmp_path, RetentionConfig(keep_last=2, keep_best=True))
    for s in (1, 2, 3, 4, 5):
        mgr.register(mk_ckpt(tmp_path, s), step=s)
    mgr.set_best(tmp_path / "checkpoint-2")
    deleted = {p.name for p in mgr.apply_retention()}
    assert deleted == {"checkpoint-1", "checkpoint-3"}
    assert [c.step for c in mgr.list()] == [2, 4, 5] and mgr.best().step == 2 and mgr.latest().step == 5  # type: ignore[union-attr]
    no_best = CheckpointManager(tmp_path, RetentionConfig(keep_last=1, keep_best=False))
    no_best.apply_retention()
    assert [c.step for c in no_best.list()] == [5]


def test_incomplete_and_model_only_checkpoints_are_not_resumable(tmp_path: Path) -> None:
    mgr = CheckpointManager(tmp_path, RetentionConfig())
    mgr.register(mk_ckpt(tmp_path, 10), step=10)
    mgr.register(mk_ckpt(tmp_path, 20, resumable=False), step=20)  # model-only final checkpoint
    mk_ckpt(tmp_path, 30)  # crashed before the marker was written
    assert mgr.latest().step == 20  # type: ignore[union-attr]
    assert mgr.resumable().step == 10  # type: ignore[union-attr]
    assert [p.name for p in mgr.incomplete()] == ["checkpoint-30"]


# ----------------------------------------------------------------------------- run store
def test_run_store_lifecycle_and_locator(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "reg")
    rid = new_run_id("exp")
    assert rid.startswith("exp-") and rid != new_run_id("exp")
    rec = RunRecord(run_id=rid, experiment_name="exp", start_time="2026-01-01T00:00:00+00:00")
    run_dir = store.create(rec, tmp_path / "out" / rid)
    assert store.locate(rid) == run_dir.resolve() and store.locate(str(run_dir)) == run_dir.resolve()
    rec.global_step = 5
    store.save(rec)
    assert store.load(rid).global_step == 5
    assert [r.run_id for r in store.list_runs()] == [rid]
    ro = RunStore(tmp_path / "reg", read_only=True)  # non-main ranks never write
    rec.global_step = 99
    ro.save(rec)
    assert store.load(rid).global_step == 5
    with pytest.raises(RunExistsError):
        store.create(rec, run_dir)
    with pytest.raises(RunNotFoundError) as ei:
        store.locate("ghost")
    assert str(tmp_path / "reg") in str(ei.value) and rid in str(ei.value)


def test_runs_dir_resolution_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from forgellm.experiments import resolve_runs_dir

    monkeypatch.delenv("FORGELLM_RUNS_DIR", raising=False)
    assert resolve_runs_dir().name == "runs"
    monkeypatch.setenv("FORGELLM_RUNS_DIR", str(tmp_path / "env"))
    assert resolve_runs_dir() == (tmp_path / "env").resolve()
    assert resolve_runs_dir(tmp_path / "flag") == (tmp_path / "flag").resolve()


# ----------------------------------------------------------------------------- trackers
def test_local_tracker_writes_only_numeric_metrics(tmp_path: Path) -> None:
    t = LocalTracker(tmp_path)
    t.log_metrics({"loss": 1.5, "name": "x", "flag": True, "n": 3}, step=7)
    row = json.loads((tmp_path / "metrics.jsonl").read_text(encoding="utf-8"))
    assert row["step"] == 7 and row["loss"] == 1.5 and row["n"] == 3 and "name" not in row and "flag" not in row


def test_failing_mirror_never_aborts_training(tmp_path: Path) -> None:
    class Broken(Tracker):
        name = "broken"

        def start_run(self, *a: Any, **k: Any) -> dict[str, Any]:
            raise RuntimeError("server down")

        def log_params(self, params: Any) -> None:
            raise RuntimeError("server down")

        def log_metrics(self, metrics: Any, step: int) -> None:
            raise RuntimeError("server down")

        def log_artifact(self, path: Any, artifact_path: Any = None) -> None:
            raise RuntimeError("server down")

        def set_tags(self, tags: Any) -> None:
            raise RuntimeError("server down")

        def end_run(self, status: str) -> None:
            raise RuntimeError("server down")

    tr = CompositeTracker(LocalTracker(tmp_path), [Broken()])
    info = tr.start_run("r", "e", {}, {})
    assert "error" in info["broken"]
    tr.log_metrics({"loss": 1.0}, 1)
    tr.end_run("completed")
    assert (tmp_path / "metrics.jsonl").exists()


def test_mlflow_tracker_real_file_store(tmp_path: Path, cfg_factory: Any) -> None:
    pytest.importorskip("mlflow")
    import mlflow

    cfg = cfg_factory(tracking={"backend": "mlflow", "experiment_name": "unit", "log_artifacts": True}, output={"directory": str(tmp_path / "out")})
    tr = build_tracker(cfg, tmp_path / "run")
    info = tr.start_run("run-1", "unit", cfg.to_dict(), {"owner": "me"})
    assert info["mlflow"]["backend"] == "mlflow" and info["mlflow"]["uri"].startswith(("file:", "sqlite:"))
    tr.log_metrics({"loss": 2.0, "grad_norm": float("nan")}, step=1)  # NaN is dropped, not sent
    tr.log_metrics({"loss": 1.0}, step=2)
    art = tmp_path / "report.json"
    art.write_text("{}", encoding="utf-8")
    tr.log_artifact(art)
    tr.end_run("completed")
    client = mlflow.MlflowClient(tracking_uri=info["mlflow"]["uri"])
    run = client.get_run(info["mlflow"]["mlflow_run_id"])
    assert run.info.status == "FINISHED" and run.data.tags["forgellm.run_id"] == "run-1" and run.data.tags["owner"] == "me"
    assert run.data.params["training.method"] == "lora" and run.data.params["experiment.seed"] == "7"
    hist = client.get_metric_history(run.info.run_id, "loss")
    assert [m.step for m in hist] == [1, 2]
    assert not client.get_metric_history(run.info.run_id, "grad_norm")
    assert any(a.path == "report.json" for a in client.list_artifacts(run.info.run_id))
    tr2 = build_tracker(cfg, tmp_path / "run2")
    tr2.start_run("run-2", "unit", {}, {})
    tr2.end_run("failed")
    assert client.get_run(tr2.mirrors[0].run_id).info.status == "FAILED"  # type: ignore[attr-defined]


def test_tracking_config_default_is_local_only(cfg_factory: Any, tmp_path: Path) -> None:
    cfg = cfg_factory()
    assert cfg.tracking.backend == "none" and not build_tracker(cfg, tmp_path).mirrors
    assert TrackingConfig().backend == "none"


# ----------------------------------------------------------------------------- distributed
def test_distributed_backends(monkeypatch: pytest.MonkeyPatch, cfg_factory: Any) -> None:
    for v in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "ACCELERATE_PROCESS_INDEX", "ACCELERATE_NUM_PROCESSES"):
        monkeypatch.delenv(v, raising=False)
    cfg = cfg_factory()
    single = build_backend(DistributedConfig())
    assert isinstance(single, NoDistributed) and single.is_main and single.world_size == 1 and single.validate(cfg, False).ok
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("LOCAL_RANK", "2")
    assert not single.validate(cfg, True).ok  # launched multi-process without distributed.backend
    acc = build_backend(DistributedConfig(backend="accelerate", ddp_find_unused_parameters=True))
    assert isinstance(acc, AccelerateBackend) and acc.rank == 2 and not acc.is_main and acc.world_size == 4
    assert not acc.validate(cfg, run_id_provided=False).ok  # shared --run-id is mandatory
    assert acc.validate(cfg, run_id_provided=True).ok
    assert acc.training_args(cfg)["ddp_find_unused_parameters"] is True
    monkeypatch.delenv("WORLD_SIZE")
    assert acc.training_args(cfg) == {}  # single process: no DDP settings leak in
    bad = DistributedConfig.model_construct(backend="fsdp")
    with pytest.raises(NotImplementedFeatureError):
        build_backend(bad)


# ----------------------------------------------------------------------------- callbacks
def test_nan_guard_raises_before_anything_is_checkpointed() -> None:
    from forgellm.callbacks import NaNGuardCallback

    cb = NaNGuardCallback()
    state = SimpleNamespace(global_step=12)
    assert cb.on_log(None, state, "ctl", logs={"loss": 1.2, "grad_norm": 0.3}) == "ctl"
    for key, val in (("loss", float("nan")), ("grad_norm", float("inf")), ("eval_loss", float("-inf"))):
        with pytest.raises(NonFiniteLossError, match=key):
            cb.on_log(None, state, "ctl", logs={key: val})


def test_stop_flag_callback_requests_save_and_stop() -> None:
    from forgellm.callbacks import StopFlagCallback
    from forgellm.core import StopFlag

    flag = StopFlag()
    cb = StopFlagCallback(flag)
    ctl = SimpleNamespace(should_save=False, should_training_stop=False)
    cb.on_step_end(None, None, ctl)
    assert not ctl.should_save and not ctl.should_training_stop
    flag.request("SIGTERM")
    cb.on_step_end(None, None, ctl)
    assert ctl.should_save and ctl.should_training_stop and flag.reason == "SIGTERM"


def test_final_step_callback_forces_eval_and_checkpoint() -> None:
    from forgellm.callbacks import FinalStepCallback

    cb = FinalStepCallback()
    args = SimpleNamespace(save_strategy="steps", eval_strategy="steps")
    ctl = SimpleNamespace(should_save=False, should_evaluate=False)
    cb.on_step_end(args, SimpleNamespace(max_steps=10, global_step=9), ctl)
    assert not ctl.should_save
    cb.on_step_end(args, SimpleNamespace(max_steps=10, global_step=10), ctl)
    assert ctl.should_save and ctl.should_evaluate


def test_graceful_signal_handler_sets_flag_and_restores() -> None:
    import signal

    from forgellm.core import StopFlag, graceful_signals

    flag = StopFlag()
    before = signal.getsignal(signal.SIGINT)
    with graceful_signals(flag):
        signal.raise_signal(signal.SIGINT)
        assert flag.is_set() and flag.reason == "SIGINT"
        with pytest.raises(KeyboardInterrupt):  # second interrupt aborts immediately
            signal.raise_signal(signal.SIGINT)
    assert signal.getsignal(signal.SIGINT) == before


# ----------------------------------------------------------------------------- OOM diagnostics
def test_oom_detection_and_diagnostics_keep_original_error(cfg_factory: Any) -> None:
    import torch

    class FakeOOM(RuntimeError):
        pass

    assert is_oom(torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB"))
    assert is_oom(FakeOOM("CUDA out of memory (simulated)"))
    assert not is_oom(RuntimeError("shape mismatch"))
    cfg = cfg_factory(training={"method": "full", "gradient_checkpointing": False, "per_device_train_batch_size": 8}, dataset={"max_seq_length": 4096})
    diag = diagnose_oom(FakeOOM("CUDA out of memory (simulated)"), cfg)
    assert "simulated" in diag["error"] and diag["config"]["per_device_train_batch_size"] == 8
    tips = " | ".join(diag["suggestions"])
    assert "gradient_checkpointing" in tips and "per_device_train_batch_size" in tips and "lora" in tips and "max_seq_length" in tips


# ----------------------------------------------------------------------------- import hygiene
def test_importing_package_and_cli_does_not_import_heavy_libraries() -> None:
    """Config validation and `doctor` must work before any torch/transformers import (no GPU init)."""
    code = (
        "import sys\n"
        "import forgellm, forgellm.config, forgellm.hardware, forgellm.storage, forgellm.data, forgellm.sdk\n"
        "import forgellm.cli.main\n"
        "from forgellm.config import load_config\n"
        "heavy = [m for m in ('torch','transformers','peft','trl','accelerate','datasets','mlflow','boto3','pyarrow') if m in sys.modules]\n"
        "print('HEAVY=' + ','.join(heavy))\n"
    )
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().endswith("HEAVY="), out.stdout


def test_nan_guard_tolerates_fp16_loss_scale_search_but_not_bad_loss() -> None:
    from forgellm.callbacks import NaNGuardCallback

    state = SimpleNamespace(global_step=1)
    cb = NaNGuardCallback(tolerate_grad_overflows=3)
    for _ in range(3):  # fp16 GradScaler: inf grad-norm while the scale is searched; optimizer step is skipped
        cb.on_log(None, state, "ctl", logs={"loss": 2.0, "grad_norm": float("inf")})
    cb.on_log(None, state, "ctl", logs={"loss": 2.0, "grad_norm": 1.0})  # recovered: counter resets
    for _ in range(3):
        cb.on_log(None, state, "ctl", logs={"loss": 2.0, "grad_norm": float("inf")})
    with pytest.raises(NonFiniteLossError, match="grad_norm"):  # persistent overflow is a real failure
        cb.on_log(None, state, "ctl", logs={"loss": 2.0, "grad_norm": float("inf")})
    with pytest.raises(NonFiniteLossError, match="loss"):  # a non-finite LOSS is always fatal, even in fp16
        NaNGuardCallback(tolerate_grad_overflows=30).on_log(None, state, "ctl", logs={"loss": float("nan")})


def test_git_info_degrades_to_null_outside_a_repository(tmp_path: Path) -> None:
    from forgellm.core.env import git_info

    assert git_info(tmp_path) == (None, None)  # tmp dirs are not inside a git repository
