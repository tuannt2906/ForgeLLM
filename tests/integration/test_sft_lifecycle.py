"""End-to-end on CPU with a tiny local model: train -> checkpoint -> resume -> evaluate -> export."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from forgellm.artifacts import ArtifactManager
from forgellm.checkpoints import CheckpointManager
from forgellm.core.engine import TrainingEngine
from forgellm.core.stop import StopFlag
from forgellm.errors import CheckpointNotFoundError, RunNotFoundError, TrainingError
from forgellm.experiments import RunStore

pytestmark = pytest.mark.integration


@pytest.fixture()
def engine(tmp_path: Path) -> TrainingEngine:
    return TrainingEngine(runs_dir=tmp_path / "registry")


def test_sft_lora_end_to_end(engine: TrainingEngine, cfg_factory: Any, tmp_path: Path) -> None:
    cfg = cfg_factory(output={"export_on_finish": ["adapter"]})
    rec = engine.train(cfg)
    assert rec.status == "completed", rec.failure
    run_dir = Path(rec.run_dir)

    # ---- run metadata (requirements §11)
    assert rec.run_id.startswith("tiny_test-") and rec.model_id == str(cfg.model.name_or_path)
    assert rec.dataset_fingerprint and rec.dataset_version and rec.tokenizer_fingerprint
    assert rec.config_hash == cfg.config_hash() and rec.hardware_profile == "cpu_test"
    assert rec.start_time and rec.end_time and rec.duration_s and rec.duration_s > 0
    assert rec.global_step == 4 and rec.train_loss is not None and rec.eval_loss is not None
    assert rec.software_versions["torch"]
    # git metadata: a 40-hex commit inside a repository, null (never an error) outside one
    assert rec.git_commit is None or (len(rec.git_commit) == 40 and rec.git_dirty is not None)
    for name in ("run.json", "config.resolved.yaml", "environment.json", "preflight.json", "metrics.jsonl", "evaluation_report.json"):
        assert (run_dir / name).exists(), name

    # ---- registry locator works from the run id alone
    store = RunStore(tmp_path / "registry")
    assert store.load(rec.run_id).run_id == rec.run_id
    with pytest.raises(RunNotFoundError, match="registry"):
        store.load("does-not-exist")

    # ---- metrics
    lines = [json.loads(x) for x in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any("loss" in x for x in lines) and any("eval_loss" in x for x in lines)

    # ---- checkpoints: completion markers, last + resumable
    mgr = CheckpointManager(run_dir / "checkpoints", cfg.output.retention)
    cks = mgr.list()
    assert [c.step for c in cks] == [2, 4]
    assert all((Path(c.path) / "adapter_model.safetensors").exists() and c.has_optimizer_state for c in cks)
    assert rec.last_checkpoint == cks[-1].path

    # ---- evaluation report: honest, structured
    rep = json.loads((run_dir / "evaluation_report.json").read_text(encoding="utf-8"))
    assert {"validation", "test"} <= set(rep["tuned"])
    v = rep["tuned"]["validation"]
    assert v["loss"] > 0 and v["perplexity"] > 1 and v["target_tokens"] > 0
    assert v["perplexity"] == pytest.approx(math.exp(v["loss"]), rel=1e-9)  # exp(total NLL / total tokens)
    assert rep["base"] is not None and "validation" in rep["comparison"]  # before/after
    assert rep["eval_sets"][0]["fingerprint"] and rep["eval_sets"][0]["overlap_with_train"] == 0
    assert any("does NOT prove" in c for c in rep["caveats"])
    assert len(v["samples"]) == 2 and all("generation" in s for s in v["samples"])

    # ---- export: adapter + tokenizer + config + metadata + manifest, verifiable
    art = Path(rec.artifact_paths["adapter"][0])
    for name in ("adapter_model.safetensors", "adapter_config.json", "tokenizer_config.json", "training_config.yaml", "model_metadata.json", "manifest.json"):
        assert (art / name).exists(), name
    assert ArtifactManager.verify(art) == []
    meta = json.loads((art / "model_metadata.json").read_text(encoding="utf-8"))
    assert meta["run_id"] == rec.run_id and meta["dataset"]["fingerprint"] == rec.dataset_fingerprint
    (art / "adapter_model.safetensors").write_bytes(b"corrupted")
    assert any("checksum" in p for p in ArtifactManager.verify(art))


def test_evaluate_and_export_existing_run(engine: TrainingEngine, cfg_factory: Any) -> None:
    rec = engine.train(cfg_factory(evaluation={"enabled": False}))
    assert rec.status == "completed" and rec.evaluation_report is None
    report = engine.evaluate(rec.run_id, compare_with_base=False)
    assert report.base is None and report.tuned["validation"].loss is not None
    ref = engine.export(rec.run_id, "adapter")
    ref2 = engine.export(rec.run_id, "adapter")
    assert (ref.version, ref2.version) == (1, 2)  # artifact versioning
    assert engine.export(rec.run_id, "merged").kind == "merged"
    assert ArtifactManager.verify(ref.path) == []


def test_merged_export_matches_adapter_model(engine: TrainingEngine, cfg_factory: Any) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rec = engine.train(cfg_factory(evaluation={"enabled": False}))
    ref = engine.export(rec.run_id, "merged")
    merged_dir = Path(ref.path)
    meta = json.loads((merged_dir / "model_metadata.json").read_text(encoding="utf-8"))
    assert meta["merge"]["max_abs_logit_diff"] < 1e-3
    assert (merged_dir / "tokenizer_config.json").exists()
    m = AutoModelForCausalLM.from_pretrained(str(merged_dir))
    tok = AutoTokenizer.from_pretrained(str(merged_dir))
    ids = tok("the quick brown fox", return_tensors="pt")
    assert torch.isfinite(m(**ids).logits).all()


def test_graceful_interrupt_then_resume(engine: TrainingEngine, cfg_factory: Any) -> None:
    from transformers import TrainerCallback

    stop = StopFlag()

    class StopAtStep(TrainerCallback):
        def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> Any:
            if state.global_step == 1:
                stop.request("test")
            return control

    cfg = cfg_factory(training={"max_steps": 6}, output={"save_steps": 3})
    rec = engine.train(cfg, stop=stop, extra_callbacks=[StopAtStep()])
    assert rec.status == "interrupted"
    assert rec.global_step == 1 and rec.last_checkpoint is not None
    assert Path(rec.last_checkpoint).name == "checkpoint-1"
    assert (Path(rec.last_checkpoint) / "optimizer.pt").exists() and (Path(rec.last_checkpoint) / "forgellm_checkpoint.json").exists()

    resumed = engine.resume(rec.run_id)
    assert resumed.status == "completed", resumed.failure
    assert resumed.run_id == rec.run_id and resumed.resume_count == 1 and resumed.global_step == 6
    steps = [json.loads(x)["step"] for x in (Path(resumed.run_dir) / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert max(steps) == 6
    assert [e["type"] for e in resumed.events].count("resumed") == 1
    with pytest.raises(TrainingError, match="already completed"):
        engine.resume(rec.run_id)


def test_resume_ignores_incomplete_checkpoint(engine: TrainingEngine, cfg_factory: Any) -> None:
    rec = engine.train(cfg_factory())
    ck_dir = Path(rec.run_dir) / "checkpoints"
    (ck_dir / "checkpoint-99").mkdir()  # crashed mid-save: no completion marker
    (ck_dir / "checkpoint-99" / "partial.bin").write_bytes(b"x")
    mgr = CheckpointManager(ck_dir, cfg_factory().output.retention)
    assert mgr.latest() is not None and mgr.latest().step == 4  # type: ignore[union-attr]
    assert [p.name for p in mgr.incomplete()] == ["checkpoint-99"]


def test_resume_without_checkpoint_fails_clearly(engine: TrainingEngine, cfg_factory: Any) -> None:
    cfg = cfg_factory(output={"save_strategy": "no"}, training={"eval_strategy": "no"}, evaluation={"enabled": False})
    rec = engine.train(cfg)
    store = RunStore(engine.runs_dir)
    r = store.load(rec.run_id)
    r.status = "interrupted"
    store.save(r)
    # save_strategy 'no' only leaves a model-only final checkpoint (exportable, but no optimizer/trainer state)
    assert not any(c.resumable for c in CheckpointManager(Path(rec.run_dir) / "checkpoints", cfg.output.retention).list())
    with pytest.raises(CheckpointNotFoundError):
        engine.resume(rec.run_id)


def test_failure_is_recorded(engine: TrainingEngine, cfg_factory: Any) -> None:
    from transformers import TrainerCallback

    class Boom(TrainerCallback):
        def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> Any:
            raise RuntimeError("synthetic failure")

    with pytest.raises(RuntimeError, match="synthetic"):
        engine.train(cfg_factory(), extra_callbacks=[Boom()])
    rec = RunStore(engine.runs_dir).list_runs()[-1]
    assert rec.status == "failed" and rec.failure and rec.failure["type"] == "RuntimeError"
    assert (Path(rec.run_dir) / "failure.json").exists()
