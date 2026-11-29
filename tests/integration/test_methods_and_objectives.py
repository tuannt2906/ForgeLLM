"""Other methods/objectives on CPU with the tiny model: full FT, CPT, DPO, ORPO, KTO, packing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from forgellm.core.engine import TrainingEngine
from forgellm.testing import write_jsonl

pytestmark = pytest.mark.integration


@pytest.fixture()
def engine(tmp_path: Path) -> TrainingEngine:
    return TrainingEngine(runs_dir=tmp_path / "registry")


def test_full_finetuning_updates_all_weights(engine: TrainingEngine, cfg_factory: Any) -> None:
    import torch
    from safetensors.torch import load_file

    cfg = cfg_factory(training={"method": "full", "learning_rate": 1e-3, "optimizer": "adamw_torch"}, evaluation={"enabled": False},
                      output={"export_on_finish": ["full"]})
    rec = engine.train(cfg)
    assert rec.status == "completed", rec.failure
    ck = Path(rec.last_checkpoint)  # type: ignore[arg-type]
    assert (ck / "model.safetensors").exists() and (ck / "optimizer.pt").exists()
    base = load_file(str(Path(cfg.model.name_or_path) / "model.safetensors"))
    tuned = load_file(str(ck / "model.safetensors"))
    changed = [k for k in base if k in tuned and not torch.equal(base[k], tuned[k])]
    assert len(changed) > len(base) // 2, "full fine-tuning must update most parameters"
    assert Path(rec.artifact_paths["full"][0], "tokenizer_config.json").exists()
    # an adapter export from a full-FT run is refused with a clear message
    from forgellm.errors import ModelCompatibilityError

    with pytest.raises(ModelCompatibilityError, match="full"):
        engine.export(rec.run_id, "adapter")
    # evaluate works on full-FT checkpoints (loads the checkpoint as the model)
    rep = engine.evaluate(rec.run_id, compare_with_base=True)
    assert rep.base is not None and rep.tuned["validation"].loss < rep.base["validation"].loss


def test_continued_pretraining(engine: TrainingEngine, cfg_factory: Any, tmp_path: Path) -> None:
    rows = [{"text": f"document {i}: " + "the quick brown fox jumps over the lazy dog " * (3 + i % 5)} for i in range(40)]
    train = write_jsonl(tmp_path / "cpt_train.jsonl", rows[:32])
    val = write_jsonl(tmp_path / "cpt_val.jsonl", rows[32:])
    cfg = cfg_factory(
        dataset={"format": "text", "train_path": str(train), "validation_path": str(val), "test_path": None, "max_seq_length": 48},
        training={"objective": "cpt", "method": "full", "learning_rate": 1e-3},
        evaluation={"use_splits": ["validation"], "compare_with_base": False},
    )
    rec = engine.train(cfg)
    assert rec.status == "completed", rec.failure
    assert rec.eval_loss is not None


def test_packing_trains(engine: TrainingEngine, cfg_factory: Any) -> None:
    cfg = cfg_factory(dataset={"packing": True, "max_seq_length": 160}, evaluation={"enabled": False},
                      training={"per_device_train_batch_size": 2})
    rec = engine.train(cfg)
    assert rec.status == "completed", rec.failure
    pre = json.loads((Path(rec.run_dir) / "preflight.json").read_text(encoding="utf-8"))
    assert any(c["id"] == "packing_attention" for c in pre["report"]["checks"])  # cross-example attention warning


@pytest.mark.parametrize("objective", ["dpo", "orpo", "kto"])
def test_preference_objectives(objective: str, engine: TrainingEngine, cfg_factory: Any, pref_data: dict[str, Path], tmp_path: Path) -> None:
    train, val = pref_data["train"], pref_data["validation"]
    fmt = "preference"
    if objective == "kto":
        rows = []
        for line in train.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            rows.append({"prompt": r["prompt"], "completion": r["chosen"], "label": True})
            rows.append({"prompt": r["prompt"], "completion": r["rejected"], "label": False})
        train = write_jsonl(tmp_path / "kto_train.jsonl", rows)
        vrows = []
        for line in val.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            vrows += [{"prompt": r["prompt"], "completion": r["chosen"], "label": True}, {"prompt": r["prompt"], "completion": r["rejected"], "label": False}]
        val = write_jsonl(tmp_path / "kto_val.jsonl", vrows)
        fmt = "kto"
    cfg = cfg_factory(
        dataset={"format": fmt, "train_path": str(train), "validation_path": str(val), "test_path": None, "max_seq_length": 64},
        training={"objective": objective, "method": "lora", "learning_rate": 1e-3, "per_device_train_batch_size": 4,
                  "max_steps": 3, "eval_strategy": "no"},
        evaluation={"use_splits": ["validation"], "compare_with_base": False, "num_samples": 1},
        output={"save_steps": 3},
    )
    rec = engine.train(cfg)
    assert rec.status == "completed", rec.failure
    assert rec.global_step == 3 and rec.last_checkpoint
    assert (Path(rec.last_checkpoint) / "adapter_model.safetensors").exists()
    if objective == "dpo":  # preference evaluation reports implicit preference accuracy, not perplexity
        rep = json.loads((Path(rec.run_dir) / "evaluation_report.json").read_text(encoding="utf-8"))
        v = rep["tuned"]["validation"]
        assert v["perplexity"] is None and v["preference_accuracy"] is not None
