"""Gap-closing features: reproduce, profiling, disk-backed dedup, encoder-decoder (tier 2), benchmarks via the SDK."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from forgellm import sdk
from forgellm.config import config_from_dict
from forgellm.core.engine import TrainingEngine
from forgellm.testing import make_tiny_seq2seq_model, synthetic_instruction_rows, write_jsonl
from tests.conftest import make_config_dict

pytestmark = pytest.mark.integration


# ------------------------------------------------------------------ reproduce
def test_reproduce_reruns_from_the_recorded_config_and_matches(cfg_factory: Any, tmp_path: Path) -> None:
    cfg = cfg_factory(output={"directory": str(tmp_path / "o1")}, evaluation={"enabled": False})
    eng = TrainingEngine(runs_dir=tmp_path / "reg")
    first = eng.train(cfg)
    rep = eng.reproduce(first.run_id)
    assert rep["new_run_id"] != first.run_id and rep["original_run_id"] == first.run_id
    assert all(rep["inputs_identical"].values()), rep["inputs_identical"]
    assert rep["metrics"]["train_loss"]["within_tolerance"] is True, rep["metrics"]
    assert rep["reproduced"] is True
    new = next(r for r in sdk.list_runs(tmp_path / "reg") if r.run_id == rep["new_run_id"])
    assert new.tags.get("reproduces") == first.run_id


def test_reproduce_refuses_a_run_that_did_not_complete(cfg_factory: Any, tmp_path: Path) -> None:
    from forgellm.errors import TrainingError

    cfg = cfg_factory(output={"directory": str(tmp_path / "o2")}, evaluation={"enabled": False})
    eng = TrainingEngine(runs_dir=tmp_path / "reg")
    rec = eng.train(cfg)
    from forgellm.experiments import RunStore

    store = RunStore(tmp_path / "reg")
    r = store.load(str(store.locate(rec.run_id)))
    r.status = "failed"
    store.save(r)
    with pytest.raises(TrainingError, match="only completed runs"):
        eng.reproduce(rec.run_id)


# ------------------------------------------------------------------ benchmark profiling
def test_benchmark_records_memory_timeline_and_optional_profile(cfg_factory: Any, tmp_path: Path) -> None:
    cfg = cfg_factory(output={"directory": str(tmp_path / "bench_out")})
    rep = sdk.benchmark(cfg, steps=4, runs_dir=tmp_path / "reg", profile=True)
    events = [m["event"] for m in rep["memory_timeline"]]
    assert events == ["train_begin", "after_first_step", "train_end"], events
    assert rep["profile"] is not None and Path(rep["profile"]["trace"]).is_file()
    assert rep["profile"]["top_ops"] and rep["profile"]["top_ops"][0]["calls"] >= 1
    plain = sdk.benchmark(cfg_factory(output={"directory": str(tmp_path / "bench_out2")}), steps=2, runs_dir=tmp_path / "reg")
    assert plain["profile"] is None and plain["memory_timeline"]


# ------------------------------------------------------------------ disk-backed dedup
def test_disk_dedup_backend_is_equivalent_to_memory(cfg_factory: Any, tmp_path: Path) -> None:
    rows = synthetic_instruction_rows(30)
    rows += rows[:10] + [dict(r, output=r["output"].upper()) for r in rows[:5]]  # exact dupes + near dupes
    reports = {}
    for backend in ("memory", "disk"):
        path = write_jsonl(tmp_path / backend / "train.jsonl", rows)
        cfg = cfg_factory(dataset={"train_path": str(path), "validation_path": None, "test_path": None, "format": "instruction",
                                   "quality": {"dedup": "normalized", "dedup_backend": backend}, "cache_dir": str(tmp_path / f"c_{backend}")},
                          training={"eval_strategy": "no"}, evaluation={"enabled": False})
        rep = sdk.validate_data(cfg)
        reports[backend] = rep
        assert not list((tmp_path / f"c_{backend}").rglob("*.sqlite")), "temporary key index must be removed"
    m, d = reports["memory"].report, reports["disk"].report
    assert m.splits["train"].valid == d.splits["train"].valid == 30
    assert m.splits["train"].duplicates == d.splits["train"].duplicates == 15


def test_keysets_agree_and_handle_the_full_64_bit_range(tmp_path: Path) -> None:
    from forgellm.data.keyset import DiskKeySet, MemoryKeySet

    keys = [0, 1, 2**63 - 1, 2**63, 2**64 - 1, 12345, 12345, 0, 2**63]
    mem, disk = MemoryKeySet(), DiskKeySet(tmp_path / "k.sqlite", commit_every=2)
    assert [mem.add_new(k) for k in keys] == [disk.add_new(k) for k in keys] == [True] * 6 + [False] * 3
    disk.close()
    assert not (tmp_path / "k.sqlite").exists()


# ------------------------------------------------------------------ multiple choice through the SDK
def test_evaluate_extra_multiple_choice_set_via_sdk(cfg_factory: Any, tmp_path: Path) -> None:
    cfg = cfg_factory(output={"directory": str(tmp_path / "o3")}, evaluation={"enabled": False})
    eng = TrainingEngine(runs_dir=tmp_path / "reg")
    rec = eng.train(cfg)
    mc = write_jsonl(tmp_path / "mc.jsonl", [{"question": f"q{i} two plus two", "choices": ["four", "five", "six"], "answer": "four"} for i in range(8)])
    rep = sdk.evaluate(rec.run_id, eval_data=[("mc", str(mc))], eval_format="multiple_choice", compare_with_base=False, runs_dir=tmp_path / "reg")
    res = rep.tuned["mc"]
    assert res.n_evaluated == 8 and 0.0 <= res.text_metrics["accuracy"] <= 1.0 and res.loss is None


# ------------------------------------------------------------------ tier 2: encoder-decoder
def _seq2seq_cfg(tmp_path: Path, model_dir: Path, method: str = "lora") -> dict[str, Any]:
    rows = synthetic_instruction_rows(40, seed=3)
    data = {"train": write_jsonl(tmp_path / "s2s" / "train.jsonl", rows[:32]), "validation": write_jsonl(tmp_path / "s2s" / "val.jsonl", rows[32:])}
    over: dict[str, Any] = {
        "dataset": {"format": "instruction", "prompt_mode": "plain", "max_seq_length": 48},
        "training": {"method": method, "max_steps": 4, "learning_rate": 1e-2},
        "lora": {"r": 4, "alpha": 8, "dropout": 0.0, "target_modules": "auto"},
        "evaluation": {"enabled": True, "num_samples": 2, "compare_with_base": False, "generation": {"max_new_tokens": 6, "do_sample": False}},
        "output": {"directory": str(tmp_path / "s2s_out"), "export_on_finish": ["adapter"] if method == "lora" else ["full"]},
    }
    over["hardware"] = {"attention": "eager"}
    return make_config_dict(tmp_path, model_dir, data, **over)


@pytest.mark.parametrize("family", ["t5", "bart"])
def test_seq2seq_lora_trains_evaluates_generates_and_merges(family: str, tmp_path: Path) -> None:
    model_dir = make_tiny_seq2seq_model(tmp_path / f"tiny-{family}", family=family)
    cfg = config_from_dict(_seq2seq_cfg(tmp_path, model_dir))
    eng = TrainingEngine(runs_dir=tmp_path / "reg")
    rec = eng.train(cfg)
    assert rec.status == "completed" and rec.model_family == "seq2seq" and rec.global_step == 4
    assert rec.train_loss is not None and rec.eval_loss is not None and rec.eval_loss > 0
    report = json.loads(Path(rec.evaluation_report).read_text(encoding="utf-8")) if rec.evaluation_report else None
    assert report is not None and all(len(s["samples"]) == 2 and "generation" in s["samples"][0] for s in report["tuned"].values())
    out = sdk.generate(["Add the numbers (case 1)"], run_id=rec.run_id, max_new_tokens=6, runs_dir=tmp_path / "reg")
    assert isinstance(out[0]["generation"], str)
    ref = eng.export(rec.run_id, "merged")  # merge + logits-equivalence check on an encoder-decoder
    assert ref is not None


def test_seq2seq_rejects_unsupported_combinations(tmp_path: Path) -> None:
    model_dir = make_tiny_seq2seq_model(tmp_path / "tiny-t5", family="t5")
    d = _seq2seq_cfg(tmp_path, model_dir)
    bad_format = {**d, "dataset": {**d["dataset"], "format": "chat"}}
    pre = sdk.preflight(config_from_dict(bad_format), runs_dir=tmp_path / "reg")
    assert not pre.ok and any(c.id == "model.seq2seq_format" and c.status == "fail" for c in pre.report.checks)
    dpo = {**d, "training": {**d["training"], "objective": "dpo"}, "dataset": {**d["dataset"], "format": "preference"}}
    pre = sdk.preflight(config_from_dict(dpo), runs_dir=tmp_path / "reg")
    assert not pre.ok
    qlora = {**d, "training": {**d["training"], "method": "qlora"}, "quantization": {"enabled": True, "bits": 4}}
    assert not sdk.preflight(config_from_dict(qlora), runs_dir=tmp_path / "reg").ok


def test_seq2seq_encoder_masks_nothing_it_should_not(tmp_path: Path) -> None:
    from forgellm.tokenization import TokenizerAdapter
    from forgellm.tokenization.seq2seq import Seq2SeqCollator, Seq2SeqEncoder

    model_dir = make_tiny_seq2seq_model(tmp_path / "t5", family="t5")
    cfg = config_from_dict(_seq2seq_cfg(tmp_path, model_dir))
    bundle = TokenizerAdapter(cfg.tokenizer, cfg.model).load()
    enc = Seq2SeqEncoder(bundle, cfg.dataset, cfg.tokenizer)
    out = enc.encode({"instruction": "say hi", "input": "", "output": "hello world"}, "instruction")
    ex = out.examples[0]
    eos = bundle.tokenizer.eos_token_id
    assert ex["labels"][-1] == eos and ex["input_ids"][-1] == eos and all(t != -100 for t in ex["labels"])
    batch = Seq2SeqCollator(bundle.tokenizer.pad_token_id)([ex, {"input_ids": ex["input_ids"][:3], "labels": ex["labels"][:2]}])
    assert batch["labels"][1, 2:].eq(-100).all() and batch["attention_mask"][1, 3:].eq(0).all()
    with pytest.raises(Exception, match="not supported for encoder-decoder"):
        enc.encode({"messages": []}, "chat")


# ------------------------------------------------------------------ named adapter classes
def test_named_adapter_classes_compose_the_pipeline(tiny_model_dir: Path, cfg_factory: Any) -> None:
    from forgellm.models import ModelLoader
    from forgellm.models.registry import default_registry
    from forgellm.tokenization import BUILTIN_TEMPLATES, ChatTemplateAdapter, TokenizerAdapter

    cfg = cfg_factory()
    bundle = TokenizerAdapter(cfg.tokenizer, cfg.model).load()
    assert bundle.tokenizer.chat_template and "chatml" in BUILTIN_TEMPLATES
    assert TokenizerAdapter(cfg.tokenizer, cfg.model).validate(bundle).ok
    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    tpl = ChatTemplateAdapter(bundle.tokenizer, cfg.tokenizer)
    full = tpl.render(msgs)
    assert tpl.has_template and full
    spans = tpl.spans(msgs, full)
    assert spans and all(a < b for a, b in spans)
    assert ModelLoader.__name__ == "ModelLoader" and default_registry() is not None


# ------------------------------------------------------------------ bf16 on CPU
def test_bf16_training_runs_on_cpu(cfg_factory: Any, tmp_path: Path) -> None:
    import math

    cfg = cfg_factory(hardware={"precision": "bf16"}, output={"directory": str(tmp_path / "bf16")}, evaluation={"enabled": False})
    rec = TrainingEngine(runs_dir=tmp_path / "reg").train(cfg)
    assert rec.status == "completed", rec.failure
    assert rec.resolved_hardware["precision"] == "bf16" and rec.train_loss is not None and math.isfinite(rec.train_loss)
