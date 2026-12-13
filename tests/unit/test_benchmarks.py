"""Benchmark-style evaluation: multiple-choice log-likelihood scoring, ROUGE-L, record validation."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from forgellm.config import QualityRules
from forgellm.data.formats import Reason, RecordProcessor
from forgellm.evaluation.metrics import rouge_l, token_f1


def test_rouge_l_known_values() -> None:
    assert rouge_l("the cat sat on the mat", "the cat sat on the mat") == 1.0
    assert rouge_l("a b c", "x y z") == 0.0
    # LCS("the cat sat", "the big cat sat down") = 3 -> P=1, R=3/5 -> F1 = 0.75
    assert rouge_l("the cat sat", "the big cat sat down") == pytest.approx(0.75)
    assert rouge_l("", "") == 1.0 and rouge_l("a", "") == 0.0
    assert rouge_l("Dog   BIT man", "dog bit man") == 1.0  # case/whitespace-insensitive like the other metrics
    assert rouge_l("c b a", "a b c") == pytest.approx(2 / 6)  # order matters (LCS=1), unlike token_f1
    assert token_f1("c b a", "a b c") == 1.0


def test_multiple_choice_record_validation() -> None:
    rp = RecordProcessor("multiple_choice", QualityRules())
    ok = rp.process({"question": " 2+2? ", "choices": ["3", "4", "5"], "answer": 1})
    assert ok.record == {"question": "2+2?", "choices": ["3", "4", "5"], "answer": 1}
    # the answer may be an index, a letter, a numeric string or the choice text
    for ans in (1, 1.0, "B", "b", "1", "4"):
        assert rp.process({"question": "q", "choices": ["3", "4", "5"], "answer": ans}).record["answer"] == 1  # type: ignore[index]
    bad = {
        "answer out of range": {"question": "q", "choices": ["a", "b"], "answer": 5},
        "answer not a choice": {"question": "q", "choices": ["a", "b"], "answer": "zzz"},
        "bool answer": {"question": "q", "choices": ["a", "b"], "answer": True},
        "one choice": {"question": "q", "choices": ["a"], "answer": 0},
        "duplicate choices": {"question": "q", "choices": ["a", "a"], "answer": 0},
        "empty choice": {"question": "q", "choices": ["a", " "], "answer": 0},
        "non-string choice": {"question": "q", "choices": ["a", 2], "answer": 0},
    }
    for label, row in bad.items():
        res = rp.process(row)
        assert res.record is None and res.rejection is not None, label
    assert rp.process({"question": "q", "choices": ["a", "b"]}).rejection.reason == Reason.MISSING_FIELD  # type: ignore[union-attr]
    assert rp.process({"question": "q", "choices": '["x", "y"]', "answer": "y"}).record["answer"] == 1  # type: ignore[index]  # CSV-style JSON string


def _engine_and_model(tiny_model_dir: Path, tmp_path: Path) -> tuple[Any, Any, Any]:
    from transformers import AutoModelForCausalLM

    from forgellm.config import config_from_dict
    from forgellm.evaluation.engine import EvaluationEngine
    from forgellm.tokenization import TokenizerAdapter

    cfg = config_from_dict({
        "experiment": {"name": "t"}, "model": {"name_or_path": str(tiny_model_dir), "local_files_only": True},
        "dataset": {"train_path": "x.jsonl", "format": "chat", "max_seq_length": 64},
        "training": {"method": "lora", "learning_rate": 1e-4}, "output": {"directory": str(tmp_path), "save_steps": 10},
    })
    bundle = TokenizerAdapter(cfg.tokenizer, cfg.model).load()
    model = AutoModelForCausalLM.from_pretrained(str(tiny_model_dir)).eval()
    return EvaluationEngine(cfg, bundle, "cpu"), model, bundle


def test_multiple_choice_scoring_matches_an_independent_reference(tiny_model_dir: Path, tmp_path: Path) -> None:
    import torch

    from forgellm.evaluation.engine import SetResult
    from forgellm.evaluation.sets import EvalSet

    eng, model, bundle = _engine_and_model(tiny_model_dir, tmp_path)
    tok = bundle.tokenizer
    words = ["the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "hello", "world", "capital", "france", "paris", "berlin", "rome"]
    records = []
    for i in range(24):
        choices = [f"{words[(i + k) % len(words)]} {words[(i * 3 + k) % len(words)]}" for k in range(4)]
        records.append({"question": f"question {i} about {words[i % len(words)]}", "choices": choices, "answer": i % 4})

    def reference(rec: dict[str, Any]) -> tuple[int, int]:
        prompt = f"{rec['question']}\nAnswer:"
        n_prefix = len(tok(prompt, add_special_tokens=False)["input_ids"])
        lls = []
        for c in rec["choices"]:
            ids = tok(prompt + " " + c, add_special_tokens=False, return_tensors="pt")["input_ids"]
            with torch.no_grad():
                logp = torch.log_softmax(model(input_ids=ids).logits[0].float(), dim=-1)
            lls.append(sum(float(logp[t - 1, ids[0, t]]) for t in range(n_prefix, ids.shape[1])))
        norm = [ll / len(c) for ll, c in zip(lls, rec["choices"], strict=True)]
        return max(range(4), key=lls.__getitem__), max(range(4), key=norm.__getitem__)

    expected = [reference(r) for r in records]
    exp_acc = sum(p == r["answer"] for (p, _), r in zip(expected, records, strict=True)) / len(records)
    exp_norm = sum(n == r["answer"] for (_, n), r in zip(expected, records, strict=True)) / len(records)

    es = EvalSet(name="mc", role="external", format="multiple_choice", records=records, fingerprint="x", metrics=["accuracy", "accuracy_norm"])
    res = SetResult(name="mc", role="external", n_records=len(records))
    eng._multiple_choice(model, es, res)
    assert res.n_evaluated == len(records)
    assert res.text_metrics["accuracy"] == pytest.approx(exp_acc, abs=1e-9)
    assert res.text_metrics["accuracy_norm"] == pytest.approx(exp_norm, abs=1e-9)
    assert any("chance level" in n and "0.250" in n for n in res.notes)
    assert 0.0 <= res.text_metrics["accuracy"] <= 1.0 and math.isfinite(exp_acc)
