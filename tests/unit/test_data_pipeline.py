"""Dataset validation, dedup, splitting, leakage, reports, fingerprints, readers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from forgellm.config import QualityRules
from forgellm.data import DataPipeline, load_prepared
from forgellm.data.formats import Reason, RecordProcessor
from forgellm.data.readers import iter_raw
from forgellm.data.split import assign_split
from forgellm.errors import DataError
from forgellm.testing import synthetic_chat_rows, write_jsonl
from forgellm.tokenization import TokenizerBundle, tokenizer_fingerprint


def bundle_for(tok: Any) -> TokenizerBundle:
    return TokenizerBundle(tok, "tiny", None, tokenizer_fingerprint(tok), "tokenizer", "native")


def chat(u: str, a: str) -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}]}


# ----------------------------------------------------------------------------- record validation
def test_record_processor_reasons() -> None:
    rp = RecordProcessor("chat", QualityRules())
    cases = {
        Reason.WRONG_TYPE: "not a dict",
        Reason.EMPTY_RECORD: {"messages": []},
        Reason.NULL_VALUE: {"messages": None},
        Reason.INVALID_ROLE: {"messages": [{"role": "robot", "content": "x"}]},
        Reason.NO_ASSISTANT: {"messages": [{"role": "user", "content": "x"}]},
        Reason.EMPTY_FIELD: {"messages": [{"role": "user", "content": "  "}, {"role": "assistant", "content": "ok"}]},
    }
    for reason, row in cases.items():
        res = rp.process(row)
        assert res.record is None, reason
        assert res.rejection is not None
        assert res.rejection.reason == reason, (reason, res.rejection)
    assert rp.process({"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": None}]}).rejection.reason == Reason.NULL_VALUE
    assert rp.process({"unrelated": 1}).rejection.reason == Reason.EMPTY_RECORD
    ins = RecordProcessor("instruction", QualityRules())
    assert ins.process({"instruction": "only this"}).rejection.reason == Reason.MISSING_FIELD


def test_normalization_and_formats() -> None:
    rp = RecordProcessor("instruction", QualityRules())
    out = rp.process({"instruction": "  Add\r\n ", "output": "ok", "extra": 1, "input": None})
    assert out.record == {"instruction": "Add", "output": "ok", "input": ""}
    assert out.unknown_fields == ["extra"]
    kto = RecordProcessor("kto", QualityRules())
    assert kto.process({"prompt": "p", "completion": "c", "label": "true"}).record["label"] is True  # type: ignore[index]
    assert kto.process({"prompt": "p", "completion": "c", "label": "maybe"}).rejection.reason == Reason.INVALID_LABEL  # type: ignore[union-attr]
    mapped = RecordProcessor("prompt_completion", QualityRules(), {"question": "prompt", "answer": "completion"})
    assert mapped.process({"question": "q", "answer": "a"}).record == {"prompt": "q", "completion": "a"}


# ----------------------------------------------------------------------------- pipeline
def test_pipeline_reports_everything_and_never_drops_silently(cfg_factory: Any, tiny_tokenizer: Any, tmp_path: Path) -> None:
    rows: list[Any] = synthetic_chat_rows(30, seed=3)
    rows.append(chat("dup question", "dup answer"))
    rows.append(chat("dup question", "dup answer"))
    rows.append(chat("  DUP   question ", "dup answer"))  # only caught by normalized dedup
    rows.append({"messages": [{"role": "robot", "content": "x"}]})
    rows.append({"messages": None})
    rows.append({})
    train = tmp_path / "mixed.jsonl"
    with open(train, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
        fh.write("{not json}\n")
        fh.write("\n")  # blank line is not a record
    cfg = cfg_factory(
        dataset={"train_path": str(train), "validation_path": None, "test_path": None, "validation_split": 0.2, "quality": {"max_invalid_fraction": 0.5, "dedup": "normalized"}},
        training={"eval_strategy": "no"},
    )
    prepared = DataPipeline(cfg, bundle=bundle_for(tiny_tokenizer)).run(mode="prepare")
    rep = prepared.report
    tr, va = rep.splits["train"], rep.splits["validation"]
    # every row read is accounted for: valid + invalid + duplicates + leakage
    assert rep.total_samples == len(rows) + 1
    assert rep.valid_samples + rep.invalid_samples + rep.duplicate_samples == rep.total_samples
    assert rep.duplicate_samples == 2
    assert rep.rejection_totals()[Reason.PARSE_ERROR.value] == 1
    assert rep.rejection_totals()[Reason.INVALID_ROLE.value] == 1
    assert tr.valid + va.valid == 30 + 1
    assert va.total == 0  # derived split: rows are attributed to the train source
    assert tr.token_length is not None and tr.token_length.max >= tr.token_length.mean  # type: ignore[operator]
    assert tr.token_length.p50 <= tr.token_length.p99  # type: ignore[operator]
    assert tr.estimated_size_bytes > 0 and tr.token_histogram
    rejected = [json.loads(line) for line in (Path(prepared.directory) / "rejected.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rejected) == rep.invalid_samples + rep.duplicate_samples
    assert {r["reason"] for r in rejected} >= {"parse_error", "invalid_role", "duplicate"}
    assert (Path(prepared.directory) / "quality_report.json").exists()
    assert prepared.version.fingerprint == rep.fingerprint


def test_max_invalid_fraction_fails_early_but_writes_report(cfg_factory: Any, tiny_tokenizer: Any, tmp_path: Path) -> None:
    rows = synthetic_chat_rows(10) + [{"messages": None}] * 10
    train = write_jsonl(tmp_path / "bad.jsonl", rows)
    cfg = cfg_factory(dataset={"train_path": str(train), "validation_path": None, "validation_split": 0.2}, training={"eval_strategy": "no"})
    with pytest.raises(DataError, match="invalid"):
        DataPipeline(cfg, bundle=bundle_for(tiny_tokenizer)).run(mode="prepare")
    reports = list(Path(cfg.dataset.cache_dir).rglob("quality_report.json"))
    assert reports, "the quality report must be written before the failure is raised"


def test_hash_split_is_deterministic_and_keeps_duplicates_together() -> None:
    keys = [f"record-{i}" for i in range(2000)]
    a = [assign_split(k, 1, 0.1, 0.1) for k in keys]
    b = [assign_split(k, 1, 0.1, 0.1) for k in reversed(keys)][::-1]
    assert a == b  # order independent
    assert 120 < a.count("validation") < 280 and 120 < a.count("test") < 280
    assert [assign_split(k, 2, 0.1, 0.1) for k in keys] != a  # seed matters


@pytest.mark.parametrize("policy,expect", [("error", "leakage"), ("remove_from_train", None), ("warn", None)])
def test_leakage_policies(cfg_factory: Any, tiny_tokenizer: Any, tmp_path: Path, policy: str, expect: str | None) -> None:
    rows = synthetic_chat_rows(20, seed=5)
    train = write_jsonl(tmp_path / "t.jsonl", rows)
    val = write_jsonl(tmp_path / "v.jsonl", [rows[0], chat("only in validation", "yes")])
    cfg = cfg_factory(dataset={"train_path": str(train), "validation_path": str(val), "quality": {"leakage_policy": policy}})
    pipe = DataPipeline(cfg, bundle=bundle_for(tiny_tokenizer))
    if expect:
        with pytest.raises(DataError, match=expect):
            pipe.run(mode="prepare")
        return
    prepared = pipe.run(mode="prepare")
    assert prepared.report.cross_split_overlap == {"train&validation": 1}
    n_train = prepared.report.splits["train"].valid
    assert n_train == (19 if policy == "remove_from_train" else 20)


def test_cache_reuse_fingerprint_stability_and_change(cfg_factory: Any, tiny_tokenizer: Any, tmp_path: Path) -> None:
    cfg = cfg_factory()
    p1 = DataPipeline(cfg, bundle=bundle_for(tiny_tokenizer)).run(mode="prepare")
    p2 = DataPipeline(cfg, bundle=bundle_for(tiny_tokenizer)).run(mode="prepare")
    assert not p1.from_cache and p2.from_cache
    assert p1.fingerprint == p2.fingerprint and p1.directory == p2.directory
    assert load_prepared(p1.directory).fingerprint == p1.fingerprint
    # same canonical content => same dataset fingerprint even when tokenization settings differ
    p3 = DataPipeline(cfg_factory(dataset={"max_seq_length": 96}), bundle=bundle_for(tiny_tokenizer)).run(mode="prepare")
    assert p3.fingerprint == p1.fingerprint and p3.directory != p1.directory
    # different data => different fingerprint
    new_train = write_jsonl(tmp_path / "other.jsonl", synthetic_chat_rows(48, seed=99))
    p4 = DataPipeline(cfg_factory(dataset={"train_path": str(new_train)}), bundle=bundle_for(tiny_tokenizer)).run(mode="prepare")
    assert p4.fingerprint != p1.fingerprint


def test_validate_mode_leaves_no_cache(cfg_factory: Any, tiny_tokenizer: Any) -> None:
    cfg = cfg_factory()
    res = DataPipeline(cfg, bundle=bundle_for(tiny_tokenizer)).run(mode="validate")
    assert res.report.valid_samples > 0
    assert not Path(cfg.dataset.cache_dir).exists() or not list(Path(cfg.dataset.cache_dir).rglob("_COMPLETE"))


def test_packing_output(cfg_factory: Any, tiny_tokenizer: Any) -> None:
    cfg = cfg_factory(dataset={"packing": True, "max_seq_length": 160})
    prep = DataPipeline(cfg, bundle=bundle_for(tiny_tokenizer)).run(mode="prepare")
    path = prep.training_path("train")
    assert path is not None and path.name == "train.packed.jsonl"
    seqs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert all(len(s["input_ids"]) <= 160 and "position_ids" in s for s in seqs)
    assert prep.report.splits["train"].packed_sequences == len(seqs)
    assert len(seqs) < prep.report.splits["train"].encoded


def test_no_tokenizer_gives_char_stats_only(cfg_factory: Any) -> None:
    res = DataPipeline(cfg_factory(), bundle=None).run(mode="validate")
    tr = res.report.splits["train"]
    assert tr.token_length is None and tr.char_length.mean
    assert any("no tokenizer" in w for w in res.report.warnings)


# ----------------------------------------------------------------------------- readers
def test_readers_csv_json_parquet(tmp_path: Path) -> None:
    csv_p = tmp_path / "d.csv"
    with open(csv_p, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["prompt", "completion"])
        w.writeheader()
        w.writerow({"prompt": "héllo, \"quoted\"", "completion": "wörld"})
    assert [i.data for i in iter_raw(str(csv_p))] == [{"prompt": 'héllo, "quoted"', "completion": "wörld"}]

    json_p = tmp_path / "d.json"
    json_p.write_text(json.dumps({"data": [{"a": 1}, {"a": 2}]}), encoding="utf-8")
    assert [i.data for i in iter_raw(str(json_p))] == [{"a": 1}, {"a": 2}]

    import pyarrow as pa
    import pyarrow.parquet as pq

    pq_p = tmp_path / "d.parquet"
    pq.write_table(pa.table({"prompt": ["a", "b", "c"], "completion": ["x", "y", "z"]}), pq_p)
    items = list(iter_raw(str(pq_p), chunk_size=2, max_samples=3))
    assert [i.data["prompt"] for i in items] == ["a", "b", "c"]  # type: ignore[index]

    bad = tmp_path / "bad.jsonl"
    bad.write_bytes(b'{"a": 1}\n\xff\xfe broken\n{"a": 3}\n')
    got = list(iter_raw(str(bad)))
    assert [g.error is None for g in got] == [True, False, True]
    with pytest.raises(DataError, match="not found"):
        list(iter_raw(str(tmp_path / "missing.jsonl")))
    (tmp_path / "x.unknownext").write_text("{}", encoding="utf-8")
    with pytest.raises(DataError, match="infer"):
        list(iter_raw(str(tmp_path / "x.unknownext")))


def test_utf8_roundtrip_for_unicode_content(cfg_factory: Any, tiny_tokenizer: Any, tmp_path: Path) -> None:
    rows = synthetic_chat_rows(10) + [chat("Xin chào, bạn khỏe không? 你好 😀", "Tôi khỏe, cảm ơn! ✓")]
    train = write_jsonl(tmp_path / "u.jsonl", rows)
    cfg = cfg_factory(dataset={"train_path": str(train), "validation_path": None, "validation_split": 0.2}, training={"eval_strategy": "no"})
    prep = DataPipeline(cfg, bundle=bundle_for(tiny_tokenizer)).run(mode="prepare")
    text = "".join((prep.canonical(s) or Path(".")).read_text(encoding="utf-8") for s in prep.splits)
    assert "Tôi khỏe" in text and "😀" in text
