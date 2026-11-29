"""Dataset formats, file types, column mapping and training options driven all the way through training."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from forgellm.core.engine import TrainingEngine
from forgellm.testing import write_jsonl

pytestmark = pytest.mark.integration

SMALL = {"training": {"max_steps": 3, "eval_strategy": "no"}, "evaluation": {"enabled": False}, "output": {"save_steps": 3}}


@pytest.fixture()
def engine(tmp_path: Path) -> TrainingEngine:
    return TrainingEngine(runs_dir=tmp_path / "reg")


def _instr(n: int, off: int = 0) -> list[dict[str, str]]:
    return [{"instruction": f"add numbers {i + off}", "input": f"{i} and {i + 1}" if i % 2 else "", "output": f"the sum {2 * i + 1} item {i + off}"} for i in range(n)]


@pytest.mark.parametrize("prompt_mode", ["plain", "chat_template"])
def test_instruction_format_trains_and_evaluates(prompt_mode: str, engine: TrainingEngine, cfg_factory: Any, tmp_path: Path) -> None:
    tr, va = write_jsonl(tmp_path / "i_tr.jsonl", _instr(24)), write_jsonl(tmp_path / "i_va.jsonl", _instr(6, 100))
    cfg = cfg_factory(
        dataset={"format": "instruction", "train_path": str(tr), "validation_path": str(va), "test_path": None, "prompt_mode": prompt_mode},
        training={"max_steps": 3, "eval_strategy": "steps", "eval_steps": 3}, evaluation={"use_splits": ["validation"], "compare_with_base": False, "num_samples": 1},
        output={"save_steps": 3},
    )
    rec = engine.train(cfg)
    assert rec.status == "completed", rec.failure
    rep = json.loads((Path(rec.run_dir) / "evaluation_report.json").read_text(encoding="utf-8"))
    assert rep["tuned"]["validation"]["loss"] > 0 and rep["tuned"]["validation"]["samples"]


@pytest.mark.parametrize("prompt_mode", ["plain", "chat_template"])
def test_prompt_completion_with_column_mapping_from_csv(prompt_mode: str, engine: TrainingEngine, cfg_factory: Any, tmp_path: Path) -> None:
    def write_csv(path: Path, rows: list[tuple[str, str]]) -> Path:
        with open(path, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["question", "answer"])
            w.writerows(rows)
        return path

    tr = write_csv(tmp_path / "tr.csv", [(f"what is {i} plus {i}, héllo?", f"it is {2 * i}") for i in range(24)])
    va = write_csv(tmp_path / "va.csv", [(f"what is {i} times {i}?", f"it is {i * i}") for i in range(30, 36)])
    cfg = cfg_factory(
        dataset={"format": "prompt_completion", "train_path": str(tr), "validation_path": str(va), "test_path": None,
                 "column_mapping": {"question": "prompt", "answer": "completion"}, "prompt_mode": prompt_mode},
        **SMALL,
    )
    rec = engine.train(cfg)
    assert rec.status == "completed", rec.failure


def test_parquet_source_trains(engine: TrainingEngine, cfg_factory: Any, tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    def write_pq(path: Path, off: int) -> Path:
        pq.write_table(pa.table({"messages": [[{"role": "user", "content": f"q {i + off}"}, {"role": "assistant", "content": f"a {i + off}"}] for i in range(20)]}), path)
        return path

    cfg = cfg_factory(dataset={"train_path": str(write_pq(tmp_path / "t.parquet", 0)), "validation_path": str(write_pq(tmp_path / "v.parquet", 500)), "test_path": None}, **SMALL)
    rec = engine.train(cfg)
    assert rec.status == "completed", rec.failure


@pytest.mark.parametrize("method", ["lora", "full"])
def test_gradient_checkpointing_and_warmup_steps(method: str, engine: TrainingEngine, cfg_factory: Any) -> None:
    cfg = cfg_factory(training={"method": method, "gradient_checkpointing": True, "warmup_steps": 1, "lr_scheduler": "linear", "max_steps": 3,
                                "eval_strategy": "no", "gradient_accumulation_steps": 2}, evaluation={"enabled": False}, output={"save_steps": 3})
    rec = engine.train(cfg)
    assert rec.status == "completed", rec.failure
    assert rec.global_step == 3


def test_epoch_based_save_and_eval_strategies(engine: TrainingEngine, cfg_factory: Any) -> None:
    cfg = cfg_factory(training={"max_steps": None, "epochs": 2, "eval_strategy": "epoch", "per_device_train_batch_size": 16},
                      output={"save_strategy": "epoch", "save_steps": None}, evaluation={"enabled": False})
    rec = engine.train(cfg)
    assert rec.status == "completed", rec.failure
    assert rec.eval_loss is not None and len(rec.checkpoint_paths) >= 2


def test_trailing_blank_lines_crlf_and_bom_are_tolerated(engine: TrainingEngine, cfg_factory: Any, tmp_path: Path) -> None:
    from forgellm.testing import synthetic_chat_rows

    rows = synthetic_chat_rows(30)
    p = tmp_path / "crlf.jsonl"
    p.write_bytes(b"\xef\xbb\xbf" + b"\r\n".join(json.dumps(r).encode() for r in rows) + b"\r\n\r\n\r\n")
    cfg = cfg_factory(dataset={"train_path": str(p), "validation_path": None, "test_path": None, "validation_split": 0.2}, **SMALL)
    rec = engine.train(cfg)
    assert rec.status == "completed", rec.failure
