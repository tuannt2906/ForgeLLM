"""`finetune init`: recommendation logic (pure) and the generated, validated configuration."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from forgellm.config import load_config
from forgellm.errors import ConfigError
from forgellm.hardware.detect import GB
from forgellm.models import default_registry
from forgellm.scaffold import build_config, count_jsonl_rows, recommend_training, resolve_revision
from tests.unit.test_hardware import A100, LLAMA8B, RTX2060, fake_system

CAPS = default_registry().find("llama").capabilities  # type: ignore[union-attr]


def rec(budget_gb: float, **kw: Any) -> Any:
    args: dict[str, Any] = dict(budget_bytes=int(budget_gb * GB), seq_len=2048, precision="bf16", attention="sdpa", bnb_available=True, cuda=True)
    args.update(kw)
    return recommend_training(LLAMA8B, CAPS, **args)


def test_big_gpu_prefers_lora_and_never_picks_full_implicitly() -> None:
    r = rec(80)
    assert r.method == "lora" and r.fits and r.estimate is not None and r.estimate.verdict == "fits"
    assert r.per_device_batch * r.grad_accum >= 8 and r.gradient_checkpointing  # 8B model => checkpointing on
    assert r.learning_rate == 2e-4 and r.optimizer == "adamw_torch"
    assert rec(80, method="full").method == "full"  # only when asked for explicitly


def test_smaller_gpu_falls_back_to_qlora_with_8bit_optimizer() -> None:
    r = rec(24)
    assert r.method == "qlora" and r.optimizer == "paged_adamw_8bit" and r.fits


def test_qlora_requires_cuda_and_bitsandbytes() -> None:
    r = rec(24, bnb_available=False)
    assert r.method == "lora" and not r.fits and any("qlora skipped" in n for n in r.notes)
    assert any("WARNING" in n for n in r.notes)
    r2 = rec(24, cuda=False)
    assert r2.method == "lora" and not r2.fits


def test_nothing_fits_is_reported_loudly_not_hidden() -> None:
    r = rec(6)
    assert not r.fits and r.per_device_batch == 1 and any("WARNING" in n for n in r.notes)


def test_batch_shrinks_to_fit_and_effective_batch_is_kept() -> None:
    big, tight = rec(80), rec(21, seq_len=4096)
    assert tight.per_device_batch <= big.per_device_batch
    assert tight.per_device_batch * tight.grad_accum in (16, 8, 12, 14, 15, 16)  # ~16 effective
    assert rec(80, objective="dpo").learning_rate == 5e-6  # objective-specific defaults


def test_resolve_revision_local_offline_and_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert resolve_revision(str(tmp_path), None, offline=False) == (None, None)  # a local directory needs no pin
    assert resolve_revision("org/model", "v1", offline=True) == ("v1", None)
    import huggingface_hub

    class Info:
        sha = "a" * 40

    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", lambda self, m, revision=None: Info())
    sha, note = resolve_revision("org/model", None, offline=False)
    assert sha == "a" * 40 and "pinned" in str(note)

    def boom(self: Any, m: str, revision: Any = None) -> Any:
        raise ConnectionError("offline")

    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", boom)
    sha2, note2 = resolve_revision("org/model", None, offline=False)
    assert sha2 == "main" and "pin model.revision yourself" in str(note2)  # degrades, never blocks


def test_count_jsonl_rows(tmp_path: Path) -> None:
    p = tmp_path / "d.jsonl"
    p.write_text('{"a":1}\n\n{"a":2}\n', encoding="utf-8")
    assert count_jsonl_rows(str(p)) == 2 and count_jsonl_rows("s3://b/k.jsonl") is None and count_jsonl_rows(str(tmp_path / "x.csv")) is None


def test_build_config_for_a_local_model_is_valid_and_complete(tiny_model_dir: Path, chat_data: dict[str, Path], tmp_path: Path) -> None:
    cfg, r, validated, notes = build_config(
        model=str(tiny_model_dir), train=str(chat_data["train"]), validation=str(chat_data["validation"]), test=str(chat_data["test"]),
        offline=True, seq_len=64, system=fake_system([], cuda=False),
    )
    assert validated.training.method == "lora" == r.method and validated.hardware.profile == "auto"
    assert validated.dataset.max_seq_length == 64 and validated.dataset.validation_path == str(chat_data["validation"])
    assert "revision" not in cfg["model"] and validated.model.local_files_only
    assert any("steps per epoch" in n for n in notes) and any("no usable GPU" in n for n in notes)
    assert validated.output.export_on_finish == ["adapter"] and validated.output.retention.keep_last == 3


def test_build_config_without_validation_file_holds_out_a_split(tiny_model_dir: Path, chat_data: dict[str, Path]) -> None:
    cfg, _r, validated, notes = build_config(model=str(tiny_model_dir), train=str(chat_data["train"]), offline=True, seq_len=64, system=fake_system([], cuda=False))
    assert validated.dataset.validation_split == 0.05 and any("held out" in n for n in notes) and "validation_path" not in cfg["dataset"]


def test_format_must_match_objective(tiny_model_dir: Path, chat_data: dict[str, Path]) -> None:
    with pytest.raises(ConfigError, match="--format preference"):
        build_config(model=str(tiny_model_dir), train=str(chat_data["train"]), objective="dpo", data_format="chat", offline=True)
    with pytest.raises(ConfigError, match="objective 'sft'"):
        build_config(model=str(tiny_model_dir), train=str(chat_data["train"]), data_format="preference", offline=True)


def test_template_less_tokenizer_gets_an_explicit_chatml_note(tmp_path: Path, chat_data: dict[str, Path]) -> None:
    from forgellm.testing import build_tiny_tokenizer, make_tiny_model

    d = make_tiny_model(tmp_path / "m", family="llama")
    tok = build_tiny_tokenizer()
    tok.chat_template = None
    tok.save_pretrained(d)
    (d / "chat_template.jinja").unlink(missing_ok=True)
    _cfg, _r, validated, notes = build_config(model=str(d), train=str(chat_data["train"]), offline=True, seq_len=64, system=fake_system([], cuda=False))
    assert validated.tokenizer.chat_template == "chatml" and any("chatml was added" in n for n in notes)


def test_cli_init_writes_a_config_that_loads_and_can_be_dry_run(tiny_model_dir: Path, chat_data: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "cfg" / "my.yaml"
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "MLFLOW_DISABLE_AGENT_HINT": "1"}
    run = lambda *a: subprocess.run([sys.executable, "-m", "forgellm.cli.main", *a], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=600)  # noqa: E731
    r = run("init", "--model", str(tiny_model_dir), "--train", str(chat_data["train"]), "--validation", str(chat_data["validation"]),
            "--offline", "--seq-len", "64", "--out", str(out), "--output-dir", str(tmp_path / "o"), "--json")
    assert r.returncode == 0, r.stderr
    info = json.loads(r.stdout)
    assert info["path"] == str(out) and info["method"] == "lora"
    text = out.read_text(encoding="utf-8")
    assert text.startswith("# Generated by `finetune init`") and "Decisions" in text
    cfg = load_config(out)  # identical validation path as any hand-written config
    assert cfg.dataset.train_path == str(chat_data["train"])
    assert yaml.safe_load(text)["training"]["method"] == "lora"
    again = run("init", "--model", str(tiny_model_dir), "--train", str(chat_data["train"]), "--offline", "--out", str(out))
    assert again.returncode == 2 and "already exists" in again.stderr  # never overwrites silently
    dry = run("train", "-c", str(out), "--dry-run", "--set", "hardware.profile=cpu_test", "--set", "hardware.precision=fp32")
    assert dry.returncode == 0, dry.stdout + dry.stderr
    assert A100.index == 0 and RTX2060.index == 0  # keep the shared fixtures referenced
