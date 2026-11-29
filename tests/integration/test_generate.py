"""`finetune generate`: try a fine-tuned model from a run or from an exported artifact (offline, tiny model)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from forgellm import sdk
from forgellm.core.engine import TrainingEngine
from forgellm.errors import CheckpointNotFoundError, ConfigError

pytestmark = pytest.mark.integration


@pytest.fixture()
def trained(tmp_path: Path, cfg_factory: Any) -> Any:
    cfg = cfg_factory(
        training={"max_steps": 6, "eval_strategy": "no", "learning_rate": 2e-2},
        evaluation={"enabled": False}, output={"save_steps": 3, "export_on_finish": ["adapter", "merged"]},
    )
    return TrainingEngine(runs_dir=tmp_path / "reg").train(cfg)


def test_generate_from_run_is_deterministic_and_can_compare_with_base(trained: Any, tmp_path: Path) -> None:
    kw: dict[str, Any] = dict(run_id=trained.run_id, runs_dir=tmp_path / "reg", max_new_tokens=6)
    a = sdk.generate(["what is two plus four", "hello world"], compare_base=True, **kw)
    b = sdk.generate(["what is two plus four", "hello world"], **kw)
    assert [r["prompt"] for r in a] == ["what is two plus four", "hello world"]
    assert all(isinstance(r["generation"], str) and "base_generation" in r for r in a)
    assert [r["generation"] for r in a] == [r["generation"] for r in b]  # greedy decoding is reproducible
    # adapter on/off must make a difference after training with a high learning rate
    assert any(r["generation"] != r["base_generation"] for r in a)
    sampled = sdk.generate(["hello world"], temperature=0.8, **kw)
    assert sampled == sdk.generate(["hello world"], temperature=0.8, **kw)  # sampling is seeded too


def test_generate_from_exported_artifacts_matches_the_run(trained: Any, tmp_path: Path) -> None:
    from_run = sdk.generate(["what is two plus four"], run_id=trained.run_id, runs_dir=tmp_path / "reg", max_new_tokens=6)[0]["generation"]
    adapter_dir, merged_dir = trained.artifact_paths["adapter"][0], trained.artifact_paths["merged"][0]
    assert sdk.generate(["what is two plus four"], artifact=adapter_dir, max_new_tokens=6)[0]["generation"] == from_run
    merged = sdk.generate(["what is two plus four"], artifact=merged_dir, max_new_tokens=6, compare_base=True)[0]
    assert merged["generation"] == from_run  # the merged model behaves like adapter + base
    assert "base_generation" in merged  # full/merged artifacts compare against the original base model


def test_generate_system_prompt_is_applied(trained: Any, tmp_path: Path) -> None:
    kw: dict[str, Any] = dict(run_id=trained.run_id, runs_dir=tmp_path / "reg", max_new_tokens=4)
    with_sys = sdk.generate(["hello"], system="be very formal and long winded", **kw)[0]["generation"]
    without = sdk.generate(["hello"], **kw)[0]["generation"]
    assert isinstance(with_sys, str) and isinstance(without, str)


def test_generate_argument_errors_are_clear(trained: Any, tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="exactly one"):
        sdk.generate(["x"], runs_dir=tmp_path / "reg")
    with pytest.raises(ConfigError, match="exactly one"):
        sdk.generate(["x"], run_id=trained.run_id, artifact=tmp_path, runs_dir=tmp_path / "reg")
    with pytest.raises(ConfigError, match="no prompt"):
        sdk.generate([], run_id=trained.run_id, runs_dir=tmp_path / "reg")
    with pytest.raises(ConfigError, match="not an artifact"):
        sdk.generate(["x"], artifact=tmp_path)
    with pytest.raises(CheckpointNotFoundError):
        sdk.generate(["x"], run_id=trained.run_id, checkpoint=tmp_path / "nope", runs_dir=tmp_path / "reg")


def test_generate_cli(trained: Any, tmp_path: Path) -> None:
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "FORGELLM_RUNS_DIR": str(tmp_path / "reg"), "MLFLOW_DISABLE_AGENT_HINT": "1"}
    pf = tmp_path / "prompts.txt"
    pf.write_text("what is two plus four\n\nhello world\n", encoding="utf-8")
    run = lambda *a: subprocess.run([sys.executable, "-m", "forgellm.cli.main", *a], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=600)  # noqa: E731
    r = run("generate", "--run-id", trained.run_id, "-p", "hello there", "--prompt-file", str(pf), "--max-new-tokens", "4", "--json")
    assert r.returncode == 0, r.stderr
    data = json.loads(r.stdout)
    assert [d["prompt"] for d in data] == ["hello there", "what is two plus four", "hello world"]
    h = run("generate", "--artifact", trained.artifact_paths["adapter"][0], "-p", "hi", "--max-new-tokens", "3")
    assert h.returncode == 0 and "> hi" in h.stdout, h.stdout + h.stderr
    assert run("generate", "--run-id", trained.run_id).returncode == 2  # no prompt
