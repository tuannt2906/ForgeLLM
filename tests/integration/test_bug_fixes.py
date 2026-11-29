"""Regression tests for bugs found in review (each failed before its fix)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from forgellm.config import config_from_dict
from forgellm.core.engine import TrainingEngine
from forgellm.core.stop import StopFlag
from forgellm.errors import ConfigError, RunExistsError
from tests.conftest import make_config_dict

pytestmark = pytest.mark.integration


def _relative_cfg(tmp_path: Path, model_dir: Path, data: dict[str, Path]) -> Any:
    """A config whose every local path is RELATIVE to tmp_path (as users write them)."""
    raw = make_config_dict(tmp_path, model_dir, data, training={"max_steps": 4, "eval_strategy": "no"},
                           evaluation={"enabled": False}, output={"save_steps": 2})
    rel = lambda p: os.path.relpath(p, tmp_path)  # noqa: E731
    raw["model"]["name_or_path"] = rel(raw["model"]["name_or_path"])
    for k in ("train_path", "validation_path", "test_path", "cache_dir"):
        raw["dataset"][k] = rel(raw["dataset"][k])
    raw["output"]["directory"] = rel(raw["output"]["directory"])
    return config_from_dict(raw)


def test_resume_and_evaluate_work_from_a_different_working_directory(
    tmp_path: Path, tiny_model_dir: Path, chat_data: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from transformers import TrainerCallback

    cfg = _relative_cfg(tmp_path, tiny_model_dir, chat_data)
    assert not Path(cfg.dataset.train_path).is_absolute()
    stop = StopFlag()

    class StopAt2(TrainerCallback):
        def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> Any:
            if state.global_step == 2:
                stop.request("test")
            return control

    monkeypatch.chdir(tmp_path)
    eng = TrainingEngine(runs_dir=tmp_path / "reg")
    rec = eng.train(cfg, stop=stop, extra_callbacks=[StopAt2()])
    assert rec.status == "interrupted"
    # the stored config is self-contained: no cwd-relative local paths
    for p in (rec.config["dataset"]["train_path"], rec.config["dataset"]["cache_dir"], rec.config["output"]["directory"], rec.config["model"]["name_or_path"]):
        assert Path(p).is_absolute(), p

    elsewhere = tmp_path / "somewhere" / "else"
    elsewhere.mkdir(parents=True)
    monkeypatch.chdir(elsewhere)
    done = eng.resume(rec.run_id)
    assert done.status == "completed", done.failure
    assert done.global_step == 4
    # evaluation of a finished run also works from yet another directory
    assert eng.evaluate(rec.run_id, compare_with_base=False).tuned


@pytest.mark.parametrize("bad", ["../escape", "a/b", "..", "has space", "x" * 200, "-leading", "back\\slash"])
def test_run_id_must_be_a_safe_name(bad: str, tmp_path: Path, cfg_factory: Any) -> None:
    with pytest.raises(ConfigError, match="run id"):
        TrainingEngine(runs_dir=tmp_path / "reg").train(cfg_factory(), run_id=bad)
    assert not (tmp_path / "escape").exists()


def test_reusing_a_run_id_is_a_clear_error_not_a_traceback(tmp_path: Path, cfg_factory: Any) -> None:
    eng = TrainingEngine(runs_dir=tmp_path / "reg")
    cfg = cfg_factory(training={"max_steps": 2, "eval_strategy": "no"}, evaluation={"enabled": False}, output={"save_steps": 2})
    eng.train(cfg, run_id="fixed-id-1")
    with pytest.raises(RunExistsError, match="fixed-id-1"):
        eng.train(cfg, run_id="fixed-id-1")


def test_tokenizer_remote_code_hint(tmp_path: Path, cfg_factory: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import transformers

    from forgellm.errors import ModelCompatibilityError
    from forgellm.tokenization.loader import load_tokenizer

    def boom(*a: Any, **k: Any) -> Any:
        raise ValueError("requires you to execute the tokenizer file in that repo ... set `trust_remote_code=True`")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", boom)
    cfg = cfg_factory(model={"trust_remote_code": True})
    with pytest.raises(ModelCompatibilityError, match=r"tokenizer\.trust_remote_code"):
        load_tokenizer(cfg.tokenizer, cfg.model)


def test_inspect_model_passes_trust_remote_code_to_the_tokenizer_probe(tiny_model_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import forgellm.tokenization.loader as loader
    from forgellm.models.inspection import inspect_model

    seen: dict[str, Any] = {}
    real = loader.load_tokenizer

    def spy(tcfg: Any, mcfg: Any) -> Any:
        seen["trust"] = tcfg.trust_remote_code
        return real(tcfg, mcfg)

    monkeypatch.setattr(loader, "load_tokenizer", spy)
    inspect_model(str(tiny_model_dir), local_files_only=True, trust_remote_code=True)
    assert seen["trust"] is True


def test_evaluate_cli_prints_the_real_report_path(cfg_factory: Any, tmp_path: Path) -> None:
    import subprocess
    import sys

    import yaml

    cfg = cfg_factory(output={"directory": str(tmp_path / "o")}, training={"max_steps": 2, "eval_steps": 2}, evaluation={"enabled": False})
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg.to_dict()), encoding="utf-8")
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "FORGELLM_RUNS_DIR": str(tmp_path / "reg"), "MLFLOW_DISABLE_AGENT_HINT": "1"}
    run = lambda *a: subprocess.run([sys.executable, "-m", "forgellm.cli.main", *a], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=600)  # noqa: E731
    import json

    rid = json.loads(run("train", "-c", str(p), "--json").stdout)["run_id"]
    ck = next((tmp_path / "o" / rid / "checkpoints").glob("checkpoint-*"))
    out = run("evaluate", "--run-id", rid, "--checkpoint", str(ck), "--no-compare").stdout.replace("\n", "")
    expected = str(tmp_path / "o" / rid / "evaluation_report.json")
    assert expected.replace(" ", "") in out.replace(" ", "")
