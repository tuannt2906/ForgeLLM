"""Public Python SDK. The CLI is a thin layer over these functions.

    from forgellm import sdk
    cfg = sdk.load_config("configs/experiments/qwen_sft.yaml", overrides=["training.learning_rate=1e-4"])
    sdk.preflight(cfg).report.raise_if_failed()
    record = sdk.train(cfg)
    sdk.evaluate(record.run_id)
    sdk.export(record.run_id, "merged")

All heavy imports (torch/transformers/peft/trl) happen lazily inside the functions that need them.
"""

from __future__ import annotations

import platform
import sys
from pathlib import Path
from typing import Any

from forgellm import __version__
from forgellm.checks import CheckReport
from forgellm.config import ForgeConfig, load_config
from forgellm.errors import ForgeError
from forgellm.experiments.records import RunRecord, RunStore, resolve_runs_dir

__all__ = [
    "benchmark",
    "doctor",
    "evaluate",
    "export",
    "generate",
    "init_config",
    "inspect_model",
    "inspect_run",
    "list_runs",
    "load_config",
    "preflight",
    "prepare_data",
    "reproduce",
    "resume",
    "train",
    "validate_data",
]


def _cfg(cfg: ForgeConfig | str | Path, overrides: list[str] | None = None) -> ForgeConfig:
    return cfg if isinstance(cfg, ForgeConfig) else load_config(cfg, overrides or [])


# ----------------------------------------------------------------------------- environment
def doctor(path: str | Path = ".") -> dict[str, Any]:
    """Inspect the machine and report what the framework can do here (never allocates GPU memory)."""
    from forgellm.config.hardware import HardwareConfig
    from forgellm.hardware.compat import TESTED_RANGES, check_versions
    from forgellm.hardware.detect import detect_system
    from forgellm.hardware.profiles import builtin_profiles, resolve_hardware

    system = detect_system(probe_torch=True, disk_path=path)
    rep = CheckReport(title="doctor")
    rep.add("python", "pass" if sys.version_info >= (3, 11) else "fail", f"Python {platform.python_version()}",
            None if sys.version_info >= (3, 11) else "Python 3.11+ is required")
    if system.torch_version is None:
        rep.add("torch", "warn", "PyTorch is not installed: training, evaluation and model inspection are unavailable", "pip install 'forgellm[train]'")
    elif system.torch_cuda_available:
        rep.add("cuda", "pass", f"CUDA available (torch {system.torch_version}, CUDA {system.torch_cuda_build}, {system.gpu_count} GPU(s))")
    elif system.has_cuda_gpu:
        rep.add("cuda", "warn", f"{system.gpu_count} NVIDIA GPU(s) found but torch {system.torch_version} cannot use CUDA", "Install a CUDA build of PyTorch that matches the driver")
    else:
        rep.add("cuda", "info", "no NVIDIA GPU detected: only the cpu_test profile (tiny models) is usable")
    for g in system.gpus:
        bf16 = g.supports_bf16
        rep.add(f"gpu.{g.index}", "info", f"{g.name}: {g.total_gb:.1f} GB total, compute capability {g.compute_capability}, "
                f"bf16={'yes' if bf16 else 'no' if bf16 is False else 'unknown'}, flash-attn-capable={g.supports_flash_attention}")
    check_versions(rep, required=set())
    for opt, extra in (("bitsandbytes", "quant"), ("flash_attn", "flash"), ("mlflow", "tracking"), ("boto3", "s3"), ("deepspeed", "deepspeed")):
        v = system.libraries.get(opt)
        rep.add(f"optional.{opt}", "pass" if v else "info", f"{opt} {v or 'not installed'}" + ("" if v else f" (pip install 'forgellm[{extra}]')"))
    if system.disk_free_gb is not None:
        rep.add("disk", "pass" if system.disk_free_gb > 5 else "warn", f"{system.disk_free_gb:.1f} GB free at {system.disk_path}")
    rep.add("ram", "pass" if system.ram_available_gb > 4 else "warn", f"{system.ram_available_gb:.1f} / {system.ram_total_gb:.1f} GB RAM available")
    hw = CheckReport()
    resolved = resolve_hardware(HardwareConfig(), system, hw)
    rep.add("profile.auto", "info", f"profile 'auto' would select '{resolved.profile.name}' with {resolved.precision} / {resolved.attention}"
            + ("" if hw.ok else f" (not usable: {hw.format_failures()})"))
    return {
        "forgellm_version": __version__,
        "system": system.model_dump(mode="json"),
        "checks": rep.model_dump(mode="json"),
        "profiles": {k: v.model_dump(mode="json") for k, v in builtin_profiles().items()},
        "tested_ranges": [r.__dict__ for r in TESTED_RANGES],
        "ok": rep.ok,
        "runs_registry": str(resolve_runs_dir()),
    }


def inspect_model(model: str, *, revision: str | None = None, trust_remote_code: bool = False,
                  offline: bool = False, validate: bool = True, budget_gb: float | None = None,
                  seq_len: int = 2048, batch_size: int = 1) -> Any:
    """Compatibility report for a model id or local directory (no weights are loaded)."""
    from forgellm.models.inspection import inspect_model as _inspect

    return _inspect(model, revision=revision, trust_remote_code=trust_remote_code, local_files_only=offline,
                    validate=validate, budget_gb=budget_gb, seq_len=seq_len, batch_size=batch_size)


# ----------------------------------------------------------------------------- data
def _bundle(cfg: ForgeConfig, tokenize: bool) -> Any:
    if not tokenize:
        return None
    from forgellm.tokenization.loader import load_tokenizer

    return load_tokenizer(cfg.tokenizer, cfg.model)


def _task(cfg: ForgeConfig) -> str:
    """causal_lm or seq2seq: only source->target formats can belong to an encoder-decoder model."""
    if cfg.dataset.format not in {"instruction", "prompt_completion"}:
        return "causal_lm"
    from forgellm.models.inspection import detect_task

    return detect_task(cfg.model)


def validate_data(cfg: ForgeConfig | str | Path, *, tokenize: bool = True, overrides: list[str] | None = None) -> Any:
    """Run the full data pipeline in a scratch directory and return the :class:`PreparedData` (report only)."""
    from forgellm.data.pipeline import DataPipeline

    c = _cfg(cfg, overrides)
    bundle = None
    if tokenize:
        try:
            bundle = _bundle(c, True)
        except ForgeError as exc:
            from forgellm.log import get_logger

            get_logger("sdk").warning("tokenizer unavailable; reporting character statistics only: %s", exc)
    return DataPipeline(c, bundle=bundle, task=_task(c)).run(mode="validate")


def prepare_data(cfg: ForgeConfig | str | Path, *, overrides: list[str] | None = None, force: bool = False) -> Any:
    """Validate, normalise, split, tokenize and cache the dataset; returns :class:`PreparedData`."""
    from forgellm.data.pipeline import DataPipeline

    c = _cfg(cfg, overrides)
    return DataPipeline(c, bundle=_bundle(c, True), task=_task(c)).run(mode="prepare", force=force)


# ----------------------------------------------------------------------------- training lifecycle
def _engine(runs_dir: str | Path | None) -> Any:
    from forgellm.core.engine import TrainingEngine

    return TrainingEngine(runs_dir=runs_dir)


def init_config(
    *, model: str, train: str, data_format: str = "chat", validation: str | None = None, test: str | None = None,
    objective: str = "sft", method: str = "auto", name: str | None = None, seq_len: int = 2048,
    revision: str | None = None, pin_revision: bool = True, offline: bool = False, trust_remote_code: bool = False,
    output_dir: str | None = None, write_to: str | Path | None = None, force: bool = False,
) -> dict[str, Any]:
    """Build (and optionally write) a validated configuration for ``model`` + dataset from the detected hardware.

    Returns ``{"config": dict, "yaml": str, "notes": [...], "method": ..., "fits": bool, "path": str | None}``.
    """
    from forgellm.errors import ConfigError
    from forgellm.scaffold import build_config, render_yaml

    cfg, rec, _validated, notes = build_config(
        model=model, train=train, data_format=data_format, validation=validation, test=test, objective=objective, method=method,
        name=name, seq_len=seq_len, revision=revision, pin_revision=pin_revision, offline=offline,
        trust_remote_code=trust_remote_code, output_dir=output_dir,
    )
    text = render_yaml(cfg, notes, model=model)
    path: str | None = None
    if write_to is not None:
        p = Path(write_to)
        if p.exists() and not force:
            raise ConfigError(f"{p} already exists (use --force to overwrite)")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        path = str(p)
    return {"config": cfg, "yaml": text, "notes": notes, "method": rec.method, "fits": rec.fits, "path": path}


def preflight(cfg: ForgeConfig | str | Path, *, overrides: list[str] | None = None, runs_dir: str | Path | None = None) -> Any:
    """Hardware/model/config checks only. Returns a ``PreflightResult`` (``.report``, ``.memory``, ...)."""
    pf, _ = _engine(runs_dir).preflight_only(_cfg(cfg, overrides))
    return pf


def train(cfg: ForgeConfig | str | Path, *, run_id: str | None = None, overrides: list[str] | None = None,
          runs_dir: str | Path | None = None) -> RunRecord:
    return _engine(runs_dir).train(_cfg(cfg, overrides), run_id=run_id)


def resume(run_id: str, *, checkpoint: str | Path | None = None, runs_dir: str | Path | None = None) -> RunRecord:
    return _engine(runs_dir).resume(run_id, checkpoint=checkpoint)


def evaluate(run_id: str, *, which: str = "auto", checkpoint: str | Path | None = None,
             eval_data: list[tuple[str, str]] | None = None, compare_with_base: bool | None = None,
             eval_format: str | None = None, runs_dir: str | Path | None = None) -> Any:
    return _engine(runs_dir).evaluate(run_id, which=which, checkpoint=checkpoint, extra_datasets=eval_data,
                                      compare_with_base=compare_with_base, extra_format=eval_format)


def export(run_id: str, fmt: str = "adapter", *, which: str = "auto", checkpoint: str | Path | None = None,
           runs_dir: str | Path | None = None) -> Any:
    return _engine(runs_dir).export(run_id, fmt, which=which, checkpoint=checkpoint)


def generate(
    prompts: list[str], *, run_id: str | None = None, artifact: str | Path | None = None, system: str | None = None,
    which: str = "auto", checkpoint: str | Path | None = None, max_new_tokens: int = 128, temperature: float = 0.0,
    compare_base: bool = False, runs_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Generate text with a run's checkpoint (``run_id``) or an exported artifact directory (``artifact``)."""
    return _engine(runs_dir).generate(
        prompts, run_id=run_id, artifact=artifact, system=system, which=which, checkpoint=checkpoint,
        max_new_tokens=max_new_tokens, temperature=temperature, compare_base=compare_base,
    )


def reproduce(run_id: str, *, new_run_id: str | None = None, tolerance: float = 1e-3,
              runs_dir: str | Path | None = None) -> dict[str, Any]:
    """Re-run a completed run from its recorded configuration and compare inputs and final losses."""
    return _engine(runs_dir).reproduce(run_id, new_run_id=new_run_id, tolerance=tolerance)


def benchmark(cfg: ForgeConfig | str | Path, *, steps: int = 10, overrides: list[str] | None = None,
              runs_dir: str | Path | None = None, profile: bool = False) -> dict[str, Any]:
    return _engine(runs_dir).benchmark(_cfg(cfg, overrides), steps=steps, profile=profile)


# ----------------------------------------------------------------------------- runs
def list_runs(runs_dir: str | Path | None = None) -> list[RunRecord]:
    return RunStore(runs_dir).list_runs()


def inspect_run(run_id: str, *, runs_dir: str | Path | None = None) -> dict[str, Any]:
    """Run record plus live checkpoint/artifact listings."""
    from forgellm.artifacts.manager import ArtifactManager
    from forgellm.checkpoints.manager import CheckpointManager
    from forgellm.config.loader import config_from_dict

    store = RunStore(runs_dir)
    run_dir = store.locate(run_id)
    rec = store.load(str(run_dir))
    cfg = config_from_dict(rec.config)
    mgr = CheckpointManager(run_dir / "checkpoints", cfg.output.retention)
    best = mgr.best()
    return {
        "record": rec.model_dump(mode="json"),
        "run_dir": str(run_dir),
        "registry": str(store.registry),
        "checkpoints": [c.model_dump(mode="json") for c in mgr.list()],
        "incomplete_checkpoints": [str(p) for p in mgr.incomplete()],
        "resumable_from": (resumable.path if (resumable := mgr.resumable()) else None),
        "best_checkpoint": best.path if best else None,
        "artifacts": ArtifactManager(run_dir, rec, cfg).list(),
    }
