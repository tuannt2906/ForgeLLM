"""Make a configuration self-contained by resolving local paths against the working directory.

A run stores its resolved config; ``resume`` / ``evaluate`` / ``export`` may later be started from another
directory, so relative local paths (``data/train.jsonl``, ``outputs/x``, a local model directory...) would no
longer resolve. URIs (``s3://``, ``hdfs://``, ``hf://``, ``file://``) and Hugging Face model ids are left alone.
"""

from __future__ import annotations

from pathlib import Path

from forgellm.config.root import ForgeConfig


def _abs(value: str | None, base: Path, *, must_exist: bool = False) -> str | None:
    if not value or "://" in value:
        return value
    p = Path(value).expanduser()
    if p.is_absolute():
        return str(p)
    cand = (base / p).resolve()
    if must_exist and not cand.exists():
        return value  # not a local path (e.g. a Hugging Face model id)
    return str(cand)


def absolutize_local_paths(cfg: ForgeConfig, base: Path | None = None) -> ForgeConfig:
    """Return a copy of ``cfg`` whose local filesystem paths are absolute."""
    base = base or Path.cwd()
    c = cfg.model_copy(deep=True)
    c.output.directory = _abs(c.output.directory, base) or c.output.directory
    d = c.dataset
    d.train_path = _abs(d.train_path, base) or d.train_path
    d.validation_path = _abs(d.validation_path, base)
    d.test_path = _abs(d.test_path, base)
    d.cache_dir = _abs(d.cache_dir, base) or d.cache_dir
    c.model.name_or_path = _abs(c.model.name_or_path, base, must_exist=True) or c.model.name_or_path
    c.model.cache_dir = _abs(c.model.cache_dir, base)
    c.tokenizer.name_or_path = _abs(c.tokenizer.name_or_path, base, must_exist=True)
    c.tokenizer.chat_template_file = _abs(c.tokenizer.chat_template_file, base)
    c.hardware.profile_path = _abs(c.hardware.profile_path, base)
    for ev in c.evaluation.datasets:
        ev.path = _abs(ev.path, base) or ev.path
    return c
