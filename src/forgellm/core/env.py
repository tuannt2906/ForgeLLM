"""Environment snapshot: software versions, git commit (or null), platform."""

from __future__ import annotations

import importlib.metadata as md
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from forgellm import __version__


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def git_info(cwd: str | Path | None = None) -> tuple[str | None, bool | None]:
    """(commit, dirty) of the repository containing ``cwd``; ``(None, None)`` when not a git repo."""
    root = Path(cwd or Path.cwd())
    commit = _git(["rev-parse", "HEAD"], root)
    if commit is None:
        return None, None
    status = _git(["status", "--porcelain"], root)
    return commit, bool(status)


def installed_packages() -> dict[str, str]:
    out: dict[str, str] = {}
    for dist in md.distributions():
        name = dist.metadata["Name"]
        if name:
            out[name.lower()] = dist.version
    return dict(sorted(out.items()))


def collect_environment(system: Any | None = None) -> dict[str, Any]:
    commit, dirty = git_info()
    env: dict[str, Any] = {
        "forgellm_version": __version__,
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "git_commit": commit,
        "git_dirty": dirty,
        "packages": installed_packages(),
    }
    if system is not None:
        env["system"] = system.model_dump(mode="json")
    return env
