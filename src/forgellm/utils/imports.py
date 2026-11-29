"""Lazy / optional import helpers and installed-version lookup."""

from __future__ import annotations

import importlib
import importlib.metadata as md
import importlib.util
from types import ModuleType

from forgellm.errors import OptionalDependencyError


def module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def require(module: str, *, extra: str, purpose: str, package: str | None = None) -> ModuleType:
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise OptionalDependencyError(package or module, extra, purpose) from exc


def package_version(dist: str) -> str | None:
    """Installed distribution version, or ``None`` (does not import the package)."""
    try:
        return md.version(dist)
    except md.PackageNotFoundError:
        return None


def parse_version(v: str) -> tuple[int, ...]:
    """Parse the leading numeric components of a version string: '2.8.0+cu126' -> (2, 8, 0)."""
    parts: list[int] = []
    for tok in v.replace("+", ".").replace("-", ".").split("."):
        digits = ""
        for ch in tok:
            if ch.isdigit():
                digits += ch
            else:
                break
        if not digits or digits != tok:
            if digits:
                parts.append(int(digits))
            break
        parts.append(int(digits))
    return tuple(parts)
