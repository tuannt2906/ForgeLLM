"""YAML loading: ``extends`` composition, env interpolation, CLI overrides, clear errors."""

from __future__ import annotations

import copy
import json
import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from forgellm.config.root import ForgeConfig
from forgellm.errors import ConfigError

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
_ESCAPED = "\x00ESCAPED_DOLLAR_BRACE\x00"


def deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base`` (lists/scalars are replaced)."""
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level of a config must be a mapping, got {type(data).__name__}")
    return data


def _resolve_extends(path: Path, seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    path = path.resolve()
    if path in seen:
        chain = " -> ".join(str(p) for p in (*seen, path))
        raise ConfigError(f"circular 'extends' detected: {chain}")
    data = _read_yaml(path)
    parents = data.pop("extends", None)
    merged: dict[str, Any] = {}
    if parents:
        if isinstance(parents, str):
            parents = [parents]
        if not isinstance(parents, list) or not all(isinstance(p, str) for p in parents):
            raise ConfigError(f"{path}: 'extends' must be a path or list of paths")
        for p in parents:
            merged = deep_merge(merged, _resolve_extends((path.parent / p), (*seen, path)))
    return deep_merge(merged, data)


def _interpolate(value: Any, missing: list[str], where: str = "") -> Any:
    if isinstance(value, str):
        text = value.replace("$${", _ESCAPED)

        def repl(m: re.Match[str]) -> str:
            name, default = m.group(1), m.group(2)
            if name in os.environ:
                return os.environ[name]
            if default is not None:
                return default
            missing.append(f"{where or '<root>'}: environment variable ${{{name}}} is not set")
            return m.group(0)

        return _ENV_RE.sub(repl, text).replace(_ESCAPED, "${")
    if isinstance(value, dict):
        return {k: _interpolate(v, missing, f"{where}.{k}" if where else str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate(v, missing, f"{where}[{i}]") for i, v in enumerate(value)]
    return value


def _parse_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except ValueError:
        pass
    try:
        return yaml.safe_load(raw)
    except yaml.YAMLError:
        return raw


def apply_overrides(data: dict[str, Any], overrides: Iterable[str]) -> dict[str, Any]:
    """Apply ``a.b.c=value`` overrides (values parsed as JSON, then YAML)."""
    out = copy.deepcopy(data)
    for item in overrides:
        if "=" not in item:
            raise ConfigError(f"invalid override '{item}': expected key.path=value")
        key, raw = item.split("=", 1)
        parts = [p for p in key.strip().split(".") if p]
        if not parts:
            raise ConfigError(f"invalid override '{item}': empty key")
        cursor = out
        for p in parts[:-1]:
            nxt = cursor.get(p)
            if not isinstance(nxt, dict):
                nxt = {}
                cursor[p] = nxt
            cursor = nxt
        cursor[parts[-1]] = _parse_value(raw)
    return out


def format_validation_error(exc: ValidationError) -> list[str]:
    issues: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(x) for x in err["loc"]) or "<root>"
        msg = err["msg"]
        if msg.startswith("Value error, "):
            msg = msg[len("Value error, ") :]
        if err["type"] == "extra_forbidden":
            msg = "unknown key (check for typos; no unrecognized keys are accepted)"
        elif err["type"] == "missing":
            msg = "required field is missing"
        for line in str(msg).splitlines() or [""]:
            if line.strip():
                issues.append(f"{loc}: {line.strip()}")
        inp = err.get("input")
        if err["type"] not in {"missing", "extra_forbidden", "value_error"} and inp is not None:
            text = repr(inp)
            issues[-1] += f" (got {text[:80]}{'...' if len(text) > 80 else ''})"
    return issues


def config_from_dict(data: dict[str, Any]) -> ForgeConfig:
    try:
        return ForgeConfig.model_validate(data)
    except ValidationError as exc:
        issues = format_validation_error(exc)
        raise ConfigError(f"invalid configuration ({len(issues)} problem(s))", issues=issues) from exc


def load_raw_config(path: str | Path, overrides: Iterable[str] = ()) -> dict[str, Any]:
    """Load YAML with ``extends``, env interpolation and overrides - without validating."""
    data = _resolve_extends(Path(path))
    data = apply_overrides(data, overrides)
    missing: list[str] = []
    data = _interpolate(data, missing)
    if missing:
        raise ConfigError("unresolved environment variables in configuration", issues=missing)
    return data


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> ForgeConfig:
    """Load and fully validate a configuration file. No GPU or model access happens here."""
    return config_from_dict(load_raw_config(path, overrides))
