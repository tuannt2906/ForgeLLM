"""Shared base class and validators for configuration sections."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict

SECRET_KEY_RE = re.compile(r"(secret|passw(or)?d|access[_-]?key|api[_-]?key|token|credential)", re.I)
_USERINFO_RE = re.compile(r"^[a-z][a-z0-9+.-]*://[^/@\s]+:[^/@\s]*@", re.I)

CREDENTIAL_HELP = (
    "Credentials must never be placed in YAML or source code. Use environment variables "
    "(e.g. AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY, MLFLOW_TRACKING_PASSWORD, HF_TOKEN) "
    "or a credential provider/profile."
)


class StrictModel(BaseModel):
    """All config sections forbid unknown keys so typos fail loudly."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True, protected_namespaces=())


def reject_secret_keys(data: Any, section: str) -> Any:
    """``mode='before'`` validator helper: refuse secret-looking keys with a clear message."""
    if isinstance(data, dict):
        bad = [k for k in data if isinstance(k, str) and SECRET_KEY_RE.search(k)]
        if bad:
            raise ValueError(f"'{section}' contains credential-like key(s) {bad}. {CREDENTIAL_HELP}")
    return data


def reject_url_userinfo(value: str | None, field: str) -> str | None:
    if value and _USERINFO_RE.match(value):
        raise ValueError(f"'{field}' embeds user:password in the URL. {CREDENTIAL_HELP}")
    return value
