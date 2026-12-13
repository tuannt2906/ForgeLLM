"""Canonical dataset formats: schema validation, null/empty detection, normalization.

Every record is either accepted as a *canonical* dict or rejected with a machine-readable
reason. Nothing is dropped silently: callers must log each :class:`Rejection`.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from forgellm.config.dataset import QualityRules
from forgellm.utils.hashing import canonical_json, key64


class Reason(StrEnum):
    PARSE_ERROR = "parse_error"
    WRONG_TYPE = "wrong_type"
    MISSING_FIELD = "missing_field"
    NULL_VALUE = "null_value"
    EMPTY_FIELD = "empty_field"
    EMPTY_RECORD = "empty_record"
    TOO_SHORT = "too_short"
    TOO_LONG_CHARS = "too_long_chars"
    INVALID_ROLE = "invalid_role"
    NO_ASSISTANT = "no_assistant_message"
    INVALID_LABEL = "invalid_label"
    DUPLICATE = "duplicate"
    LEAKAGE = "leakage"
    OVER_LENGTH = "over_length"
    UNDER_MIN_TOKENS = "under_min_tokens"
    FULLY_MASKED = "fully_masked_after_truncation"
    TEMPLATE_ERROR = "template_error"


FATAL_WHEN_POLICY_ERROR = {Reason.OVER_LENGTH, Reason.FULLY_MASKED}

REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "chat": ("messages",),
    "instruction": ("instruction", "output"),
    "prompt_completion": ("prompt", "completion"),
    "preference": ("prompt", "chosen", "rejected"),
    "kto": ("prompt", "completion", "label"),
    "text": ("text",),
    "multiple_choice": ("question", "choices", "answer"),
}
OPTIONAL_FIELDS: dict[str, tuple[str, ...]] = {"instruction": ("input",)}


@dataclass
class Rejection:
    reason: Reason
    detail: str = ""


@dataclass
class ProcessResult:
    record: dict[str, Any] | None = None
    rejection: Rejection | None = None
    unknown_fields: list[str] = field(default_factory=list)


def _empty(v: Any) -> bool:
    return v is None or (isinstance(v, str) and not v.strip()) or (isinstance(v, list | dict) and not v)


class RecordProcessor:
    """Validate + normalize raw rows of one dataset format."""

    def __init__(self, fmt: str, rules: QualityRules, column_mapping: dict[str, str] | None = None) -> None:
        if fmt not in REQUIRED_FIELDS:
            raise ValueError(f"unknown dataset format '{fmt}'")
        self.fmt = fmt
        self.rules = rules
        self.mapping = column_mapping or {}
        self.required = REQUIRED_FIELDS[fmt]
        self.optional = OPTIONAL_FIELDS.get(fmt, ())
        self.canonical_fields = (*self.required, *self.optional)

    # ------------------------------------------------------------------ normalization
    def _norm(self, s: str) -> str:
        r = self.rules
        if r.unicode_normalization != "none":
            s = unicodedata.normalize(r.unicode_normalization, s)
        if r.normalize_newlines:
            s = s.replace("\r\n", "\n").replace("\r", "\n")
        if r.strip_whitespace:
            s = s.strip()
        return s

    # ------------------------------------------------------------------ processing
    def process(self, raw: Any) -> ProcessResult:
        if not isinstance(raw, dict):
            return ProcessResult(rejection=Rejection(Reason.WRONG_TYPE, f"row is {type(raw).__name__}, expected object"))
        row: dict[str, Any] = {str(self.mapping.get(k, k)): v for k, v in raw.items()}
        unknown = sorted(k for k in row if k not in self.canonical_fields)
        relevant = {k: row[k] for k in self.canonical_fields if k in row}
        if not relevant:
            return ProcessResult(rejection=Rejection(Reason.EMPTY_RECORD, "record has none of the expected fields"), unknown_fields=unknown)
        for name in self.required:
            if name in row and row[name] is None:
                return ProcessResult(rejection=Rejection(Reason.NULL_VALUE, name), unknown_fields=unknown)
        if all(_empty(v) for v in relevant.values()):
            return ProcessResult(rejection=Rejection(Reason.EMPTY_RECORD, "all relevant fields are empty"), unknown_fields=unknown)

        out: dict[str, Any] = {}
        for name in self.required:
            if name not in row:
                return ProcessResult(rejection=Rejection(Reason.MISSING_FIELD, name), unknown_fields=unknown)

        try:
            if self.fmt == "chat":
                out["messages"] = self._chat(row["messages"])
            elif self.fmt == "multiple_choice":
                out["question"] = self._text(row, "question")
                out["choices"] = self._choices(row["choices"])
                out["answer"] = self._answer(row["answer"], out["choices"])
            elif self.fmt == "kto":
                out["prompt"] = self._text(row, "prompt")
                out["completion"] = self._text(row, "completion")
                out["label"] = self._label(row["label"])
            else:
                for name in self.canonical_fields:
                    if name in self.optional:
                        v = row.get(name)
                        out[name] = "" if v is None else self._text(row, name, allow_empty=True)
                    else:
                        out[name] = self._text(row, name)
        except _Reject as r:
            return ProcessResult(rejection=r.rejection, unknown_fields=unknown)
        return ProcessResult(record=out, unknown_fields=unknown)

    def _text(self, row: dict[str, Any], name: str, *, allow_empty: bool = False) -> str:
        v = row[name] if name in row else ""
        if not isinstance(v, str):
            raise _Reject(Reason.WRONG_TYPE, f"{name}: expected string, got {type(v).__name__}")
        s = self._norm(v)
        if not s and not allow_empty:
            raise _Reject(Reason.EMPTY_FIELD, name)
        if s and len(s) < self.rules.min_chars:
            raise _Reject(Reason.TOO_SHORT, f"{name}: {len(s)} < {self.rules.min_chars} chars")
        if self.rules.max_chars is not None and len(s) > self.rules.max_chars:
            raise _Reject(Reason.TOO_LONG_CHARS, f"{name}: {len(s)} > {self.rules.max_chars} chars")
        return s

    def _chat(self, messages: Any) -> list[dict[str, str]]:
        if isinstance(messages, str):  # CSV / parquet-as-string
            try:
                messages = json.loads(messages)
            except ValueError as exc:
                raise _Reject(Reason.PARSE_ERROR, f"messages is a string but not valid JSON: {exc}") from exc
        if not isinstance(messages, list) or not messages:
            raise _Reject(Reason.EMPTY_FIELD, "messages must be a non-empty list")
        out: list[dict[str, str]] = []
        for i, m in enumerate(messages):
            if not isinstance(m, dict):
                raise _Reject(Reason.WRONG_TYPE, f"messages[{i}] is {type(m).__name__}, expected object")
            if m.get("role") is None or m.get("content") is None:
                raise _Reject(Reason.NULL_VALUE, f"messages[{i}].{'role' if m.get('role') is None else 'content'}")
            role, content = m["role"], m["content"]
            if not isinstance(role, str) or not isinstance(content, str):
                raise _Reject(Reason.WRONG_TYPE, f"messages[{i}] role/content must be strings")
            role = role.strip().lower()
            if role not in self.rules.allowed_roles:
                raise _Reject(Reason.INVALID_ROLE, f"messages[{i}].role='{role}' not in {self.rules.allowed_roles}")
            content = self._norm(content)
            if not content:
                raise _Reject(Reason.EMPTY_FIELD, f"messages[{i}].content")
            if self.rules.max_chars is not None and len(content) > self.rules.max_chars:
                raise _Reject(Reason.TOO_LONG_CHARS, f"messages[{i}].content: {len(content)} chars")
            out.append({"role": role, "content": content})
        if self.rules.require_assistant_reply and not any(m["role"] == "assistant" for m in out):
            raise _Reject(Reason.NO_ASSISTANT, "no assistant message to learn from")
        return out

    def _choices(self, value: Any) -> list[str]:
        if isinstance(value, str):  # CSV / parquet-as-string
            try:
                value = json.loads(value)
            except ValueError as exc:
                raise _Reject(Reason.PARSE_ERROR, f"choices is a string but not valid JSON: {exc}") from exc
        if not isinstance(value, list) or len(value) < 2:
            raise _Reject(Reason.EMPTY_FIELD, "choices must be a list of at least 2 options")
        out: list[str] = []
        for i, c in enumerate(value):
            if not isinstance(c, str):
                raise _Reject(Reason.WRONG_TYPE, f"choices[{i}] must be a string")
            c = self._norm(c)
            if not c:
                raise _Reject(Reason.EMPTY_FIELD, f"choices[{i}]")
            out.append(c)
        if len(set(out)) != len(out):
            raise _Reject(Reason.INVALID_LABEL, "choices contain duplicates (the answer would be ambiguous)")
        return out

    def _answer(self, value: Any, choices: list[str]) -> int:
        """Index of the correct choice: int index, a letter A.., or the text of a choice."""
        n = len(choices)
        if isinstance(value, bool):
            raise _Reject(Reason.INVALID_LABEL, f"answer={value!r} is not a choice index")
        if isinstance(value, int | float) and float(value).is_integer() and 0 <= int(value) < n:
            return int(value)
        if isinstance(value, str):
            v = self._norm(value)
            if len(v) == 1 and v.isalpha() and 0 <= ord(v.upper()) - 65 < n:
                return ord(v.upper()) - 65
            if v in choices:
                return choices.index(v)
            if v.isdigit() and int(v) < n:
                return int(v)
        raise _Reject(Reason.INVALID_LABEL, f"answer={value!r} does not identify one of the {n} choices")

    @staticmethod
    def _label(v: Any) -> bool:
        if isinstance(v, bool):
            return v
        if isinstance(v, int | float) and v in (0, 1):
            return bool(v)
        if isinstance(v, str) and v.strip().lower() in {"true", "1", "yes", "desirable"}:
            return True
        if isinstance(v, str) and v.strip().lower() in {"false", "0", "no", "undesirable"}:
            return False
        raise _Reject(Reason.INVALID_LABEL, f"label={v!r} is not boolean-like")


class _Reject(Exception):
    def __init__(self, reason: Reason, detail: str = "") -> None:
        super().__init__(detail)
        self.rejection = Rejection(reason, detail)


# ---------------------------------------------------------------------- keys
_WS = re.compile(r"\s+")


def _normalize_for_key(obj: Any) -> Any:
    if isinstance(obj, str):
        return _WS.sub(" ", obj).strip().lower()
    if isinstance(obj, list):
        return [_normalize_for_key(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _normalize_for_key(v) for k, v in obj.items()}
    return obj


def dedup_key(record: dict[str, Any], mode: str) -> int:
    """64-bit identity key. ``exact``: canonical JSON; ``normalized``: case/whitespace-insensitive."""
    payload = record if mode != "normalized" else _normalize_for_key(record)
    return key64(canonical_json(payload))


def leakage_key(record: dict[str, Any]) -> int:
    """Always case/whitespace-insensitive, so near-identical eval/train items are caught."""
    return key64(canonical_json(_normalize_for_key(record)))


def split_key_text(record: dict[str, Any]) -> str:
    """Stable text used for hash-based splitting (identical content => identical split)."""
    return canonical_json(_normalize_for_key(record))
