"""Generate docs/configuration/REFERENCE.md from the Pydantic schema (always in sync with the code).

    python scripts/gen_config_reference.py
"""

from __future__ import annotations

import types
import typing
from pathlib import Path

from pydantic import BaseModel
from pydantic_core import PydanticUndefined

from forgellm.config import ForgeConfig

OUT = Path(__file__).resolve().parents[1] / "docs" / "configuration" / "REFERENCE.md"


def type_str(tp: typing.Any) -> str:
    origin = typing.get_origin(tp)
    if origin is typing.Literal:
        return " | ".join(repr(a).strip("'") if isinstance(a, str) else repr(a) for a in typing.get_args(tp))
    if origin in (types.UnionType, typing.Union):
        return " | ".join(type_str(a) for a in typing.get_args(tp))
    if origin is not None:
        args = ", ".join(type_str(a) for a in typing.get_args(tp))
        return f"{getattr(origin, '__name__', str(origin))}[{args}]"
    if tp is type(None):
        return "None"
    if isinstance(tp, type):
        return tp.__name__
    return str(tp)


def default_str(field: typing.Any) -> str:
    if field.default is not PydanticUndefined and field.default is not Ellipsis:
        return f"`{field.default!r}`"
    if field.default_factory is not None:
        try:
            v = field.default_factory()  # type: ignore[call-arg]
            if isinstance(v, BaseModel):
                return "*(section defaults)*"
            return f"`{v!r}`"
        except Exception:  # noqa: BLE001
            return "*(computed)*"
    return "**required**"


def section(name: str, model: type[BaseModel], lines: list[str], depth: int = 2) -> None:
    lines.append(f"{'#' * depth} `{name}`")
    lines.append("")
    doc = (model.__doc__ or "").strip().splitlines()
    if doc:
        lines.append(doc[0])
        lines.append("")
    lines.append("| key | type | default | description |")
    lines.append("|---|---|---|---|")
    nested: list[tuple[str, type[BaseModel]]] = []
    for fname, f in model.model_fields.items():
        ann = f.annotation
        if isinstance(ann, type) and issubclass(ann, BaseModel):
            nested.append((f"{name}.{fname}", ann))
            lines.append(f"| `{fname}` | section | *(see below)* | |")
            continue
        desc = (f.description or "").replace("|", "\\|")
        lines.append(f"| `{fname}` | `{type_str(ann).replace('|', chr(92) + '|')}` | {default_str(f)} | {desc} |")
    lines.append("")
    for n, m in nested:
        section(n, m, lines, depth + 1)


def main() -> None:
    lines = [
        "# Configuration reference",
        "",
        "*Generated from the Pydantic schema by `scripts/gen_config_reference.py` - do not edit by hand.*",
        "",
        "Unknown keys are rejected. Cross-section rules (e.g. `qlora` requires `quantization.enabled`) are checked at load time,",
        "before any GPU or model access. Print the fully resolved config with `finetune show-config -c FILE`.",
        "",
    ]
    for fname, f in ForgeConfig.model_fields.items():
        ann = f.annotation
        if isinstance(ann, type) and issubclass(ann, BaseModel):
            section(fname, ann, lines)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
