"""Human-readable rendering for the CLI (Rich). Machine-readable output uses ``--json`` instead."""

from __future__ import annotations

import contextlib
import json
import sys
from collections.abc import Iterator
from typing import Any

from rich.console import Console
from rich.table import Table

from forgellm.checks import CheckReport
from forgellm.utils.io import human_bytes

_STATUS_STYLE = {"pass": "green", "warn": "yellow", "fail": "bold red", "info": "cyan"}
_STATUS_LABEL = {"pass": "PASS", "warn": "WARN", "fail": "FAIL", "info": "INFO"}


def console(stderr: bool = False) -> Console:
    stream = sys.stderr if stderr else sys.stdout
    # piped/log output has no terminal width: use a readable fixed width instead of 80 columns
    width = None if getattr(stream, "isatty", lambda: False)() else 150
    return Console(file=stream, width=width, highlight=False)


def print_json(obj: Any) -> None:
    sys.stdout.write(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n")


def print_checks(c: Console, report: CheckReport, title: str | None = None) -> None:
    t = Table(title=title or report.title, show_lines=False, expand=False)
    t.add_column("", no_wrap=True)
    t.add_column("check", no_wrap=True)
    t.add_column("result", overflow="fold")
    for chk in report.checks:
        msg = chk.message + (f"\n  -> {chk.remedy}" if chk.remedy and chk.status in {"warn", "fail"} else "")
        t.add_row(f"[{_STATUS_STYLE[chk.status]}]{_STATUS_LABEL[chk.status]}[/]", chk.id, msg)
    c.print(t)
    c.print(f"[bold]{report.summary()}[/bold]")


def fmt_float(v: Any, nd: int = 4) -> str:
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def print_quality_report(c: Console, report: Any) -> None:
    """Rows = metrics, columns = splits (stays readable at 80 columns)."""
    splits = list(report.splits.items())
    t = Table(title=f"Dataset quality report ({report.dataset_format})")
    t.add_column("metric")
    for name, _ in splits:
        t.add_column(name, justify="right")

    def row(label: str, fn: Any) -> None:
        t.add_row(label, *[str(fn(s)) for _, s in splits])

    row("rows read", lambda s: s.total)
    row("valid", lambda s: s.valid)
    row("invalid", lambda s: s.invalid)
    row("duplicates", lambda s: s.duplicates)
    row("leakage", lambda s: s.leakage)
    row("encoded examples", lambda s: s.encoded)
    row("truncated", lambda s: s.truncated)
    row("fully masked", lambda s: s.fully_masked)
    row("avg tokens", lambda s: fmt_float(s.token_length.mean if s.token_length else None, 1))
    row("p50 / p95 / p99", lambda s: "-" if not s.token_length else f"{s.token_length.p50:.0f}/{s.token_length.p95:.0f}/{s.token_length.p99:.0f}")
    row("max tokens", lambda s: s.token_length.max if s.token_length else "-")
    row("est. tokens", lambda s: s.estimated_tokens if s.estimated_tokens is not None else "-")
    row("est. size", lambda s: human_bytes(s.estimated_size_bytes))
    c.print(t)
    reasons = report.rejection_totals()
    if reasons:
        rt = Table(title="Rejection reasons")
        rt.add_column("reason")
        rt.add_column("count", justify="right")
        for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
            rt.add_row(k, str(v))
        c.print(rt)
    for w in report.warnings:
        c.print(f"[yellow]warning:[/yellow] {w}")
    if report.cross_split_overlap:
        c.print(f"[bold yellow]train/eval overlap:[/bold yellow] {report.cross_split_overlap} (policy: {report.leakage_policy})")
    c.print(f"fingerprint: [bold]{report.fingerprint}[/bold]  version: {report.version}")


@contextlib.contextmanager
def stdout_to_stderr(enabled: bool) -> Iterator[None]:
    """In ``--json`` mode stdout carries only the final JSON document: anything that libraries print
    while the command runs is redirected to stderr."""
    if not enabled:
        yield
        return
    saved = sys.stdout
    sys.stdout = sys.stderr
    try:
        yield
    finally:
        sys.stdout = saved
