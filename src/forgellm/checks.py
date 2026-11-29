"""Structured check results shared by preflight, model compatibility and ``doctor``."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from forgellm.errors import ForgeError, PreflightError

Status = Literal["pass", "warn", "fail", "info"]


class Check(BaseModel):
    id: str
    status: Status
    message: str
    remedy: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class CheckReport(BaseModel):
    title: str = "checks"
    checks: list[Check] = Field(default_factory=list)

    # ------------------------------------------------------------------ building
    def add(
        self,
        id: str,
        status: Status,
        message: str,
        remedy: str | None = None,
        **details: Any,
    ) -> Check:
        chk = Check(id=id, status=status, message=message, remedy=remedy, details=details)
        self.checks.append(chk)
        return chk

    def extend(self, other: CheckReport | list[Check]) -> None:
        self.checks.extend(other.checks if isinstance(other, CheckReport) else other)

    # ------------------------------------------------------------------ querying
    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if c.status == "fail"]

    @property
    def warnings(self) -> list[Check]:
        return [c for c in self.checks if c.status == "warn"]

    @property
    def ok(self) -> bool:
        return not self.failures

    def get(self, id: str) -> Check | None:
        return next((c for c in self.checks if c.id == id), None)

    def summary(self) -> str:
        return f"{len(self.failures)} failed, {len(self.warnings)} warning(s), {len(self.checks)} checks"

    def format_failures(self) -> str:
        lines = []
        for c in self.failures:
            line = f"[{c.id}] {c.message}"
            if c.remedy:
                line += f"  -> {c.remedy}"
            lines.append(line)
        return "\n".join(lines)

    def raise_if_failed(self, error_cls: type[ForgeError] = PreflightError) -> None:
        if self.failures:
            raise error_cls(
                f"{self.title} failed ({self.summary()}):\n{self.format_failures()}",
                details={"report": self.model_dump()},
            )
