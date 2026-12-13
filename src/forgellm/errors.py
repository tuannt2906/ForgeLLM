"""Framework exception hierarchy and CLI exit codes.

Every user-facing failure derives from :class:`ForgeError` and carries a stable
``exit_code`` so the CLI can report failures consistently.
"""

from __future__ import annotations

from typing import Any


class ExitCode:
    OK = 0
    UNEXPECTED = 1
    CONFIG = 2
    PREFLIGHT = 3
    DATA = 4
    MODEL = 5
    TRAINING = 6
    STORAGE = 7
    NOT_FOUND = 8
    NOT_REPRODUCED = 9
    INTERRUPTED = 130


class ForgeError(Exception):
    """Base class for all framework errors."""

    exit_code: int = ExitCode.UNEXPECTED

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def __str__(self) -> str:
        return self.message


class ConfigError(ForgeError):
    """Invalid or inconsistent configuration. ``issues`` lists every problem found."""

    exit_code = ExitCode.CONFIG

    def __init__(self, message: str, *, issues: list[str] | None = None) -> None:
        super().__init__(message, details={"issues": issues or []})
        self.issues = issues or []

    def __str__(self) -> str:
        if not self.issues:
            return self.message
        bullet = "\n".join(f"  - {i}" for i in self.issues)
        return f"{self.message}\n{bullet}"


class PreflightError(ForgeError):
    exit_code = ExitCode.PREFLIGHT


class DataError(ForgeError):
    exit_code = ExitCode.DATA


class ModelCompatibilityError(ForgeError):
    exit_code = ExitCode.MODEL


class TrainingError(ForgeError):
    exit_code = ExitCode.TRAINING


class NonFiniteLossError(TrainingError):
    """NaN/Inf detected in the training loss or gradient norm."""


class OutOfMemoryDiagnostic(TrainingError):
    """CUDA OOM. The original exception is chained (``__cause__``) and never hidden."""


class StorageError(ForgeError):
    exit_code = ExitCode.STORAGE


class OptionalDependencyError(ForgeError):
    """An optional integration was requested but its package is not installed."""

    exit_code = ExitCode.PREFLIGHT

    def __init__(self, package: str, extra: str, purpose: str) -> None:
        super().__init__(
            f"{purpose} requires the optional package '{package}'. "
            f"Install it with: pip install 'forgellm[{extra}]'",
            details={"package": package, "extra": extra},
        )


class RunNotFoundError(ForgeError):
    exit_code = ExitCode.NOT_FOUND


class RunExistsError(ForgeError):
    """An explicit --run-id collides with an existing run directory (runs are never overwritten)."""

    exit_code = ExitCode.CONFIG


class CheckpointNotFoundError(ForgeError):
    exit_code = ExitCode.NOT_FOUND


class NotImplementedFeatureError(ForgeError):
    """A planned-but-not-implemented feature was requested explicitly."""

    exit_code = ExitCode.CONFIG


class InterruptedRun(ForgeError):
    exit_code = ExitCode.INTERRUPTED
