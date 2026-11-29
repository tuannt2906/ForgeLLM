"""Tested dependency ranges (the machine-readable twin of docs/architecture/DEPENDENCY_MATRIX.md)."""

from __future__ import annotations

from dataclasses import dataclass

from forgellm.checks import CheckReport
from forgellm.utils.imports import package_version, parse_version


@dataclass(frozen=True)
class VersionRange:
    package: str
    dist: str
    min_tested: str
    max_exclusive: str
    needed_for: str  # human readable: which feature needs it
    tested: str | None = None  # the exact version the test-suite was executed with (None = never executed)


# ALLOWED ranges (pyproject pins) vs the single TESTED version of each library (see DEPENDENCY_MATRIX.md).
TESTED_RANGES: tuple[VersionRange, ...] = (
    VersionRange("torch", "torch", "2.4.0", "2.9.0", "training", "2.8.0"),
    VersionRange("transformers", "transformers", "4.56.0", "5.0.0", "training", "4.57.6"),
    VersionRange("peft", "peft", "0.17.0", "0.18.0", "lora/qlora", "0.17.1"),
    VersionRange("trl", "trl", "0.23.0", "0.26.0", "dpo/orpo/kto", "0.24.0"),
    VersionRange("accelerate", "accelerate", "1.10.0", "1.11.0", "training / distributed", "1.10.1"),
    VersionRange("bitsandbytes", "bitsandbytes", "0.45.0", "0.50.0", "qlora / 8-bit", None),
    VersionRange("datasets", "datasets", "3.0.0", "5.0.0", "training data loading", "4.8.5"),
    VersionRange("mlflow", "mlflow", "2.14.0", "4.0.0", "tracking.backend: mlflow", "3.18.0"),
)


def check_versions(report: CheckReport, required: set[str]) -> None:
    """Add a check per library: missing required -> fail; outside tested range -> warn."""
    for r in TESTED_RANGES:
        ver = package_version(r.dist) or (package_version("mlflow-skinny") if r.package == "mlflow" else None)
        if ver is None:
            if r.package in required:
                report.add(
                    f"lib.{r.package}",
                    "fail",
                    f"'{r.dist}' is required for {r.needed_for} but is not installed",
                    "pip install 'forgellm[train]'" if r.package != "mlflow" else "pip install 'forgellm[tracking]'",
                )
            continue
        v = parse_version(ver)
        lo, hi = parse_version(r.min_tested), parse_version(r.max_exclusive)
        if v < lo or v >= hi:
            report.add(
                f"lib.{r.package}",
                "warn",
                f"{r.dist} {ver} is outside the tested range [{r.min_tested}, {r.max_exclusive}) - APIs may differ",
                "Install a tested version (see docs/architecture/DEPENDENCY_MATRIX.md)",
            )
        elif r.tested is not None and ver.split("+")[0] == r.tested:
            report.add(f"lib.{r.package}", "pass", f"{r.dist} {ver} is the exact version the test-suite was executed with")
        else:
            report.add(
                f"lib.{r.package}",
                "info",
                f"{r.dist} {ver} is inside the allowed range [{r.min_tested}, {r.max_exclusive}) but was NOT the version "
                f"tested ({r.tested or 'never executed'}); behaviour is expected but unverified",
            )
