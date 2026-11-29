"""ForgeLLM - universal, model-agnostic LLM fine-tuning framework.

Importing this package is cheap: torch/transformers/peft/trl are never imported
at module import time (guarded by test_importing_package_and_cli_does_not_import_heavy_libraries).
"""

from __future__ import annotations

__version__ = "0.2.0"

# Config schema version, bumped only on breaking schema changes.
CONFIG_SCHEMA_VERSION = 1

__all__ = ["CONFIG_SCHEMA_VERSION", "__version__"]
