"""Model adapters: family knowledge (capabilities, LoRA targets, compatibility rules)."""

from forgellm.models.adapters.base import ModelAdapter
from forgellm.models.adapters.families import builtin_adapters

__all__ = ["ModelAdapter", "builtin_adapters"]
