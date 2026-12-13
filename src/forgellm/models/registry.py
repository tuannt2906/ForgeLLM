"""ModelRegistry (adapter lookup) and ModelCapabilityRegistry (capability view).

Resolution order: forced adapter name -> exact ``model_type`` match -> generic causal-LM fallback
(flagged ``generic_unvalidated``) -> unsupported. Third-party adapters can register through the
``forgellm.model_adapters`` entry-point group (each entry point returns a ``ModelAdapter``
or an iterable of them).
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import entry_points
from typing import Any

from forgellm.errors import ModelCompatibilityError
from forgellm.log import get_logger
from forgellm.models.adapters.base import ModelAdapter
from forgellm.models.adapters.families import builtin_adapters
from forgellm.models.capabilities import ModelCapabilities

log = get_logger("models.registry")

GENERIC_CAPABILITIES = ModelCapabilities(
    family="generic_causal_lm",
    display_name="Generic decoder-only causal LM (unvalidated fallback)",
    tier=1,
    model_types=[],
    lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    validation="generic_unvalidated",
    notes=["Chosen because the architecture is not registered but exposes a *ForCausalLM head"],
)


@dataclass
class Resolution:
    adapter: ModelAdapter | None
    level: str  # declared | generic_unvalidated | unsupported
    reason: str

    @property
    def supported(self) -> bool:
        return self.adapter is not None and self.level != "unsupported"


class ModelRegistry:
    def __init__(self) -> None:
        self._adapters: list[ModelAdapter] = []

    def register(self, adapter: ModelAdapter, *, override: bool = False) -> None:
        for existing in list(self._adapters):
            overlap = set(existing.capabilities.model_types) & set(adapter.capabilities.model_types)
            if existing.family == adapter.family or overlap:
                if not override:
                    raise ValueError(
                        f"adapter '{adapter.family}' conflicts with registered '{existing.family}' "
                        f"(model types {sorted(overlap)}); pass override=True to replace it"
                    )
                self._adapters.remove(existing)
        self._adapters.append(adapter)

    def adapters(self) -> list[ModelAdapter]:
        return list(self._adapters)

    def get(self, family: str) -> ModelAdapter | None:
        return next((a for a in self._adapters if a.family == family), None)

    def find(self, model_type: str, architectures: list[str] | None = None) -> ModelAdapter | None:
        return next((a for a in self._adapters if a.matches(model_type, architectures)), None)

    def resolve(self, model_type: str, architectures: list[str] | None = None, *, forced: str | None = None) -> Resolution:
        if forced:
            a = self.get(forced)
            if a is None:
                raise ModelCompatibilityError(f"unknown model adapter '{forced}' (registered: {[x.family for x in self._adapters]})")
            level = "declared" if a.capabilities.training_methods else "unsupported"
            return Resolution(a, level, f"adapter '{forced}' forced by configuration")
        a = self.find(model_type, architectures)
        if a is not None:
            level = "unsupported" if a.capabilities.validation == "unsupported" else "declared"
            return Resolution(a, level, f"model_type '{model_type}' matches family '{a.family}'")
        archs = architectures or []
        if any(x.endswith("ForCausalLM") or x.endswith("LMHeadModel") for x in archs):
            return Resolution(
                ModelAdapter(GENERIC_CAPABILITIES.model_copy(update={"model_types": [model_type]})),
                "generic_unvalidated",
                f"model_type '{model_type}' is not registered; using the generic causal-LM adapter ({archs})",
            )
        return Resolution(None, "unsupported", f"model_type '{model_type}' (architectures {archs}) is unknown and is not a causal LM")

    def load_entry_points(self) -> None:
        try:
            eps = entry_points(group="forgellm.model_adapters")
        except TypeError:  # pragma: no cover - very old importlib.metadata
            return
        for ep in eps:
            try:
                obj: Any = ep.load()
                obj = obj() if callable(obj) else obj
                items = obj if isinstance(obj, list | tuple) else [obj]
                for adapter in items:
                    self.register(adapter, override=True)
                log.info("registered plugin model adapter(s)", extra={"entry_point": ep.name})
            except Exception as exc:
                log.warning("failed to load model adapter plugin", extra={"entry_point": ep.name, "error": str(exc)})


class ModelCapabilityRegistry:
    """Read-only capability view over a :class:`ModelRegistry`."""

    def __init__(self, registry: ModelRegistry) -> None:
        self._registry = registry

    def for_model_type(self, model_type: str) -> ModelCapabilities | None:
        a = self._registry.find(model_type)
        return a.capabilities if a else None

    def all(self) -> list[ModelCapabilities]:
        return [a.capabilities for a in self._registry.adapters()]

    def supported_model_types(self, tier: int | None = 1) -> list[str]:
        return sorted(
            mt for c in self.all() if tier is None or c.tier == tier for mt in c.model_types
        )


_default: ModelRegistry | None = None


def default_registry() -> ModelRegistry:
    global _default
    if _default is None:
        reg = ModelRegistry()
        for a in builtin_adapters():
            reg.register(a)
        reg.load_entry_points()
        _default = reg
    return _default
