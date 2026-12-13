"""ModelLoader: Hugging Face AutoModel loading with explicit, version-safe arguments."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from forgellm.config.root import ForgeConfig
from forgellm.errors import ModelCompatibilityError
from forgellm.hardware.memory import resolve_load_dtype
from forgellm.hardware.profiles import ResolvedHardware
from forgellm.log import get_logger
from forgellm.models.adapters.base import ModelAdapter
from forgellm.models.quantization import QuantizationAdapter
from forgellm.utils.imports import package_version, parse_version, require

log = get_logger("models.loader")


@dataclass
class LoadedModel:
    model: Any
    adapter: ModelAdapter
    stored_dtype: str
    quantized: bool
    attention: str
    quantization: dict[str, Any] | None = None
    resized_embeddings_to: int | None = None


def torch_dtype(name: str) -> Any:
    torch = require("torch", extra="train", purpose="Model loading")
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def dtype_kwarg_name() -> str:
    """transformers >= 4.56 renamed ``torch_dtype`` to ``dtype``."""
    v = package_version("transformers")
    return "dtype" if v and parse_version(v) >= (4, 56, 0) else "torch_dtype"


def local_device_index(resolved: ResolvedHardware) -> int:
    rank = os.environ.get("LOCAL_RANK")
    if rank is not None and rank.isdigit() and resolved.gpus:
        return resolved.gpus[min(int(rank), len(resolved.gpus) - 1)].index
    return resolved.gpus[0].index if resolved.gpus else 0


def build_load_kwargs(cfg: ForgeConfig, resolved: ResolvedHardware, adapter: ModelAdapter, *, for_training: bool) -> tuple[dict[str, Any], str, dict[str, Any] | None]:
    m = cfg.model
    stored = resolve_load_dtype(m.load_dtype, resolved.precision, cfg.training.method)
    if not for_training:
        stored = resolved.precision if m.load_dtype == "auto" else m.load_dtype
    kwargs: dict[str, Any] = {
        "revision": m.revision,
        "trust_remote_code": bool(m.trust_remote_code),  # always explicit
        "local_files_only": bool(m.local_files_only),
        "cache_dir": m.cache_dir,
        "attn_implementation": resolved.attention,
        "low_cpu_mem_usage": True,
        dtype_kwarg_name(): torch_dtype(stored),
    }
    qinfo: dict[str, Any] | None = None
    if cfg.quantization.enabled:
        qa = QuantizationAdapter(cfg.quantization, resolved.precision)
        kwargs["quantization_config"] = qa.build()
        kwargs["device_map"] = {"": local_device_index(resolved)}
        qinfo = qa.describe()
    elif m.device_map == "auto" and resolved.device == "cuda":
        kwargs["device_map"] = "auto"
    kwargs.update(adapter.loading_kwargs(cfg))
    return kwargs, stored, qinfo


def model_task(adapter: ModelAdapter) -> str:
    """HF task of the family (``causal_lm`` for tier 1, ``seq2seq`` for tier 2)."""
    tasks = adapter.capabilities.task_types
    return tasks[0] if tasks else "causal_lm"


class ModelLoader:
    """Loads a Hugging Face model for a resolved configuration, hardware and model-family adapter.

    Everything that differs between runs is explicit: ``trust_remote_code`` (never implicit), revision, dtype
    (``dtype=`` on transformers >= 4.56), attention backend, quantization and device placement.
    """

    def __init__(self, cfg: ForgeConfig, resolved: ResolvedHardware, adapter: ModelAdapter) -> None:
        self.cfg = cfg
        self.resolved = resolved
        self.adapter = adapter

    def load_kwargs(self, *, for_training: bool = True) -> tuple[dict[str, Any], str, dict[str, Any] | None]:
        return build_load_kwargs(self.cfg, self.resolved, self.adapter, for_training=for_training)

    def load(self, tokenizer: Any | None = None, *, for_training: bool = True) -> LoadedModel:
        cfg, resolved, adapter = self.cfg, self.resolved, self.adapter
        transformers = require("transformers", extra="train", purpose="Model loading")
        if cfg.model.trust_remote_code:
            log.warning(
                "trust_remote_code=True: executing code from the model repository",
                extra={"model": cfg.model.name_or_path, "revision": cfg.model.revision},
            )
        kwargs, stored, qinfo = self.load_kwargs(for_training=for_training)
        auto_cls = getattr(transformers, adapter.auto_class_name(model_task(adapter)))
        log.info(
            "loading model",
            extra={"model": cfg.model.name_or_path, "dtype": stored, "attention": resolved.attention, "quantized": qinfo is not None},
        )
        try:
            model = auto_cls.from_pretrained(cfg.model.name_or_path, **kwargs)
        except Exception as exc:
            # never swallow GPU errors: OOM is handled (and re-raised) by the engine
            torch = require("torch", extra="train", purpose="Model loading")
            if isinstance(exc, getattr(torch, "OutOfMemoryError", ())) or "out of memory" in str(exc).lower():
                raise
            raise ModelCompatibilityError(
                f"failed to load model '{cfg.model.name_or_path}' (revision={cfg.model.revision}, attention="
                f"{resolved.attention}, dtype={stored}): {exc}"
            ) from exc

        resized: int | None = None
        if tokenizer is not None:
            emb_rows = model.get_input_embeddings().weight.shape[0]
            if len(tokenizer) > emb_rows:
                log.warning("tokenizer is larger than the embedding matrix; resizing", extra={"from": emb_rows, "to": len(tokenizer)})
                model.resize_token_embeddings(len(tokenizer), pad_to_multiple_of=8)
                resized = len(tokenizer)
            if getattr(model.config, "pad_token_id", None) is None and tokenizer.pad_token_id is not None:
                model.config.pad_token_id = tokenizer.pad_token_id
            gen = getattr(model, "generation_config", None)
            if gen is not None and getattr(gen, "pad_token_id", None) is None and tokenizer.pad_token_id is not None:
                gen.pad_token_id = tokenizer.pad_token_id
        if for_training:
            model.config.use_cache = False
        return LoadedModel(
            model=model,
            adapter=adapter,
            stored_dtype=stored,
            quantized=qinfo is not None,
            attention=resolved.attention,
            quantization=qinfo,
            resized_embeddings_to=resized,
        )


def load_model(
    cfg: ForgeConfig,
    resolved: ResolvedHardware,
    adapter: ModelAdapter,
    tokenizer: Any | None = None,
    *,
    for_training: bool = True,
) -> LoadedModel:
    """Functional shortcut for :class:`ModelLoader`."""
    return ModelLoader(cfg, resolved, adapter).load(tokenizer, for_training=for_training)
