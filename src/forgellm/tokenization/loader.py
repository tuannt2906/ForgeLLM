"""Tokenizer loading, chat-template resolution, special-token validation, fingerprinting."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from forgellm.checks import CheckReport
from forgellm.config.model import ModelConfig, TokenizerConfig
from forgellm.errors import DataError, ModelCompatibilityError
from forgellm.log import get_logger
from forgellm.utils.hashing import sha256_obj
from forgellm.utils.imports import require

log = get_logger("tokenization")

BUILTIN_TEMPLATES: dict[str, str] = {
    "chatml": (
        "{% for message in messages %}"
        "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n' }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
    ),
}
BUILTIN_TEMPLATE_TOKENS: dict[str, list[str]] = {"chatml": ["<|im_start|>", "<|im_end|>"]}


@dataclass
class TokenizerBundle:
    tokenizer: Any
    name: str
    revision: str | None
    fingerprint: str
    chat_template_source: str  # tokenizer | builtin:<alias> | inline | file | none
    pad_strategy: str  # native | configured | eos | unk
    added_tokens: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def has_chat_template(self) -> bool:
        return bool(getattr(self.tokenizer, "chat_template", None))

    def info(self) -> dict[str, Any]:
        t = self.tokenizer
        return {
            "name": self.name,
            "revision": self.revision,
            "class": type(t).__name__,
            "vocab_size": len(t),
            "fingerprint": self.fingerprint,
            "chat_template_source": self.chat_template_source,
            "pad_token": t.pad_token,
            "pad_strategy": self.pad_strategy,
            "eos_token": t.eos_token,
            "bos_token": t.bos_token,
            "padding_side": t.padding_side,
            "added_tokens": self.added_tokens,
        }


def tokenizer_fingerprint(tok: Any) -> str:
    """Stable hash of everything that influences token ids and rendering."""
    vocab = sorted(tok.get_vocab().items(), key=lambda kv: kv[1])
    return sha256_obj(
        {
            "class": type(tok).__name__,
            "vocab": vocab,
            "special": getattr(tok, "special_tokens_map", {}),
            "chat_template": getattr(tok, "chat_template", None),
        }
    )


def validate_special_tokens(tok: Any, *, need_bos: bool = False, need_eos: bool = True) -> CheckReport:
    rep = CheckReport(title="tokenizer")
    if need_eos and tok.eos_token_id is None:
        rep.add("tokenizer.eos", "fail", "tokenizer has no EOS token; the model could never learn to stop", "Set a tokenizer with eos_token or disable add_eos")
    if need_bos and tok.bos_token_id is None:
        rep.add("tokenizer.bos", "fail", "tokenizer.add_bos is 'always' but the tokenizer has no BOS token")
    if tok.pad_token_id is None:
        rep.add("tokenizer.pad", "fail", "tokenizer has no pad token")
    elif tok.pad_token_id == tok.eos_token_id:
        rep.add("tokenizer.pad", "info", "pad token == EOS token; labels are masked by position (never by id), so EOS is still learned")
    if not getattr(tok, "is_fast", False):
        rep.add("tokenizer.fast", "fail", "a fast tokenizer is required (character offsets are used for loss masking)", "Use a model/tokenizer that provides tokenizer.json")
    return rep


def load_tokenizer(tcfg: TokenizerConfig, mcfg: ModelConfig) -> TokenizerBundle:
    """Load the tokenizer. ``trust_remote_code`` is always passed explicitly."""
    transformers = require("transformers", extra="train", purpose="Tokenizer loading")
    name = tcfg.name_or_path or mcfg.name_or_path
    revision = tcfg.revision if tcfg.name_or_path else (tcfg.revision or mcfg.revision)
    if tcfg.trust_remote_code:
        log.warning("trust_remote_code=True for tokenizer", extra={"tokenizer": name, "revision": revision})
    try:
        tok = transformers.AutoTokenizer.from_pretrained(
            name,
            revision=revision,
            trust_remote_code=bool(tcfg.trust_remote_code),
            local_files_only=bool(mcfg.local_files_only),
            cache_dir=mcfg.cache_dir,
            use_fast=True,
        )
    except Exception as exc:
        hint = (
            "\nThis tokenizer needs custom code: set tokenizer.trust_remote_code: true explicitly "
            "(it is independent of model.trust_remote_code) and pin the revision to a reviewed commit."
            if "trust_remote_code" in str(exc)
            else ""
        )
        raise ModelCompatibilityError(f"cannot load tokenizer '{name}' (revision={revision}): {exc}{hint}") from exc

    warnings: list[str] = []
    added: list[str] = []

    # ---- chat template
    source = "tokenizer" if getattr(tok, "chat_template", None) else "none"
    if tcfg.chat_template_file:
        p = Path(tcfg.chat_template_file)
        if not p.is_file():
            raise DataError(f"tokenizer.chat_template_file not found: {p}")
        tok.chat_template = p.read_text(encoding="utf-8")
        source = "file"
    elif tcfg.chat_template:
        if tcfg.chat_template in BUILTIN_TEMPLATES:
            tok.chat_template = BUILTIN_TEMPLATES[tcfg.chat_template]
            source = f"builtin:{tcfg.chat_template}"
            missing = [t for t in BUILTIN_TEMPLATE_TOKENS[tcfg.chat_template] if t not in tok.get_vocab()]
            if missing:
                tok.add_special_tokens({"additional_special_tokens": missing}, replace_additional_special_tokens=False)
                added.extend(missing)
                warnings.append(
                    f"builtin template '{tcfg.chat_template}' added new special tokens {missing}; "
                    "their embeddings are untrained (the model embedding matrix will be resized)"
                )
        elif "{%" in tcfg.chat_template or "{{" in tcfg.chat_template:
            tok.chat_template = tcfg.chat_template
            source = "inline"
        else:
            raise DataError(
                f"tokenizer.chat_template '{tcfg.chat_template}' is neither a builtin alias "
                f"({sorted(BUILTIN_TEMPLATES)}) nor a Jinja template"
            )

    # ---- padding
    tok.padding_side = tcfg.padding_side
    pad_strategy = "native"
    if tcfg.pad_token:
        if tcfg.pad_token not in tok.get_vocab():
            tok.add_special_tokens({"pad_token": tcfg.pad_token})
            added.append(tcfg.pad_token)
        else:
            tok.pad_token = tcfg.pad_token
        pad_strategy = "configured"
    elif tok.pad_token is None:
        fb = tcfg.pad_token_fallback
        if fb == "error":
            raise ModelCompatibilityError("tokenizer has no pad token and tokenizer.pad_token_fallback is 'error'")
        if fb == "eos" and tok.eos_token is not None:
            tok.pad_token = tok.eos_token
            pad_strategy = "eos"
            warnings.append("pad token missing: using EOS as pad (labels are masked by position, not by token id)")
        elif tok.unk_token is not None:
            tok.pad_token = tok.unk_token
            pad_strategy = "unk"
            warnings.append("pad token missing: using UNK as pad")
        else:
            raise ModelCompatibilityError("tokenizer has no pad/eos/unk token; set tokenizer.pad_token explicitly")

    for w in warnings:
        log.warning(w)
    return TokenizerBundle(
        tokenizer=tok,
        name=name,
        revision=revision,
        fingerprint=tokenizer_fingerprint(tok),
        chat_template_source=source,
        pad_strategy=pad_strategy,
        added_tokens=added,
        warnings=warnings,
    )
