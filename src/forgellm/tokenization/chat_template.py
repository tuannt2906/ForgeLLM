"""ChatTemplateAdapter: everything about chat templates in one place.

* resolution from configuration (the tokenizer's own template, a builtin alias such as ``chatml``, an inline Jinja
  string or a file);
* rendering (with or without the generation prompt);
* assistant-span derivation for loss masking, in three strategies (see TECHNICAL_DECISIONS TD-03):
  native ``{% generation %}`` markers, a verified incremental *template diff*, and a scaffold-based *content anchor*
  fallback for templates that re-render earlier turns differently (e.g. Qwen3 drops past ``<think>`` blocks).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from forgellm.config.model import TokenizerConfig
from forgellm.errors import DataError

BUILTIN_TEMPLATES: dict[str, str] = {
    "chatml": (
        "{% for message in messages %}"
        "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n' }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
    ),
}
BUILTIN_TEMPLATE_TOKENS: dict[str, list[str]] = {"chatml": ["<|im_start|>", "<|im_end|>"]}
_GEN_MARKER = re.compile(r"\{%-?\s*generation\s*-?%\}")


class TemplateMaskingError(DataError):
    """The chat template cannot be used for assistant-only masking."""


class ChatTemplateAdapter:
    def __init__(self, tokenizer: Any, assistant_mask: str = "auto") -> None:
        self.tok = tokenizer
        self.assistant_mask = assistant_mask
        self.anchor_fallbacks = 0  # records that needed the content_anchor strategy (reported by the data pipeline)

    # ------------------------------------------------------------------ configuration
    @staticmethod
    def apply_config(tok: Any, tcfg: TokenizerConfig) -> tuple[str, list[str], list[str]]:
        """Install the configured template on ``tok``. Returns ``(source, added_special_tokens, warnings)``."""
        source = "tokenizer" if getattr(tok, "chat_template", None) else "none"
        added: list[str] = []
        warnings: list[str] = []
        if tcfg.chat_template_file:
            p = Path(tcfg.chat_template_file)
            if not p.is_file():
                raise DataError(f"tokenizer.chat_template_file not found: {p}")
            tok.chat_template = p.read_text(encoding="utf-8")
            return "file", added, warnings
        if not tcfg.chat_template:
            return source, added, warnings
        if tcfg.chat_template in BUILTIN_TEMPLATES:
            tok.chat_template = BUILTIN_TEMPLATES[tcfg.chat_template]
            missing = [t for t in BUILTIN_TEMPLATE_TOKENS[tcfg.chat_template] if t not in tok.get_vocab()]
            if missing:
                tok.add_special_tokens({"additional_special_tokens": missing}, replace_additional_special_tokens=False)
                added.extend(missing)
                warnings.append(
                    f"builtin template '{tcfg.chat_template}' added new special tokens {missing}; "
                    "their embeddings are untrained (the model embedding matrix will be resized)"
                )
            return f"builtin:{tcfg.chat_template}", added, warnings
        if "{%" in tcfg.chat_template or "{{" in tcfg.chat_template:
            tok.chat_template = tcfg.chat_template
            return "inline", added, warnings
        raise DataError(
            f"tokenizer.chat_template '{tcfg.chat_template}' is neither a builtin alias "
            f"({sorted(BUILTIN_TEMPLATES)}) nor a Jinja template"
        )

    # ------------------------------------------------------------------ rendering
    @property
    def has_template(self) -> bool:
        return bool(getattr(self.tok, "chat_template", None))

    def render(self, messages: list[dict[str, str]], generation_prompt: bool = False) -> str:
        return str(self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation_prompt))

    @property
    def uses_generation_markers(self) -> bool:
        tpl = getattr(self.tok, "chat_template", None) or ""
        if self.assistant_mask == "generation_markers":
            return True
        if self.assistant_mask in {"template_diff", "content_anchor"}:
            return False
        return bool(_GEN_MARKER.search(tpl if isinstance(tpl, str) else str(tpl)))

    # ------------------------------------------------------------------ assistant spans
    def assistant_spans(self, messages: list[dict[str, str]], full: str) -> list[tuple[int, int]]:
        """Character spans of assistant turns inside ``full``; raises on prefix-property violation."""
        spans: list[tuple[int, int]] = []
        for i, m in enumerate(messages):
            if m["role"] != "assistant":
                continue
            try:
                prefix = self.render(messages[:i], True) if i > 0 else self.render([], True)
            except Exception:
                prefix = ""
            upto = self.render(messages[: i + 1], False)
            if not upto.startswith(prefix):
                raise TemplateMaskingError(
                    f"chat template violates the prefix property at message {i}: the generation prompt is not a "
                    "prefix of the rendered turn. Assistant-only masking is unsafe for this template; "
                    "use tokenizer.chat_template: chatml (or a custom template) or loss_masking: all_tokens."
                )
            if not full.startswith(upto):
                raise TemplateMaskingError(
                    f"chat template re-renders earlier turns differently at message {i} (e.g. strips reasoning); "
                    "cannot derive stable assistant spans."
                )
            spans.append((len(prefix), len(upto)))
        return spans

    def anchor_spans(self, messages: list[dict[str, str]], full: str) -> list[tuple[int, int]]:
        """Assistant spans derived from the template *scaffold*, not from searching for the content.

        The conversation is rendered a second time with unique placeholder contents. The text between the
        placeholders is the scaffold (role headers, think blocks, end-of-turn tokens...). The real render must equal
        "scaffold + real contents interleaved" exactly - otherwise the template's output depends on the content
        (strips, parses, rewrites it) and the spans would be guesses, so we fail loudly. Because the scaffold is known,
        a short answer such as ``a`` or ``end`` can never be confused with scaffold text like ``<|im_start|>assistant``.

        Robust to templates that render earlier turns differently (Qwen3 drops ``<think>`` blocks of past turns). Role
        headers are not trained; the end-of-turn special token that begins the scaffold after an assistant message is.
        """
        n = len(messages)
        marks = [f"⟪{i}∷FORGE∷{i}⟫" for i in range(n)]
        ph_full = self.render([{**m, "content": marks[i]} for i, m in enumerate(messages)], False)
        scaffold: list[str] = []
        pos = 0
        for i, mk in enumerate(marks):
            j = ph_full.find(mk, pos)
            if j < 0:
                raise TemplateMaskingError(
                    f"the chat template drops, duplicates or reorders the content of message {i} ({messages[i]['role']}); "
                    "assistant masking cannot be derived. Use loss_masking: all_tokens or a different template."
                )
            scaffold.append(ph_full[pos:j])
            pos = j + len(mk)
        scaffold.append(ph_full[pos:])
        expected = scaffold[0] + "".join(messages[i]["content"] + scaffold[i + 1] for i in range(n))
        if expected != full:
            raise TemplateMaskingError(
                "the chat template output depends on the message content (it strips, parses or rewrites it), so the "
                "assistant spans cannot be derived reliably. Use loss_masking: all_tokens, a content-independent "
                "template, or a template with {% generation %} markers."
            )
        specials = sorted({t for t in self.tok.all_special_tokens if t}, key=len, reverse=True)
        spans: list[tuple[int, int]] = []
        cursor = len(scaffold[0])
        for i, m in enumerate(messages):
            start = cursor
            end = start + len(m["content"])
            tail = scaffold[i + 1]
            if m["role"] == "assistant":
                stripped = tail.lstrip()
                for sp in specials:
                    if stripped.startswith(sp):
                        end += (len(tail) - len(stripped)) + len(sp)
                        break
                spans.append((start, end))
            cursor = start + len(m["content"]) + len(tail)
        return spans

    def spans(self, messages: list[dict[str, str]], full: str) -> list[tuple[int, int]]:
        """Strategy chain: ``content_anchor`` (forced) | ``template_diff`` (strict) | auto = diff, then anchor fallback."""
        mode = self.assistant_mask
        if mode == "content_anchor":
            return self.anchor_spans(messages, full)
        try:
            return self.assistant_spans(messages, full)
        except TemplateMaskingError:
            if mode == "template_diff":
                raise  # explicitly strict
            self.anchor_fallbacks += 1  # auto: fall back and say so in the data report
            return self.anchor_spans(messages, full)
