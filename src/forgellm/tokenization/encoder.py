"""Record -> (input_ids, labels) encoding with correct loss masking.

Design rules (see TECHNICAL_DECISIONS TD-03):

* Chat text is tokenized **once** with offsets and ``add_special_tokens=False`` (the template
  already contains BOS/EOS markers -> no double BOS).
* Assistant spans are character ranges derived from incremental template renders; the prefix
  property is verified for every example. Templates with ``{% generation %}`` markers use
  Hugging Face's native assistant mask.
* Labels are masked **by position**, never by comparing ids with ``pad_token_id``.
* Truncation, over-length and fully-masked examples are reported as rejections, never dropped silently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from forgellm.config.dataset import DatasetConfig, QualityRules
from forgellm.config.model import TokenizerConfig
from forgellm.data.formats import Reason, Rejection
from forgellm.errors import DataError
from forgellm.tokenization.chat_template import ChatTemplateAdapter, TemplateMaskingError
from forgellm.tokenization.loader import TokenizerBundle

IGNORE_INDEX = -100
__all__ = ["IGNORE_INDEX", "EncodeOutcome", "SFTEncoder", "TemplateMaskingError"]


@dataclass
class EncodeOutcome:
    examples: list[dict[str, list[int]]] = field(default_factory=list)
    rejection: Rejection | None = None
    truncated: bool = False
    fully_masked: bool = False
    n_tokens: int = 0  # total tokens before truncation (for statistics)
    chunks: int = 0


class SFTEncoder:
    def __init__(
        self,
        bundle: TokenizerBundle,
        dataset_cfg: DatasetConfig,
        tokenizer_cfg: TokenizerConfig,
        rules: QualityRules | None = None,
    ) -> None:
        self.bundle = bundle
        self.tok = bundle.tokenizer
        self.max_len = dataset_cfg.max_seq_length
        self.truncation = dataset_cfg.truncation
        self.loss_masking = dataset_cfg.loss_masking
        self.prompt_mode = dataset_cfg.prompt_mode
        self.tpl_with_input = dataset_cfg.plain_template_with_input
        self.tpl_no_input = dataset_cfg.plain_template_no_input
        self.add_eos = tokenizer_cfg.add_eos
        self.add_bos = tokenizer_cfg.add_bos
        self.template = ChatTemplateAdapter(self.tok, tokenizer_cfg.assistant_mask)
        self.rules = rules or dataset_cfg.quality

    # ------------------------------------------------------------------ chat template (delegated)
    @property
    def assistant_mask(self) -> str:
        return self.template.assistant_mask

    @assistant_mask.setter
    def assistant_mask(self, value: str) -> None:
        self.template.assistant_mask = value

    @property
    def anchor_fallbacks(self) -> int:
        return self.template.anchor_fallbacks

    @property
    def uses_generation_markers(self) -> bool:
        return self.template.uses_generation_markers

    def _render(self, messages: list[dict[str, str]], generation_prompt: bool) -> str:
        return self.template.render(messages, generation_prompt)

    def assistant_spans(self, messages: list[dict[str, str]], full: str) -> list[tuple[int, int]]:
        return self.template.assistant_spans(messages, full)

    def anchor_spans(self, messages: list[dict[str, str]], full: str) -> list[tuple[int, int]]:
        return self.template.anchor_spans(messages, full)

    def _spans(self, messages: list[dict[str, str]], full: str) -> list[tuple[int, int]]:
        return self.template.spans(messages, full)

    def self_test(self) -> list[str]:
        """Check the template with a synthetic multi-turn conversation. Returns problems (empty = OK)."""
        problems: list[str] = []
        if not self.bundle.has_chat_template:
            return ["tokenizer has no chat template (set tokenizer.chat_template: chatml, a Jinja string, or a file)"]
        convo = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello there."},
            {"role": "assistant", "content": "Hi! How can I help?"},
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4."},
        ]
        saved = (self.max_len, self.truncation, self.rules)
        self.max_len, self.truncation = max(self.max_len, 4096), "right"
        self.rules = self.rules.model_copy(update={"min_tokens": None, "on_fully_masked": "keep"})
        try:
            out = self.encode_messages(convo)
        except Exception as exc:
            return [f"template self-test failed: {exc}"]
        finally:
            self.max_len, self.truncation, self.rules = saved
        if out.rejection is not None:
            return [f"template self-test rejected: {out.rejection.reason.value}: {out.rejection.detail}"]
        ex = out.examples[0]
        trained = [i for i, lab in enumerate(ex["labels"]) if lab != IGNORE_INDEX]
        if not trained:
            problems.append("template self-test: no assistant tokens receive loss")
        elif len(trained) == len(ex["labels"]):
            problems.append("template self-test: every token receives loss (assistant-only masking ineffective)")
        text = self.tok.decode([ex["input_ids"][i] for i in trained])
        if "4." not in text or "How can I help" not in text:
            problems.append(f"template self-test: trained text {text!r} does not cover both assistant turns")
        bos = self.tok.bos_token_id
        if bos is not None and ex["input_ids"].count(bos) > 1:
            problems.append("template self-test: BOS appears more than once (double BOS)")
        return problems

    # ------------------------------------------------------------------ finishing
    def _finish(
        self, ids: list[int], labels: list[int], *, is_text: bool = False
    ) -> EncodeOutcome:
        n = len(ids)
        out = EncodeOutcome(n_tokens=n)
        if self.rules.min_tokens is not None and n < self.rules.min_tokens:
            out.rejection = Rejection(Reason.UNDER_MIN_TOKENS, f"{n} < {self.rules.min_tokens} tokens")
            return out
        if n > self.max_len:
            if is_text:  # continued pretraining: chunk instead of truncating
                chunks = [(ids[i : i + self.max_len], labels[i : i + self.max_len]) for i in range(0, n, self.max_len)]
                out.chunks = len(chunks)
                out.examples = [{"input_ids": a, "labels": b} for a, b in chunks if any(x != IGNORE_INDEX for x in b)]
                return out
            if self.truncation in {"drop", "error"}:
                out.rejection = Rejection(Reason.OVER_LENGTH, f"{n} tokens > max_seq_length {self.max_len}")
                return out
            out.truncated = True
            if self.truncation == "right":
                ids, labels = ids[: self.max_len], labels[: self.max_len]
            else:
                ids, labels = ids[-self.max_len :], labels[-self.max_len :]
        if all(lab == IGNORE_INDEX for lab in labels):
            out.fully_masked = True
            if self.rules.on_fully_masked in {"drop", "error"}:
                out.rejection = Rejection(Reason.FULLY_MASKED, "no target tokens remain after masking/truncation")
                return out
        out.examples = [{"input_ids": ids, "labels": labels}]
        out.chunks = 1
        return out

    # ------------------------------------------------------------------ chat
    def encode_messages(self, messages: list[dict[str, str]]) -> EncodeOutcome:
        try:
            if self.uses_generation_markers:
                return self._encode_with_markers(messages)
            full = self._render(messages, False)
            spans = self._spans(messages, full) if self.loss_masking == "assistant_only" else []
        except TemplateMaskingError as exc:
            return EncodeOutcome(rejection=Rejection(Reason.TEMPLATE_ERROR, str(exc)))
        except Exception as exc:
            return EncodeOutcome(rejection=Rejection(Reason.TEMPLATE_ERROR, f"{type(exc).__name__}: {exc}"))
        enc = self.tok(full, add_special_tokens=False, return_offsets_mapping=True)
        ids: list[int] = list(enc["input_ids"])
        offs = enc["offset_mapping"]
        if self.loss_masking == "all_tokens":
            labels = list(ids)
        else:
            labels = [IGNORE_INDEX] * len(ids)
            k = 0
            for j, (s, e) in enumerate(offs):
                # a token is a target iff it contains at least one character of an assistant span
                # (byte-level BPE may merge the space before a word into the word's token)
                while k < len(spans) and s >= spans[k][1]:
                    k += 1
                if e > s and k < len(spans) and e > spans[k][0] and s < spans[k][1]:
                    labels[j] = ids[j]
        return self._finish(ids, labels)

    def _encode_with_markers(self, messages: list[dict[str, str]]) -> EncodeOutcome:
        out = self.tok.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_assistant_tokens_mask=True,
            add_generation_prompt=False,
        )
        ids = list(out["input_ids"])
        mask = out.get("assistant_masks") or [0] * len(ids)
        if self.loss_masking == "all_tokens":
            labels = list(ids)
        else:
            labels = [t if m else IGNORE_INDEX for t, m in zip(ids, mask, strict=True)]
        return self._finish(ids, labels)

    # ------------------------------------------------------------------ plain text modes
    def _plain_encode(self, prompt: str, completion: str) -> EncodeOutcome:
        tok = self.tok
        text = prompt + completion
        add_special = self.add_bos != "never"
        enc = tok(text, add_special_tokens=add_special, return_offsets_mapping=True)
        ids: list[int] = list(enc["input_ids"])
        offs: list[tuple[int, int]] = [tuple(o) for o in enc["offset_mapping"]]
        if self.add_bos == "always" and tok.bos_token_id is not None and (not ids or ids[0] != tok.bos_token_id):
            ids.insert(0, tok.bos_token_id)
            offs.insert(0, (0, 0))
        boundary = len(prompt)
        if self.loss_masking == "all_tokens":
            labels = list(ids)
        else:
            labels = [ids[j] if (e > s and e > boundary) else IGNORE_INDEX for j, (s, e) in enumerate(offs)]
        if self.add_eos and tok.eos_token_id is not None:
            if not ids or ids[-1] != tok.eos_token_id:
                ids.append(tok.eos_token_id)
                labels.append(tok.eos_token_id)
            else:
                labels[-1] = tok.eos_token_id
        return self._finish(ids, labels)

    def encode_plain(self, prompt: str, completion: str) -> EncodeOutcome:
        """Public plain-text prompt/completion encoding (loss on the completion only)."""
        return self._plain_encode(prompt, completion)

    def encode_text(self, text: str) -> EncodeOutcome:
        """Continued pretraining: loss on every token; long documents are chunked."""
        tok = self.tok
        enc = tok(text, add_special_tokens=self.add_bos != "never")
        ids: list[int] = list(enc["input_ids"])
        if self.add_bos == "always" and tok.bos_token_id is not None and (not ids or ids[0] != tok.bos_token_id):
            ids.insert(0, tok.bos_token_id)
        if self.add_eos and tok.eos_token_id is not None and (not ids or ids[-1] != tok.eos_token_id):
            ids.append(tok.eos_token_id)
        return self._finish(ids, list(ids), is_text=True)

    # ------------------------------------------------------------------ dispatch
    def encode(self, record: dict[str, Any], fmt: str) -> EncodeOutcome:
        if fmt == "text":
            return self.encode_text(record["text"])
        if fmt == "chat":
            return self.encode_messages(record["messages"])
        if fmt == "instruction":
            instr, inp, out = record["instruction"], record.get("input", ""), record["output"]
            if self.prompt_mode == "chat_template":
                user = instr if not inp else f"{instr}\n\n{inp}"
                return self.encode_messages([{"role": "user", "content": user}, {"role": "assistant", "content": out}])
            tpl = self.tpl_with_input if inp else self.tpl_no_input
            return self._plain_encode(tpl.format(instruction=instr, input=inp), out)
        if fmt == "prompt_completion":
            if self.prompt_mode == "chat_template":
                return self.encode_messages(
                    [{"role": "user", "content": record["prompt"]}, {"role": "assistant", "content": record["completion"]}]
                )
            return self._plain_encode(record["prompt"], record["completion"])
        raise DataError(f"format '{fmt}' is not encoded by the SFT encoder (preference formats are tokenized by TRL)")

    # ------------------------------------------------------------------ statistics helper
    def count_tokens(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"])
