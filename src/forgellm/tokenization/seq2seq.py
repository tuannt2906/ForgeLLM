"""Encoder-decoder (Tier 2) encoding and collation: source -> input_ids, target -> labels.

Only ``instruction`` and ``prompt_completion`` records apply: the prompt (or the rendered instruction) is the source
sequence and the completion (or output) the target. Both get an EOS if the tokenizer did not add one, because the
decoder has to learn when to stop. The encoder exposes the same ``encode`` / ``self_test`` / ``count_tokens`` surface as
:class:`~forgellm.tokenization.encoder.SFTEncoder` so the data pipeline treats both alike.
"""

from __future__ import annotations

from typing import Any

from forgellm.config.dataset import DatasetConfig, QualityRules
from forgellm.config.model import TokenizerConfig
from forgellm.data.formats import Reason, Rejection
from forgellm.errors import DataError
from forgellm.tokenization.encoder import EncodeOutcome
from forgellm.tokenization.loader import TokenizerBundle

IGNORE_INDEX = -100


class Seq2SeqEncoder:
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
        self.tpl_with_input = dataset_cfg.plain_template_with_input
        self.tpl_no_input = dataset_cfg.plain_template_no_input
        self.add_eos = tokenizer_cfg.add_eos
        self.rules = rules or dataset_cfg.quality
        self.anchor_fallbacks = 0  # interface parity with SFTEncoder (chat templates are not used here)

    def self_test(self) -> list[str]:
        return []  # no chat template involved

    def count_tokens(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def source_text(self, record: dict[str, Any], fmt: str) -> str | None:
        if fmt == "instruction":
            instr, inp = record["instruction"], record.get("input", "")
            return (self.tpl_with_input if inp else self.tpl_no_input).format(instruction=instr, input=inp)
        if fmt == "prompt_completion":
            return str(record["prompt"])
        return None

    def target_text(self, record: dict[str, Any], fmt: str) -> str | None:
        return str(record["output"] if fmt == "instruction" else record["completion"]) if fmt in {"instruction", "prompt_completion"} else None

    def _ids(self, text: str, *, target: bool) -> list[int]:
        enc = self.tok(text_target=text, add_special_tokens=True) if target else self.tok(text, add_special_tokens=True)
        ids: list[int] = list(enc["input_ids"])
        eos = self.tok.eos_token_id
        if self.add_eos and eos is not None and (not ids or ids[-1] != eos):
            ids.append(eos)
        return ids

    def encode(self, record: dict[str, Any], fmt: str) -> EncodeOutcome:
        src, tgt = self.source_text(record, fmt), self.target_text(record, fmt)
        if src is None or tgt is None:
            raise DataError(f"format '{fmt}' is not supported for encoder-decoder models (use instruction or prompt_completion)")
        source, labels = self._ids(src, target=False), self._ids(tgt, target=True)
        out = EncodeOutcome(n_tokens=len(source) + len(labels))
        if self.rules.min_tokens is not None and len(labels) < self.rules.min_tokens:
            out.rejection = Rejection(Reason.UNDER_MIN_TOKENS, f"target has {len(labels)} < {self.rules.min_tokens} tokens")
            return out
        over = len(source) > self.max_len or len(labels) > self.max_len
        if over:
            if self.truncation in {"drop", "error"}:
                out.rejection = Rejection(Reason.OVER_LENGTH, f"source {len(source)} / target {len(labels)} tokens > max_seq_length {self.max_len}")
                return out
            out.truncated = True
            eos = self.tok.eos_token_id
            for seq in (source, labels):
                if len(seq) > self.max_len:
                    if self.truncation == "right":
                        del seq[self.max_len :]
                        if self.add_eos and eos is not None:
                            seq[-1] = eos  # keep an end marker on truncated sequences
                    else:
                        del seq[: len(seq) - self.max_len]
        if not labels:
            out.fully_masked = True
            out.rejection = Rejection(Reason.FULLY_MASKED, "empty target")
            return out
        out.examples = [{"input_ids": source, "labels": labels}]
        out.chunks = 1
        return out


class Seq2SeqCollator:
    """Pads source ids (with the pad token), target labels (with -100) and builds the encoder attention mask by length."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        sw = max(len(f["input_ids"]) for f in features)
        tw = max(len(f["labels"]) for f in features)
        ids = [f["input_ids"] + [self.pad_token_id] * (sw - len(f["input_ids"])) for f in features]
        mask = [[1] * len(f["input_ids"]) + [0] * (sw - len(f["input_ids"])) for f in features]
        labels = [f["labels"] + [IGNORE_INDEX] * (tw - len(f["labels"])) for f in features]
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
