"""Batch collation with position-based padding/masking."""

from __future__ import annotations

from typing import Any

IGNORE_INDEX = -100


class DataCollatorForCausalLM:
    """Pads ``input_ids`` / ``labels`` / ``position_ids``.

    * ``attention_mask`` is built from sequence *lengths* (position), so a pad token aliased to EOS
      never hides real EOS tokens.
    * Labels are padded with -100; real labels are untouched.
    """

    def __init__(self, pad_token_id: int, *, padding_side: str = "right", pad_to_multiple_of: int | None = None):
        self.pad_token_id = pad_token_id
        self.padding_side = padding_side
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        lengths = [len(f["input_ids"]) for f in features]
        width = max(lengths)
        if self.pad_to_multiple_of:
            m = self.pad_to_multiple_of
            width = ((width + m - 1) // m) * m
        has_pos = "position_ids" in features[0]

        def pad(seq: list[int], value: int) -> list[int]:
            fill = [value] * (width - len(seq))
            return fill + list(seq) if self.padding_side == "left" else list(seq) + fill

        ids = [pad(f["input_ids"], self.pad_token_id) for f in features]
        labels = [pad(f.get("labels", f["input_ids"]), IGNORE_INDEX) for f in features]
        mask = [pad([1] * n, 0) for n in lengths]
        batch: dict[str, Any] = {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        }
        if has_pos:
            batch["position_ids"] = torch.tensor([pad(f["position_ids"], 0) for f in features], dtype=torch.long)
        return batch
