"""Batch collation with position-based padding/masking, optionally with block-diagonal attention for packed rows."""

from __future__ import annotations

from typing import Any

IGNORE_INDEX = -100


class DataCollatorForCausalLM:
    """Pads ``input_ids`` / ``labels`` / ``position_ids``.

    * ``attention_mask`` is built from sequence *lengths* (position), so a pad token aliased to EOS never hides real
      EOS tokens.
    * Labels are padded with -100; real labels are untouched.
    * ``packed_attention``: for packed rows (examples concatenated, ``position_ids`` restarting at 0) a 4D
      block-diagonal causal mask is produced so that tokens attend only within their own example:
      ``"sdpa"`` -> boolean mask (True = attend), ``"eager"`` -> additive float mask in ``mask_dtype``,
      ``"none"`` -> plain 2D mask (use FlashAttention-2 with ``position_ids`` instead, or accept cross-example attention).
    """

    def __init__(
        self,
        pad_token_id: int,
        *,
        padding_side: str = "right",
        pad_to_multiple_of: int | None = None,
        packed_attention: str = "none",
        mask_dtype: str = "fp32",
    ):
        self.pad_token_id = pad_token_id
        self.padding_side = padding_side
        self.pad_to_multiple_of = pad_to_multiple_of
        self.packed_attention = packed_attention
        self.mask_dtype = mask_dtype

    # ------------------------------------------------------------------ packed attention
    def block_diagonal_mask(self, position_ids: Any, attention_mask: Any) -> Any:
        """(B, 1, S, S) mask: causal AND same-example. Padding positions never attend to / are attended by real tokens."""
        import torch

        starts = (position_ids == 0) & (attention_mask == 1)
        seg = torch.cumsum(starts.long(), dim=1)
        seg = torch.where(attention_mask == 1, seg, torch.full_like(seg, -1))  # padding: its own segment
        s = seg.shape[1]
        same = seg.unsqueeze(2) == seg.unsqueeze(1)
        causal = torch.tril(torch.ones(s, s, dtype=torch.bool, device=seg.device))
        allowed = (same & causal).unsqueeze(1)
        if self.packed_attention == "sdpa":
            return allowed
        dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[self.mask_dtype]
        out = torch.zeros(allowed.shape, dtype=dtype)
        return out.masked_fill(~allowed, torch.finfo(dtype).min)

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
            if self.packed_attention in {"sdpa", "eager"}:
                batch["attention_mask"] = self.block_diagonal_mask(batch["position_ids"], batch["attention_mask"])
        return batch
