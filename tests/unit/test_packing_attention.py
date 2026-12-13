"""Packed rows must not leak attention across examples (block-diagonal mask) and must equal unpacked logits."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from forgellm.tokenization.collator import DataCollatorForCausalLM
from forgellm.tokenization.packing import pack_examples


def test_block_diagonal_mask_shape_and_semantics() -> None:
    coll = DataCollatorForCausalLM(0, packed_attention="sdpa")
    feats = [{"input_ids": [5, 6, 7, 8, 9], "labels": [5, 6, 7, 8, 9], "position_ids": [0, 1, 0, 1, 2]},
             {"input_ids": [4, 3], "labels": [4, 3], "position_ids": [0, 1]}]
    b = coll(feats)
    m = b["attention_mask"]
    assert m.shape == (2, 1, 5, 5) and m.dtype == torch.bool
    row = m[0, 0]
    assert row[1, 0] and row[1, 1] and not row[1, 2]  # causal
    assert not row[2, 0] and not row[2, 1] and row[2, 2]  # 2nd example cannot see the 1st
    assert not row[4, 1] and row[4, 3] and row[4, 2]
    pad = m[1, 0]
    assert pad[1, 0] and not pad[3, 0] and not pad[0, 3]  # padding is isolated from real tokens
    f = DataCollatorForCausalLM(0, packed_attention="eager", mask_dtype="fp16")(feats)["attention_mask"]
    assert f.dtype == torch.float16 and f[0, 0, 2, 0] == torch.finfo(torch.float16).min and f[0, 0, 2, 2] == 0
    plain = DataCollatorForCausalLM(0, packed_attention="none")(feats)["attention_mask"]
    assert plain.shape == (2, 5)  # unchanged 2D mask when not requested


@pytest.mark.parametrize("attn", ["sdpa", "eager"])
def test_packed_logits_equal_unpacked_logits_only_with_the_block_mask(attn: str, tmp_path: Path) -> None:
    from transformers import AutoModelForCausalLM

    from forgellm.testing import make_tiny_model

    d = make_tiny_model(tmp_path / "m", family="llama")
    model = AutoModelForCausalLM.from_pretrained(str(d), attn_implementation=attn).eval()
    a = list(range(5, 17))
    b = list(range(30, 39))
    packed = next(pack_examples([{"input_ids": a, "labels": a}, {"input_ids": b, "labels": b}], max_len=64))
    assert packed["position_ids"] == list(range(len(a))) + list(range(len(b)))
    with torch.no_grad():
        alone_b = model(input_ids=torch.tensor([b])).logits[0]
        block = DataCollatorForCausalLM(0, packed_attention=attn)([packed])
        out_block = model(input_ids=block["input_ids"], attention_mask=block["attention_mask"], position_ids=block["position_ids"]).logits[0]
        none = DataCollatorForCausalLM(0, packed_attention="none")([packed])
        out_leaky = model(input_ids=none["input_ids"], attention_mask=none["attention_mask"], position_ids=none["position_ids"]).logits[0]
    n = len(a)
    assert torch.allclose(out_block[n:], alone_b, atol=1e-5), "block-diagonal packing must reproduce the unpacked logits"
    assert not torch.allclose(out_leaky[n:], alone_b, atol=1e-5), "without the mask the 2nd example sees the 1st (contamination)"
