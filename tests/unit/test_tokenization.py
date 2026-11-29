"""Tokenization, chat-template loss masking, packing and collation (EOS/BOS/pad/truncation/mask)."""

from __future__ import annotations

from typing import Any

import pytest

from forgellm.config import DatasetConfig, TokenizerConfig
from forgellm.data.formats import Reason
from forgellm.testing import build_tiny_tokenizer
from forgellm.tokenization import (
    IGNORE_INDEX,
    DataCollatorForCausalLM,
    SFTEncoder,
    TokenizerBundle,
    pack_examples,
    tokenizer_fingerprint,
    validate_special_tokens,
)

CONVO = [
    {"role": "system", "content": "be nice"},
    {"role": "user", "content": "what is two plus four"},
    {"role": "assistant", "content": "six"},
    {"role": "user", "content": "thanks"},
    {"role": "assistant", "content": "good"},
]


def make_encoder(tok: Any, **ds: Any) -> SFTEncoder:
    dcfg = DatasetConfig(train_path="x.jsonl", format=ds.pop("format", "chat"), max_seq_length=ds.pop("max_seq_length", 128), **ds)
    tcfg = TokenizerConfig(**({"add_bos": ds.pop("add_bos")} if "add_bos" in ds else {}))
    bundle = TokenizerBundle(tok, "tiny", None, tokenizer_fingerprint(tok), "tokenizer", "native")
    return SFTEncoder(bundle, dcfg, tcfg)


def trained_text(tok: Any, ex: dict[str, list[int]]) -> str:
    return tok.decode([i for i, lab in zip(ex["input_ids"], ex["labels"], strict=True) if lab != IGNORE_INDEX])


def test_assistant_only_masking_covers_both_turns_and_eos(tiny_tokenizer: Any) -> None:
    enc = make_encoder(tiny_tokenizer)
    out = enc.encode_messages(CONVO)
    assert out.rejection is None
    ex = out.examples[0]
    text = trained_text(tiny_tokenizer, ex)
    assert "six" in text and "good" in text
    assert "what is" not in text and "be nice" not in text and "thanks" not in text
    # the end-of-turn token (EOS here) of the last assistant turn must be trained, so the model learns to stop
    eos = tiny_tokenizer.eos_token_id
    assert ex["labels"][-2] == eos or ex["labels"][-1] == eos
    assert len(ex["input_ids"]) == len(ex["labels"])


def test_all_tokens_masking_trains_everything(tiny_tokenizer: Any) -> None:
    enc = make_encoder(tiny_tokenizer, loss_masking="all_tokens")
    ex = enc.encode_messages(CONVO).examples[0]
    assert ex["labels"] == ex["input_ids"]


def test_template_self_test_passes_for_chatml(tiny_tokenizer: Any) -> None:
    assert make_encoder(tiny_tokenizer).self_test() == []


def test_no_double_bos_with_template_that_contains_bos() -> None:
    tok = build_tiny_tokenizer(style="llama", bos_in_post_processor=True)  # post-processor WOULD add a 2nd BOS
    enc = make_encoder(tok)
    ex = enc.encode_messages(CONVO[1:]).examples[0]
    assert ex["input_ids"].count(tok.bos_token_id) == 1
    assert ex["input_ids"][0] == tok.bos_token_id
    assert enc.self_test() == []


def test_pad_aliased_to_eos_does_not_mask_real_eos() -> None:
    tok = build_tiny_tokenizer(with_pad=False)
    tok.pad_token = tok.eos_token  # the common fallback
    assert tok.pad_token_id == tok.eos_token_id
    enc = make_encoder(tok)
    ex = enc.encode_messages(CONVO).examples[0]
    assert any(lab == tok.eos_token_id for lab in ex["labels"]), "EOS labels must survive when pad == EOS"
    # collation pads by position, so real EOS labels stay and padding is -100
    coll = DataCollatorForCausalLM(tok.pad_token_id)
    short = {"input_ids": ex["input_ids"][:5], "labels": ex["labels"][:5]}
    batch = coll([ex, short])
    assert batch["labels"].shape == batch["input_ids"].shape
    n_long, n_short = len(ex["input_ids"]), 5
    assert (batch["labels"][1, n_short:] == IGNORE_INDEX).all()
    assert batch["attention_mask"][1].tolist() == [1] * n_short + [0] * (n_long - n_short)
    eos_positions = [i for i, t in enumerate(ex["input_ids"]) if t == tok.eos_token_id]
    assert all(batch["attention_mask"][0, p].item() == 1 for p in eos_positions)


def test_truncation_right_left_and_policies(tiny_tokenizer: Any) -> None:
    long_convo = [
        {"role": "user", "content": "hello there"},
        {"role": "assistant", "content": "hello world " * 20},
    ]
    right = make_encoder(tiny_tokenizer, max_seq_length=40, truncation="right").encode_messages(long_convo)
    assert right.truncated and len(right.examples[0]["input_ids"]) == 40
    # right-truncation cuts the assistant answer: still has target tokens
    assert any(lab != IGNORE_INDEX for lab in right.examples[0]["labels"])
    left = make_encoder(tiny_tokenizer, max_seq_length=40, truncation="left").encode_messages(long_convo)
    assert left.truncated and len(left.examples[0]["input_ids"]) == 40
    drop = make_encoder(tiny_tokenizer, max_seq_length=40, truncation="drop").encode_messages(long_convo)
    assert drop.rejection is not None and drop.rejection.reason == Reason.OVER_LENGTH
    assert drop.examples == []  # reported via rejection, never silently lost


def test_fully_masked_after_truncation_is_reported(tiny_tokenizer: Any) -> None:
    convo = [
        {"role": "user", "content": "the quick brown fox jumps over " * 8},
        {"role": "assistant", "content": "ok"},
    ]
    out = make_encoder(tiny_tokenizer, max_seq_length=16, truncation="right").encode_messages(convo)
    assert out.fully_masked is True
    assert out.rejection is not None and out.rejection.reason == Reason.FULLY_MASKED


def test_attention_mask_matches_lengths(tiny_tokenizer: Any) -> None:
    enc = make_encoder(tiny_tokenizer)
    exs = [enc.encode_messages(CONVO).examples[0], enc.encode_messages(CONVO[1:3]).examples[0]]
    batch = DataCollatorForCausalLM(tiny_tokenizer.pad_token_id)(exs)
    for row, ex in enumerate(exs):
        n = len(ex["input_ids"])
        assert batch["attention_mask"][row].sum().item() == n
        assert batch["input_ids"][row, n:].eq(tiny_tokenizer.pad_token_id).all()
    left = DataCollatorForCausalLM(tiny_tokenizer.pad_token_id, padding_side="left")(exs)
    assert left["attention_mask"][1, 0].item() == 0 and left["attention_mask"][1, -1].item() == 1


def test_plain_prompt_completion_masks_prompt_and_appends_eos(tiny_tokenizer: Any) -> None:
    enc = make_encoder(tiny_tokenizer, format="prompt_completion", prompt_mode="plain")
    out = enc.encode({"prompt": "what is two plus four ", "completion": "six"}, "prompt_completion")
    ex = out.examples[0]
    txt = trained_text(tiny_tokenizer, ex)
    assert "six" in txt and "what is" not in txt
    assert ex["input_ids"][-1] == tiny_tokenizer.eos_token_id and ex["labels"][-1] == tiny_tokenizer.eos_token_id


def test_plain_mode_bos_handling_auto_never_always() -> None:
    tok = build_tiny_tokenizer(style="llama", bos_in_post_processor=True)
    rec = {"prompt": "hello world ", "completion": "good"}
    auto = make_encoder(tok, format="prompt_completion", prompt_mode="plain").encode(rec, "prompt_completion")
    assert auto.examples[0]["input_ids"][0] == tok.bos_token_id
    assert auto.examples[0]["labels"][0] == IGNORE_INDEX  # BOS is never a target
    tcfg_never = TokenizerConfig(add_bos="never")
    dcfg = DatasetConfig(train_path="x", format="prompt_completion", prompt_mode="plain", max_seq_length=64)
    bundle = TokenizerBundle(tok, "t", None, "fp", "tokenizer", "native")
    never = SFTEncoder(bundle, dcfg, tcfg_never).encode(rec, "prompt_completion")
    assert tok.bos_token_id not in never.examples[0]["input_ids"]


def test_instruction_format_plain_template(tiny_tokenizer: Any) -> None:
    enc = make_encoder(tiny_tokenizer, format="instruction", prompt_mode="plain")
    out = enc.encode({"instruction": "add", "input": "two four", "output": "six"}, "instruction")
    text = tiny_tokenizer.decode(out.examples[0]["input_ids"])
    assert "### Instruction:" in text and "### Input:" in text and "### Response:" in text
    assert "six" in trained_text(tiny_tokenizer, out.examples[0])


def test_cpt_text_chunks_long_documents(tiny_tokenizer: Any) -> None:
    enc = make_encoder(tiny_tokenizer, format="text", max_seq_length=32)
    out = enc.encode({"text": "the quick brown fox jumps over the lazy dog " * 20}, "text")
    assert out.chunks > 1
    assert all(len(e["input_ids"]) <= 32 for e in out.examples)
    assert all(e["labels"] == e["input_ids"] for e in out.examples)


def test_prefix_property_violation_fails_loudly_in_strict_mode_and_recovers_in_auto() -> None:
    bad = (
        "{% for m in messages %}{% if m['role'] == 'assistant' %}<A>{{ m['content'] }}</A>"
        "{% else %}<U>{{ m['content'] }}</U>{% endif %}{% endfor %}"
        "{% if add_generation_prompt %}<ASSIST_HEADER_NOT_IN_TURN>{% endif %}"
    )
    tok = build_tiny_tokenizer(chat_template=bad)
    strict = make_encoder(tok)
    strict.assistant_mask = "template_diff"  # explicit: never fall back
    problems = strict.self_test()
    assert problems and "prefix property" in problems[0]
    out = strict.encode_messages(CONVO)
    assert out.rejection is not None and out.rejection.reason == Reason.TEMPLATE_ERROR
    auto = make_encoder(tok)  # auto: falls back to content_anchor, records that it did
    assert auto.self_test() == [] and auto.anchor_fallbacks >= 1


def test_generation_marker_templates_use_native_mask() -> None:
    tpl = (
        "{% for m in messages %}{% if m['role'] == 'assistant' %}{{ '<|im_start|>assistant\\n' }}"
        "{% generation %}{{ m['content'] + '<|im_end|>' }}{% endgeneration %}{{ '\\n' }}"
        "{% else %}{{ '<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>\\n' }}{% endif %}{% endfor %}"
    )
    tok = build_tiny_tokenizer(chat_template=tpl)
    enc = make_encoder(tok)
    assert enc.uses_generation_markers
    ex = enc.encode_messages(CONVO).examples[0]
    text = trained_text(tok, ex)
    assert "six" in text and "good" in text and "what is" not in text


def test_pack_examples_resets_positions_and_masks_boundaries() -> None:
    exs = [
        {"input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
        {"input_ids": [4, 5], "labels": [4, 5]},
        {"input_ids": [6, 7, 8, 9], "labels": [6, 7, 8, 9]},
    ]
    packed = list(pack_examples(exs, max_len=6))
    assert len(packed) == 2
    first = packed[0]
    assert first["input_ids"] == [1, 2, 3, 4, 5]
    assert first["position_ids"] == [0, 1, 2, 0, 1]
    assert first["labels"][3] == IGNORE_INDEX  # first label of 2nd segment must not be learned across the boundary
    assert packed[1]["input_ids"] == [6, 7, 8, 9]
    with pytest.raises(ValueError):
        list(pack_examples([{"input_ids": list(range(10)), "labels": list(range(10))}], max_len=4))


def test_special_token_validation_reports_problems() -> None:
    tok = build_tiny_tokenizer(with_pad=False)
    rep = validate_special_tokens(tok)
    assert rep.get("tokenizer.pad").status == "fail"
    tok.pad_token = tok.eos_token
    rep2 = validate_special_tokens(tok)
    assert rep2.get("tokenizer.pad").status == "info"
    assert rep2.ok


def test_tokenizer_fingerprint_changes_with_template(tiny_tokenizer: Any) -> None:
    a = tokenizer_fingerprint(tiny_tokenizer)
    other = build_tiny_tokenizer(chat_template=tiny_tokenizer.chat_template + " ")
    assert a != tokenizer_fingerprint(other)
    assert a == tokenizer_fingerprint(build_tiny_tokenizer())


# ---- templates that re-render history (real example: Qwen3 drops <think> blocks of past turns)
QWEN3_LIKE = (
    "{% for m in messages %}{% if m['role'] == 'assistant' %}{{ '<|im_start|>assistant\n' }}"
    "{% if loop.last %}{{ '<think>\n\n</think>\n\n' }}{% endif %}{{ m['content'] + '<|im_end|>\n' }}"
    "{% else %}{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n' }}{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n<think>\n\n</think>\n\n' }}{% endif %}"
)


def test_content_anchor_handles_templates_that_rerender_history() -> None:
    tok = build_tiny_tokenizer(chat_template=QWEN3_LIKE)
    # strict diff mode refuses (loudly) ...
    strict = make_encoder(tok, format="chat")
    strict.assistant_mask = "template_diff"
    out = strict.encode_messages(CONVO)
    assert out.rejection is not None and out.rejection.reason == Reason.TEMPLATE_ERROR and "re-renders" in out.rejection.detail
    # ... auto falls back to content_anchor and says so
    enc = make_encoder(tok, format="chat")
    ex = enc.encode_messages(CONVO).examples[0]
    assert enc.anchor_fallbacks == 1 and enc.self_test() == []
    text = trained_text(tok, ex)
    assert "six" in text and "good" in text and tok.eos_token in text  # both turns + end-of-turn token
    assert "what is" not in text and "be nice" not in text and "thanks" not in text and "assistant" not in text.replace("good", "")
    # explicit content_anchor never touches the diff path
    anchor = make_encoder(tok, format="chat")
    anchor.assistant_mask = "content_anchor"
    assert trained_text(tok, anchor.encode_messages(CONVO).examples[0]) == text and anchor.anchor_fallbacks == 0


def test_content_anchor_locates_duplicate_contents_in_order() -> None:
    tok = build_tiny_tokenizer(chat_template=QWEN3_LIKE)
    enc = make_encoder(tok, format="chat")
    convo = [
        {"role": "user", "content": "yes"},
        {"role": "assistant", "content": "yes"},  # same string as the user turn: the user's must not be trained
        {"role": "user", "content": "no"},
        {"role": "assistant", "content": "yes"},
    ]
    ex = enc.encode_messages(convo).examples[0]
    full = tok.decode(ex["input_ids"])
    spans = enc.anchor_spans(convo, enc._render(convo, False))
    assert len(spans) == 2 and spans[0][0] < spans[1][0]
    rendered = enc._render(convo, False)
    assert rendered[: spans[0][0]].count("yes") == 1  # exactly the user's "yes" precedes the first assistant span
    assert trained_text(tok, ex).count("yes") == 2 and full.count("yes") == 3


def test_content_anchor_fails_loudly_when_template_rewrites_content() -> None:
    shout = (
        "{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\n' + m['content'] | upper + '<|im_end|>\n' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
    )
    tok = build_tiny_tokenizer(chat_template=shout)
    enc = make_encoder(tok, format="chat")
    enc.assistant_mask = "content_anchor"
    out = enc.encode_messages(CONVO)
    assert out.rejection is not None and "depends on the message content" in out.rejection.detail


def test_content_anchor_is_not_fooled_by_contents_that_appear_in_the_scaffold() -> None:
    """Short answers like 'a' or 'end' also occur inside '<|im_start|>assistant' / '<|im_end|>': a naive find()
    would label scaffold text instead of the real answer."""
    tok = build_tiny_tokenizer(chat_template=QWEN3_LIKE)
    for answer in ("a", "end", "im", "think", "assistant"):
        convo = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": answer},
            {"role": "user", "content": "s"},
            {"role": "assistant", "content": answer},
        ]
        enc = make_encoder(tok, format="chat")
        enc.assistant_mask = "content_anchor"
        ex = enc.encode_messages(convo).examples[0]
        trained = trained_text(tok, ex)
        assert trained == f"{answer}<|im_end|>{answer}<|im_end|>", (answer, trained)
        full = enc._render(convo, False)
        spans = enc.anchor_spans(convo, full)
        assert [full[a:b] for a, b in spans] == [f"{answer}<|im_end|>"] * 2


def test_content_anchor_refuses_templates_whose_output_depends_on_the_content() -> None:
    """e.g. templates that strip/parse message content: spans cannot be derived reliably -> loud failure."""
    strip = (
        "{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\n' + (m['content'] | replace('x', 'y')) + '<|im_end|>\n' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
    )
    tok = build_tiny_tokenizer(chat_template=strip)
    enc = make_encoder(tok, format="chat")
    enc.assistant_mask = "content_anchor"
    out = enc.encode_messages([{"role": "user", "content": "xx"}, {"role": "assistant", "content": "fox"}])
    assert out.rejection is not None and "depends on the message content" in out.rejection.detail
