"""Helpers to build tiny, randomly initialised local models + tokenizers.

Used by the test-suite, ``scripts/make_tiny_model.py`` and the docs/examples so that the whole
pipeline (train -> checkpoint -> resume -> evaluate -> export) can run on CPU in seconds without
downloading any multi-billion-parameter model. The weights are random: these models validate the
*plumbing*, never model quality.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)
# Llama-2 flavoured template: BOS is a literal inside the template (tests double-BOS handling).
LLAMA_TEMPLATE = (
    "{{ bos_token }}{% for message in messages %}"
    "{% if message['role'] == 'user' %}{{ '[INST] ' + message['content'] + ' [/INST]' }}"
    "{% elif message['role'] == 'system' %}{{ '<<SYS>>' + message['content'] + '<</SYS>> ' }}"
    "{% elif message['role'] == 'assistant' %}{{ ' ' + message['content'] + eos_token }}{% endif %}"
    "{% endfor %}"
)

_WORDS = ["the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "hello", "world", "how", "are", "you", "today", "what", "is", "two", "plus", "four", "answer", "question", "please", "thanks", "assistant", "user", "system", "help", "can", "will", "model", "train", "data", "fine", "tune", "capital", "of", "france", "paris", "berlin", "germany", "italy", "rome", "spain", "madrid", "yes", "no", "maybe", "good", "bad", "great", "small", "large", "number", "code", "python", "write", "function", "return", "value", "list", "item", "first", "second", "third"]

# tiny architecture kwargs per HF model_type (validated by tests/unit/test_model_families.py)
FAMILY_KWARGS: dict[str, dict[str, Any]] = {
    "llama": {"num_key_value_heads": 2},
    "qwen2": {"num_key_value_heads": 2},
    "qwen3": {"num_key_value_heads": 2, "head_dim": 8},
    "mistral": {"num_key_value_heads": 2},
    "gemma": {"num_key_value_heads": 2, "head_dim": 8},
    "gemma2": {"num_key_value_heads": 2, "head_dim": 8},
    "gemma3_text": {"num_key_value_heads": 2, "head_dim": 8},
    "phi": {},
    "phi3": {"num_key_value_heads": 2},
    "falcon": {"num_kv_heads": 2},
}


def synthetic_corpus(n: int = 400, seed: int = 0) -> list[str]:
    import random

    rng = random.Random(seed)
    return [" ".join(rng.choice(_WORDS) for _ in range(rng.randint(6, 24))) for _ in range(n)]


def build_tiny_tokenizer(
    *,
    style: str = "chatml",
    vocab_size: int = 400,
    with_pad: bool = True,
    bos_in_post_processor: bool = False,
    chat_template: str | None = None,
) -> Any:
    """Byte-level BPE tokenizer (fast) trained on a synthetic corpus."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast

    specials = ["<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>", "<|endoftext|>"]
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=specials,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(synthetic_corpus(), trainer)
    if bos_in_post_processor:
        tok.post_processor = processors.TemplateProcessing(
            single="<s> $A", special_tokens=[("<s>", tok.token_to_id("<s>"))]
        )
    if style == "llama":
        kwargs: dict[str, Any] = {"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>"}
        template = LLAMA_TEMPLATE
        pad = "<unk>"
    else:
        kwargs = {"eos_token": "<|im_end|>", "unk_token": "<unk>"}
        template = CHATML_TEMPLATE
        pad = "<|endoftext|>"
    if with_pad:
        kwargs["pad_token"] = pad
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, **kwargs)
    fast.chat_template = chat_template if chat_template is not None else template
    return fast


def tiny_model_config(family: str, vocab_size: int, tok: Any | None = None, **overrides: Any) -> Any:
    from transformers import CONFIG_MAPPING

    kw: dict[str, Any] = {
        "vocab_size": vocab_size,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "max_position_embeddings": 256,
    }
    kw.update(FAMILY_KWARGS.get(family, {}))
    if family == "falcon":
        kw.pop("intermediate_size")
    if tok is not None:
        kw["pad_token_id"] = tok.pad_token_id if tok.pad_token_id is not None else 0
        if tok.bos_token_id is not None:
            kw["bos_token_id"] = tok.bos_token_id
        if tok.eos_token_id is not None:
            kw["eos_token_id"] = tok.eos_token_id
    else:
        kw["pad_token_id"] = 0
    kw.update(overrides)
    return CONFIG_MAPPING[family](**kw)


def make_tiny_model(
    path: str | Path,
    *,
    family: str = "llama",
    style: str = "chatml",
    seed: int = 0,
    with_pad: bool = True,
    **overrides: Any,
) -> Path:
    """Create a tiny random model + tokenizer directory loadable with ``from_pretrained``."""
    import torch
    from transformers import AutoModelForCausalLM

    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    tok = build_tiny_tokenizer(style=style, with_pad=with_pad)
    cfg = tiny_model_config(family, len(tok), tok, **overrides)
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(cfg)
    model.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    return out


def make_tiny_seq2seq_model(path: str | Path, *, family: str = "t5", seed: int = 0) -> Path:
    """Create a tiny random encoder-decoder (T5 or BART) + tokenizer directory (tier-2 tests)."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, BartConfig, T5Config

    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    tok = build_tiny_tokenizer()
    common: dict[str, Any] = {"vocab_size": len(tok), "pad_token_id": tok.pad_token_id, "eos_token_id": tok.eos_token_id, "decoder_start_token_id": tok.pad_token_id}
    if family == "t5":
        cfg: Any = T5Config(d_model=32, d_kv=8, d_ff=64, num_layers=2, num_decoder_layers=2, num_heads=4, **common)
    elif family == "bart":
        cfg = BartConfig(d_model=32, encoder_layers=2, decoder_layers=2, encoder_attention_heads=4, decoder_attention_heads=4, encoder_ffn_dim=64, decoder_ffn_dim=64, max_position_embeddings=256, bos_token_id=tok.eos_token_id, **common)
    else:
        raise ValueError(f"unsupported seq2seq family {family!r}")
    torch.manual_seed(seed)
    AutoModelForSeq2SeqLM.from_config(cfg).save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    return out


def synthetic_instruction_rows(n: int = 40, seed: int = 0) -> list[dict[str, Any]]:
    import random

    rng = random.Random(seed)
    return [{"instruction": f"Add the numbers (case {i})", "input": f"{(a := rng.randint(1, 9))} and {(b := rng.randint(1, 9))}", "output": f"The answer is {a + b}."} for i in range(n)]


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return p


def synthetic_chat_rows(n: int = 40, seed: int = 0) -> list[dict[str, Any]]:
    import random

    rng = random.Random(seed)
    rows = []
    for i in range(n):
        a, b = rng.randint(1, 9), rng.randint(1, 9)
        rows.append(
            {
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": f"What is {a} plus {b}? (case {i})"},
                    {"role": "assistant", "content": f"The answer is {a + b}."},
                ]
            }
        )
    return rows


def synthetic_preference_rows(n: int = 24, seed: int = 0) -> list[dict[str, Any]]:
    import random

    rng = random.Random(seed)
    return [
        {
            "prompt": f"Question {i}: what is {rng.randint(1, 9)} plus {rng.randint(1, 9)}?",
            "chosen": f"The answer is correct number {i}.",
            "rejected": f"I do not know item {i}.",
        }
        for i in range(n)
    ]
