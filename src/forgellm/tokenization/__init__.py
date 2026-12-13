"""Tokenization engine: loading, chat templates, loss masking, packing, collation."""

from forgellm.tokenization.adapter import TokenizerAdapter
from forgellm.tokenization.chat_template import BUILTIN_TEMPLATES, ChatTemplateAdapter
from forgellm.tokenization.collator import IGNORE_INDEX, DataCollatorForCausalLM
from forgellm.tokenization.encoder import EncodeOutcome, SFTEncoder, TemplateMaskingError
from forgellm.tokenization.loader import (
    TokenizerBundle,
    load_tokenizer,
    tokenizer_fingerprint,
    validate_special_tokens,
)
from forgellm.tokenization.packing import pack_examples

__all__ = [
    "BUILTIN_TEMPLATES",
    "IGNORE_INDEX",
    "ChatTemplateAdapter",
    "DataCollatorForCausalLM",
    "EncodeOutcome",
    "SFTEncoder",
    "TemplateMaskingError",
    "TokenizerAdapter",
    "TokenizerBundle",
    "load_tokenizer",
    "pack_examples",
    "tokenizer_fingerprint",
    "validate_special_tokens",
]
