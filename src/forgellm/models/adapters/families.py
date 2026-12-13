"""Built-in family declarations.

LoRA target names were verified against transformers 4.57 by instantiating tiny configs
(see ``tests/unit/test_model_families.py``); they are re-checked for every concrete model by
``inspect-model``. ``tier`` and ``remote_code`` reflect what the pinned transformers supports natively.
"""

from __future__ import annotations

from forgellm.models.adapters.base import ModelAdapter
from forgellm.models.capabilities import (
    ChatTemplateRequirements,
    ModelCapabilities,
    TokenizerRequirements,
)

_STD_LORA = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
_ALL_ATTN = ["flash_attention_2", "sdpa", "eager"]


def _decoder(**kw: object) -> ModelCapabilities:
    return ModelCapabilities(tier=1, **kw)


FAMILY_CAPABILITIES: list[ModelCapabilities] = [
    _decoder(
        family="qwen",
        display_name="Qwen / Qwen2 / Qwen2.5 / Qwen3",
        model_types=["qwen2", "qwen3"],
        lora_target_modules=_STD_LORA,
        min_transformers="4.51.0",
        tokenizer=TokenizerRequirements(notes=["Qwen tokenizers ship <|endoftext|> as pad and <|im_end|> as chat EOS"]),
        chat_template=ChatTemplateRequirements(
            notes=[
                "Qwen3 templates may emit <think> blocks and strip reasoning from earlier turns: the prefix property can "
                "fail for multi-turn data with reasoning content - the data pipeline detects this and fails loudly"
            ]
        ),
        notes=["Qwen1 (model_type 'qwen') needs trust_remote_code and is NOT covered by this adapter"],
    ),
    _decoder(
        family="llama",
        display_name="Llama (2/3/3.x) and Llama-architecture models (incl. DeepSeek-LLM/Coder, R1-distill-Llama)",
        model_types=["llama"],
        lora_target_modules=_STD_LORA,
        tokenizer=TokenizerRequirements(pad_token_fallback="eos", notes=["Llama tokenizers have no pad token by default"]),
    ),
    _decoder(
        family="mistral",
        display_name="Mistral",
        model_types=["mistral"],
        lora_target_modules=_STD_LORA,
        tokenizer=TokenizerRequirements(notes=["no pad token by default"]),
    ),
    _decoder(
        family="gemma",
        display_name="Gemma",
        model_types=["gemma"],
        lora_target_modules=_STD_LORA,
        notes=["Gemma expects a BOS token at the start of every sequence"],
    ),
    _decoder(
        family="gemma2",
        display_name="Gemma 2 / Gemma 3 (text)",
        model_types=["gemma2", "gemma3_text"],
        lora_target_modules=_STD_LORA,
        attn_implementations=["sdpa", "eager"],
        recommended_attention="eager",
        min_transformers="4.44.0",
        notes=[
            "Gemma 2/3 use attention soft-capping / sliding windows: 'eager' attention is recommended for training",
            "multimodal Gemma 3 (model_type 'gemma3') is Tier 3 and not supported",
        ],
    ),
    _decoder(
        family="phi",
        display_name="Phi-1/1.5/2",
        model_types=["phi"],
        lora_target_modules=["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"],
        notes=["Phi-2 uses fp16-sensitive attention: prefer bf16 or fp32 compute"],
    ),
    _decoder(
        family="phi3",
        display_name="Phi-3 / Phi-4-mini",
        model_types=["phi3"],
        lora_target_modules=["qkv_proj", "o_proj", "gate_up_proj", "down_proj"],
        special_loading=["Fused qkv_proj / gate_up_proj projections: LoRA targets differ from Llama-style models"],
        min_transformers="4.43.0",
    ),
    _decoder(
        family="falcon",
        display_name="Falcon (native transformers implementation)",
        model_types=["falcon"],
        lora_target_modules=["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"],
        remote_code="never",
        special_loading=["Legacy hub checkpoints with model_type 'RefinedWeb'/'RefinedWebModel' need trust_remote_code and are not covered"],
        tokenizer=TokenizerRequirements(notes=["Falcon tokenizers have no pad token"]),
    ),
    _decoder(
        family="deepseek",
        display_name="DeepSeek-V2 / V3 (MLA + MoE)",
        model_types=["deepseek_v2", "deepseek_v3"],
        lora_target_modules=["q_proj", "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj"],
        min_transformers="4.52.0",
        notes=[
            "Mixture-of-Experts: LoRA targets attention projections only (expert MLPs are numerous); "
            "QLoRA on MoE layers is not validated",
            "DeepSeek-LLM/Coder and R1-distill checkpoints use the 'llama' or 'qwen2' families instead",
        ],
    ),
]

SEQ2SEQ_CAPABILITIES = ModelCapabilities(
    family="seq2seq",
    display_name="Encoder-decoder models (T5, BART, ...)",
    tier=2,
    model_types=["t5", "mt5", "umt5", "longt5", "bart", "mbart", "pegasus", "marian", "led"],
    task_types=["seq2seq"],
    training_methods=["full", "lora"],
    objectives=["sft"],
    quantization_bits=[],
    lora_target_modules=["q", "k", "v", "o", "wi", "wi_0", "wi_1", "wo", "q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
    attn_implementations=["eager"],
    recommended_attention="eager",
    special_loading=["Loaded with AutoModelForSeq2SeqLM; source = prompt/instruction, target = completion/output"],
    notes=[
        "Tier 2: supervised fine-tuning on instruction / prompt_completion data (full or LoRA); chat, preference and QLoRA are not supported",
        "Capabilities are declared; validated with tiny T5/BART configs, not with real checkpoints",
    ],
)

MULTIMODAL_CAPABILITIES = ModelCapabilities(
    family="multimodal",
    display_name="Multimodal / custom architectures",
    tier=3,
    model_types=[
        "llava", "llava_next", "gemma3", "paligemma", "idefics2", "idefics3",
        "qwen2_vl", "qwen2_5_vl", "mllama", "blip", "blip-2", "internvl", "phi4_multimodal",
    ],
    task_types=["multimodal"],
    training_methods=[],
    objectives=[],
    notes=["Tier 3 is out of scope for this version: reported as unsupported"],
    validation="unsupported",
)


def builtin_adapters() -> list[ModelAdapter]:
    adapters = [ModelAdapter(c) for c in FAMILY_CAPABILITIES]
    adapters.append(ModelAdapter(SEQ2SEQ_CAPABILITIES))
    adapters.append(ModelAdapter(MULTIMODAL_CAPABILITIES))
    return adapters
