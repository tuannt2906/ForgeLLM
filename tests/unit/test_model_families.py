"""Model registry, capability declarations, and *executed* structural validation per family.

Each family is validated by instantiating a tiny random config, checking the declared LoRA targets
exist, running a forward/backward pass and attaching LoRA. This validates structure only - not real
checkpoints, tokenizers or chat templates (the compatibility report says so).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from forgellm.errors import ModelCompatibilityError
from forgellm.models import ModelAdapter, ModelCapabilities, ModelRegistry, default_registry
from forgellm.models.adaptation import apply_adaptation, linear_leaf_names
from forgellm.models.capabilities import ModelCapabilities as Caps
from forgellm.models.inspection import inspect_model
from forgellm.models.registry import ModelCapabilityRegistry
from forgellm.testing import FAMILY_KWARGS, make_tiny_model, tiny_model_config

FAMILY_TO_TYPE = {
    "qwen": ["qwen2", "qwen3"],
    "llama": ["llama"],
    "mistral": ["mistral"],
    "gemma": ["gemma"],
    "gemma2": ["gemma2"],
    "phi": ["phi"],
    "phi3": ["phi3"],
    "falcon": ["falcon"],
}


@pytest.mark.parametrize("model_type", sorted(FAMILY_KWARGS))
def test_family_structure_forward_backward_and_lora(model_type: str, cfg_factory: Any) -> None:
    import torch
    from transformers import AutoModelForCausalLM

    reg = default_registry()
    adapter = reg.find(model_type)
    assert adapter is not None, f"no adapter registered for {model_type}"
    cfg = tiny_model_config(model_type, 128)
    model = AutoModelForCausalLM.from_config(cfg)
    names = linear_leaf_names(model)
    declared = adapter.capabilities.lora_target_modules
    present = [t for t in declared if t in names]
    assert present, f"{model_type}: none of declared LoRA targets {declared} exist in {sorted(names)}"
    assert set(present) == set(adapter.resolve_lora_targets(names, "auto"))
    ids = torch.randint(0, 100, (2, 12))
    out = model(input_ids=ids, labels=ids)
    assert torch.isfinite(out.loss)
    c = cfg_factory(training={"method": "lora"})
    res = apply_adaptation(model, c, adapter)
    assert 0 < res.trainable_params < res.total_params
    out = res.model(input_ids=ids, labels=ids)
    out.loss.backward()
    grads = [p.grad is not None for p in res.model.parameters() if p.requires_grad]
    assert grads and all(grads)


@pytest.mark.parametrize("model_type", ["deepseek_v2", "deepseek_v3"])
def test_deepseek_structure(model_type: str) -> None:
    import torch
    from transformers import CONFIG_MAPPING, AutoModelForCausalLM

    cfg = CONFIG_MAPPING[model_type](
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=4, q_lora_rank=16, kv_lora_rank=16, qk_rope_head_dim=4, qk_nope_head_dim=4,
        v_head_dim=8, n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=16, n_shared_experts=1,
        first_k_dense_replace=1, n_group=1, topk_group=1, max_position_embeddings=128, pad_token_id=0,
    )
    model = AutoModelForCausalLM.from_config(cfg)
    adapter = default_registry().find(model_type)
    assert adapter is not None
    names = linear_leaf_names(model)
    assert {"q_a_proj", "kv_a_proj_with_mqa", "o_proj"} <= set(adapter.resolve_lora_targets(names, "auto"))
    ids = torch.randint(0, 100, (1, 8))
    assert torch.isfinite(model(input_ids=ids, labels=ids).loss)


def test_every_declared_model_type_is_covered_by_a_structure_test() -> None:
    """The README claim "structurally verified" must match the executed tests: keep the sets in sync."""
    covered = set(FAMILY_KWARGS) | {"deepseek_v2", "deepseek_v3", "qwen2", "qwen3"}
    declared = {mt for a in default_registry().adapters() if a.capabilities.tier == 1 for mt in a.capabilities.model_types}
    assert declared <= covered, f"declared but not structurally tested: {sorted(declared - covered)}"


def test_min_transformers_is_enforced(cfg_factory: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import forgellm.models.adapters.base as base

    qwen = default_registry().find("qwen3")
    assert qwen is not None and qwen.capabilities.min_transformers == "4.51.0"
    assert qwen.check_compatibility(cfg_factory(), precision="fp32").ok
    monkeypatch.setattr(base, "package_version", lambda name: "4.40.0" if name == "transformers" else None)
    rep = qwen.check_compatibility(cfg_factory(), precision="fp32")
    assert rep.get("model.transformers_version").status == "fail" and "4.51.0" in rep.get("model.transformers_version").message  # type: ignore[union-attr]


def test_registry_resolution_levels(tmp_path: Path) -> None:
    reg = default_registry()
    assert reg.resolve("llama").level == "declared"
    assert reg.resolve("t5").adapter is not None and reg.resolve("t5").adapter.capabilities.tier == 2  # type: ignore[union-attr]
    assert reg.resolve("llava").level == "unsupported"
    gen = reg.resolve("brand_new_arch", ["BrandNewForCausalLM"])
    assert gen.level == "generic_unvalidated" and gen.adapter is not None
    unk = reg.resolve("whisper", ["WhisperForConditionalGeneration"])
    assert unk.level == "unsupported" and unk.adapter is None
    with pytest.raises(ModelCompatibilityError):
        reg.resolve("llama", forced="does_not_exist")


def test_registry_rejects_conflicts_and_supports_plugins() -> None:
    reg = ModelRegistry()
    caps = ModelCapabilities(family="mine", display_name="Mine", model_types=["mine_arch"], lora_target_modules=["proj"])
    reg.register(ModelAdapter(caps))
    with pytest.raises(ValueError, match="conflicts"):
        reg.register(ModelAdapter(caps))
    reg.register(ModelAdapter(caps), override=True)
    assert reg.resolve("mine_arch").level == "declared"
    view = ModelCapabilityRegistry(reg)
    assert view.supported_model_types() == ["mine_arch"]
    assert view.for_model_type("nope") is None


def test_compatibility_checks(cfg_factory: Any) -> None:
    reg = default_registry()
    llama = reg.find("llama")
    assert llama is not None
    rep = llama.check_compatibility(cfg_factory(), precision="bf16")
    assert rep.ok
    assert rep.get("model.validation") is not None  # "declared, not validated" is always surfaced
    seq2seq = reg.find("t5")
    assert seq2seq is not None
    assert not seq2seq.check_compatibility(cfg_factory(), precision="fp32").ok
    gemma2 = reg.find("gemma2")
    assert gemma2 is not None
    rep2 = gemma2.check_compatibility(cfg_factory(hardware={"attention": "sdpa"}), precision="fp32")
    assert rep2.get("model.attention").status == "warn"  # type: ignore[union-attr]
    # remote code requirement must be an explicit opt-in
    caps = Caps(family="rc", display_name="rc", model_types=["rc"], remote_code="required", lora_target_modules=["q"])
    adapter = ModelAdapter(caps)
    assert not adapter.check_compatibility(cfg_factory(), precision="fp32").ok
    assert adapter.check_compatibility(cfg_factory(model={"trust_remote_code": True}), precision="fp32").ok


def test_inspect_model_local_directory(tiny_model_dir: Path) -> None:
    rep = inspect_model(str(tiny_model_dir), local_files_only=True, validate=True, budget_gb=1.0, seq_len=64)
    assert rep.family == "llama" and rep.support_level == "declared" and rep.tier == 1
    assert rep.structure_validated and rep.dims is not None and rep.dims.n_params > 0
    assert set(rep.lora_targets) >= {"q_proj", "v_proj"}
    assert set(rep.memory_estimates) == {"full", "lora", "qlora"}
    assert rep.tokenizer is not None and rep.tokenizer["has_chat_template"] is True
    assert "DECLARED" in rep.caveat
    # tied/untied param count must match a real instantiation
    from transformers import AutoModelForCausalLM

    real = AutoModelForCausalLM.from_pretrained(str(tiny_model_dir))
    assert rep.n_params == sum(p.numel() for p in real.parameters())


def test_inspect_unknown_and_missing_models_give_clear_reports(tmp_path: Path) -> None:
    rep = inspect_model(str(tmp_path / "nonexistent"), local_files_only=True)
    assert not rep.checks.ok and rep.family is None
    d = tmp_path / "weird"
    d.mkdir()
    (d / "config.json").write_text('{"model_type": "whisper", "architectures": ["WhisperForConditionalGeneration"]}', encoding="utf-8")
    rep2 = inspect_model(str(d), local_files_only=True, with_tokenizer=False)
    assert rep2.support_level in {"unsupported"} and not rep2.checks.ok
    assert any("unknown" in c.message.lower() or "not a causal" in c.message.lower() for c in rep2.checks.failures)


def test_make_tiny_model_all_families_loadable(tmp_path: Path) -> None:
    import torch
    from transformers import AutoModelForCausalLM

    for fam in ("qwen2", "mistral", "phi3"):
        d = make_tiny_model(tmp_path / fam, family=fam)
        m = AutoModelForCausalLM.from_pretrained(str(d))
        ids = torch.randint(0, 50, (1, 6))
        assert torch.isfinite(m(input_ids=ids, labels=ids).loss)
