"""Hardware detection, profiles, precision/attention resolution, memory estimates, preflight."""

from __future__ import annotations

from typing import Any

import pytest

from forgellm.checks import CheckReport
from forgellm.config import HardwareConfig
from forgellm.errors import PreflightError
from forgellm.hardware import (
    GPUInfo,
    ModelDims,
    SystemInfo,
    builtin_profiles,
    detect_system,
    estimate_memory,
    resolve_hardware,
    run_preflight,
)
from forgellm.hardware.detect import GB
from forgellm.hardware.memory import (
    estimate_checkpoint_bytes,
    quantized_bytes_per_param,
    resolve_load_dtype,
)
from forgellm.hardware.profiles import select_profile

LLAMA8B = ModelDims(
    n_params=8_030_000_000, n_linear_params=6_980_000_000, n_embedding_params=1_050_000_000, hidden_size=4096, num_layers=32,
    num_heads=32, intermediate_size=14336, vocab_size=128256, max_position_embeddings=8192, lora_params_per_rank=32 * (4 * 4096 * 2 + 3 * (4096 + 14336)) // 1,
)


def fake_system(gpus: list[GPUInfo], *, cuda: bool = True, torch: bool = True) -> SystemInfo:
    return SystemInfo(
        cpu_model="cpu", cpu_physical_cores=8, cpu_logical_cores=16, ram_total_gb=128, ram_available_gb=100, os="Linux", os_version="x",
        python_version="3.11.9", gpus=gpus, driver_version="550", torch_version="2.8.0" if torch else None,
        torch_cuda_build="12.4" if cuda else None, torch_cuda_available=cuda, disk_free_gb=500.0, disk_path="/",
    )


A100 = GPUInfo(index=0, name="NVIDIA A100-SXM4-80GB", total_memory_mb=81920, free_memory_mb=80000, compute_capability=(8, 0))
A100_40 = GPUInfo(index=0, name="NVIDIA A100-PCIE-40GB", total_memory_mb=40960, free_memory_mb=40000, compute_capability=(8, 0))
RTX2060 = GPUInfo(index=0, name="NVIDIA GeForce RTX 2060", total_memory_mb=6144, free_memory_mb=5000, compute_capability=(7, 5))


def test_detect_system_never_requires_gpu(tmp_path: Any) -> None:
    s = detect_system(probe_torch=True, disk_path=tmp_path)
    assert s.python_version and s.ram_total_gb > 0 and s.cpu_logical_cores and s.os
    assert s.disk_free_gb is not None and s.disk_free_gb > 0
    assert "torch" in s.libraries and "transformers" in s.libraries


def test_builtin_profiles_and_auto_selection() -> None:
    assert set(builtin_profiles()) == {"a100_80gb", "generic_cuda", "cpu_test"}
    assert select_profile(HardwareConfig(), fake_system([A100])).name == "a100_80gb"
    assert select_profile(HardwareConfig(), fake_system([A100_40])).name == "generic_cuda"  # A100 40GB != the 80GB profile
    assert select_profile(HardwareConfig(), fake_system([RTX2060])).name == "generic_cuda"
    assert select_profile(HardwareConfig(), fake_system([], cuda=False)).name == "cpu_test"
    assert select_profile(HardwareConfig(device="cpu"), fake_system([A100])).name == "cpu_test"


def test_a100_prefers_bf16_and_does_not_hardcode(tmp_path: Any) -> None:
    rep = CheckReport()
    r = resolve_hardware(HardwareConfig(profile="a100_80gb"), fake_system([A100]), rep)
    assert rep.ok and r.precision == "bf16" and r.attention in {"sdpa", "flash_attention_2"} and r.tf32
    # the same code path serves other hardware: no "a100" branch, only profile data
    rep2 = CheckReport()
    r2 = resolve_hardware(HardwareConfig(), fake_system([RTX2060]), rep2)
    assert r2.precision == "fp16"  # Turing has no bf16 -> documented fallback
    assert any("skipped" in n for n in r2.selection_notes)


def test_explicit_unsupported_choices_fail_instead_of_downgrading() -> None:
    rep = CheckReport()
    resolve_hardware(HardwareConfig(profile="generic_cuda", precision="bf16"), fake_system([RTX2060]), rep)
    assert rep.get("precision").status == "fail"  # type: ignore[union-attr]
    rep = CheckReport()
    resolve_hardware(HardwareConfig(attention="flash_attention_2"), fake_system([A100]), rep)  # flash-attn not installed here
    assert rep.get("attention").status == "fail"  # type: ignore[union-attr]
    rep = CheckReport()
    resolve_hardware(HardwareConfig(profile="a100_80gb"), fake_system([RTX2060]), rep)
    assert rep.get("profile_expectation").status == "fail"  # type: ignore[union-attr]
    rep = CheckReport()
    resolve_hardware(HardwareConfig(profile="generic_cuda"), fake_system([], cuda=False), rep)
    assert rep.get("device").status == "fail"  # type: ignore[union-attr]
    rep = CheckReport()
    resolve_hardware(HardwareConfig(profile="generic_cuda"), fake_system([RTX2060], cuda=False), rep)
    assert "no CUDA support" in rep.get("device").message  # type: ignore[union-attr]
    rep = CheckReport()
    resolve_hardware(HardwareConfig(profile="cpu_test", precision="fp16"), fake_system([], cuda=False), rep)
    assert rep.get("precision").status == "fail"  # type: ignore[union-attr]


def test_custom_profile_file(tmp_path: Any) -> None:
    f = tmp_path / "p.yaml"
    f.write_text("name: my_l40s\ndevice: cuda\npreferred_precision: bf16\nattention_priority: [sdpa]\nvram_headroom_fraction: 0.2\nmatch_gpu_names: [L40S]\n", encoding="utf-8")
    l40 = GPUInfo(index=0, name="NVIDIA L40S", total_memory_mb=46068, free_memory_mb=46000, compute_capability=(8, 9))
    # a profile file supplied by the user takes part in auto-selection when its GPU name matches...
    assert select_profile(HardwareConfig(profile_path=str(f)), fake_system([l40])).name == "my_l40s"
    # ...and never when the hardware differs
    assert select_profile(HardwareConfig(profile_path=str(f)), fake_system([RTX2060])).name == "generic_cuda"
    assert select_profile(HardwareConfig(profile="my_l40s", profile_path=str(f)), fake_system([l40])).vram_headroom_fraction == 0.2


def test_memory_estimator_components_make_sense() -> None:
    kw: dict[str, Any] = dict(objective="sft", precision="bf16", batch_size=1, seq_len=2048, gradient_checkpointing=True, budget_bytes=80 * GB)
    full = estimate_memory(LLAMA8B, method="full", **kw)
    lora = estimate_memory(LLAMA8B, method="lora", lora_r=16, **kw)
    qlora = estimate_memory(LLAMA8B, method="qlora", quant_bits=4, lora_r=16, **kw)
    assert abs(full.weights / GB - 8.03e9 * 2 / GB) < 0.1  # bf16 weights
    assert full.total > lora.total > qlora.total
    assert qlora.weights < lora.weights / 2.5  # 4-bit base is far smaller
    assert full.optimizer > 10 * GB and lora.optimizer < 0.5 * GB  # AdamW states only for trainable params
    assert full.verdict == "exceeds" or full.verdict == "tight"  # 8B full FT is not comfortable on 80GB
    assert qlora.verdict == "fits"
    assert estimate_memory(LLAMA8B, method="full", **{**kw, "precision": "fp16"}).weights == 8_030_000_000 * 4  # fp16 -> fp32 master weights
    no_gc = estimate_memory(LLAMA8B, method="lora", lora_r=16, **{**kw, "gradient_checkpointing": False, "seq_len": 4096})
    assert no_gc.activations > 4 * lora.activations
    big_vocab = estimate_memory(LLAMA8B, method="lora", lora_r=16, **{**kw, "batch_size": 4})
    assert big_vocab.logits == pytest.approx(4 * lora.logits)  # logits scale with batch * seq * vocab
    eager = estimate_memory(LLAMA8B, method="lora", lora_r=16, attention="eager", **kw)
    assert eager.activations > lora.activations
    dpo_full = estimate_memory(LLAMA8B, method="full", **{**kw, "objective": "dpo"})
    assert dpo_full.reference_model == 8_030_000_000 * 2
    adam8 = estimate_memory(LLAMA8B, method="full", optimizer="paged_adamw_8bit", **kw)
    assert adam8.optimizer == 8_030_000_000 * 2


def test_quantized_bytes_and_load_dtype_rules() -> None:
    assert 0.5 < quantized_bytes_per_param(4, "nf4", True) < quantized_bytes_per_param(4, "nf4", False) < 0.6
    assert resolve_load_dtype("auto", "bf16", "lora") == "bf16"
    assert resolve_load_dtype("auto", "fp16", "full") == "fp32"
    assert resolve_load_dtype("auto", "bf16", "full") == "bf16"
    assert resolve_load_dtype("fp32", "bf16", "lora") == "fp32"
    ck_lora = estimate_checkpoint_bytes(LLAMA8B, method="lora", precision="bf16", load_dtype="auto", lora_r=16, optimizer="adamw_torch", with_optimizer=True)
    ck_full = estimate_checkpoint_bytes(LLAMA8B, method="full", precision="bf16", load_dtype="auto", lora_r=16, optimizer="adamw_torch", with_optimizer=True)
    assert ck_full > 40 * ck_lora


def test_preflight_fails_early_and_explains(cfg_factory: Any) -> None:
    cfg = cfg_factory(hardware={"profile": "a100_80gb", "precision": "bf16", "memory_check": "enforce"}, training={"method": "full"})
    pf = run_preflight(cfg, system=fake_system([RTX2060]), dims=LLAMA8B)
    assert not pf.ok
    ids = {c.id for c in pf.report.failures}
    assert "profile_expectation" in ids
    with pytest.raises(PreflightError, match="profile_expectation"):
        pf.report.raise_if_failed()


def test_preflight_memory_verdicts_and_sequence_length(cfg_factory: Any) -> None:
    big = {"profile": "generic_cuda", "precision": "bf16", "attention": "sdpa", "memory_check": "enforce"}
    sys80 = fake_system([A100])
    ok = run_preflight(cfg_factory(hardware=big, training={"method": "lora", "gradient_checkpointing": True}, dataset={"max_seq_length": 2048}), system=sys80, dims=LLAMA8B)
    assert ok.report.get("memory").status in {"pass", "warn"}
    bad = run_preflight(cfg_factory(hardware=big, training={"method": "full", "per_device_train_batch_size": 8, "gradient_checkpointing": False}, dataset={"max_seq_length": 4096}), system=sys80, dims=LLAMA8B)
    assert bad.report.get("memory").status == "fail" and "EXCEEDS" in bad.report.get("memory").message  # type: ignore[union-attr]
    soft = run_preflight(cfg_factory(hardware={**big, "memory_check": "warn"}, training={"method": "full", "per_device_train_batch_size": 8, "gradient_checkpointing": False}, dataset={"max_seq_length": 4096}), system=sys80, dims=LLAMA8B)
    assert soft.report.get("memory").status == "warn"
    long = run_preflight(cfg_factory(hardware=big, dataset={"max_seq_length": 16384}), system=sys80, dims=LLAMA8B)
    assert long.report.get("sequence_length").status == "fail"  # type: ignore[union-attr]
    scaled = run_preflight(cfg_factory(hardware=big, dataset={"max_seq_length": 16384}), system=sys80, dims=LLAMA8B.model_copy(update={"rope_scaled": True}))
    assert scaled.report.get("sequence_length").status == "warn"  # type: ignore[union-attr]


def test_preflight_quantization_and_distributed_checks(cfg_factory: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    hw = {"profile": "generic_cuda", "precision": "bf16", "attention": "sdpa"}
    cpu = run_preflight(cfg_factory(hardware={"profile": "cpu_test", "precision": "fp32"}, training={"method": "qlora"}, quantization={"enabled": True}), system=fake_system([], cuda=False), dims=LLAMA8B)
    assert cpu.report.get("quantization").status == "fail"  # type: ignore[union-attr]
    monkeypatch.setenv("WORLD_SIZE", "4")
    multi = run_preflight(cfg_factory(hardware=hw), system=fake_system([A100]), dims=None)
    assert multi.report.get("distributed").status == "fail"  # type: ignore[union-attr]
    multi2 = run_preflight(cfg_factory(hardware=hw, distributed={"backend": "accelerate"}), system=fake_system([A100]), dims=None)
    assert multi2.report.get("distributed").status == "fail" and "4 processes" in multi2.report.get("distributed").message  # type: ignore[union-attr]


def test_preflight_unsafe_config_warnings(cfg_factory: Any) -> None:
    hw = {"profile": "generic_cuda", "precision": "bf16", "attention": "sdpa"}
    pf = run_preflight(cfg_factory(hardware=hw, training={"method": "full", "learning_rate": 5e-3}, model={"trust_remote_code": True, "name_or_path": "org/remote-model", "local_files_only": False}),
                       system=fake_system([A100]), dims=LLAMA8B, model_is_remote=True)
    warn_ids = {c.id for c in pf.report.warnings}
    assert {"learning_rate", "trust_remote_code", "revision_pinning"} <= warn_ids


def test_preflight_disk_check(cfg_factory: Any) -> None:
    s = fake_system([A100])
    s.disk_free_gb = 0.5
    pf = run_preflight(cfg_factory(hardware={"profile": "generic_cuda", "precision": "bf16", "attention": "sdpa"}, training={"method": "full"}), system=s, dims=LLAMA8B)
    assert pf.report.get("disk").status == "fail"


def test_attention_auto_is_resolved_over_hardware_and_model_family() -> None:
    sysA100 = fake_system([A100])
    full = ["flash_attention_2", "sdpa", "eager"]
    # family restricted to sdpa/eager (Gemma 2) + recommendation 'eager' wins over the profile's preference
    rep = CheckReport()
    r = resolve_hardware(HardwareConfig(profile="a100_80gb"), sysA100, rep, model_attention=["sdpa", "eager"], recommended_attention="eager")
    assert rep.ok and r.attention == "eager"
    # no recommendation: first backend usable on BOTH the hardware and the family (flash-attn is not installed here)
    rep = CheckReport()
    assert resolve_hardware(HardwareConfig(profile="a100_80gb"), sysA100, rep, model_attention=full).attention == "sdpa"
    # nothing in common -> failure, not a silent pick
    rep = CheckReport()
    resolve_hardware(HardwareConfig(profile="a100_80gb"), sysA100, rep, model_attention=["flash_attention_2"])
    assert rep.get("attention").status == "fail"  # type: ignore[union-attr]
    # explicit choice the family cannot do -> failure
    rep = CheckReport()
    resolve_hardware(HardwareConfig(profile="a100_80gb", attention="sdpa"), sysA100, rep, model_attention=["eager"])
    assert rep.get("attention").status == "fail" and "not supported by the model family" in rep.get("attention").message  # type: ignore[union-attr]
    # end-to-end through preflight with the real adapter data
    from forgellm.models import default_registry

    gemma = default_registry().find("gemma2")
    assert gemma is not None
    pf = run_preflight(
        ConfigFor.make(hardware={"profile": "a100_80gb", "precision": "bf16", "attention": "auto", "memory_check": "warn"}),
        system=sysA100, dims=None, adapter_attn_support=list(gemma.capabilities.attn_implementations),
        adapter_recommended_attention=gemma.capabilities.recommended_attention,
    )
    assert pf.resolved is not None and pf.resolved.attention == "eager"


class ConfigFor:
    """Tiny helper: a valid config without needing the model fixtures."""

    @staticmethod
    def make(**over: Any) -> Any:
        from forgellm.config import config_from_dict, deep_merge

        base = {
            "experiment": {"name": "t"}, "model": {"name_or_path": "some/model"},
            "dataset": {"train_path": "x.jsonl", "format": "chat"}, "training": {"method": "lora", "learning_rate": 1e-4},
            "output": {"directory": "out", "save_steps": 10},
        }
        return config_from_dict(deep_merge(base, over))


def test_doctor_distinguishes_tested_from_allowed_untested() -> None:
    from forgellm.hardware.compat import check_versions

    rep = CheckReport()
    check_versions(rep, required=set())
    tr = rep.get("lib.transformers")
    assert tr is not None and tr.status in {"pass", "info"}
    if tr.status == "pass":
        assert "exact version" in tr.message
    else:
        assert "NOT the version tested" in tr.message
    assert "never executed" in " ".join(c.message for c in rep.checks) or rep.get("lib.bitsandbytes") is None


def test_gpu_selection_by_index_free_memory_count_and_explicit_ids() -> None:
    gpus = [
        GPUInfo(index=0, name="NVIDIA A100-SXM4-80GB", total_memory_mb=81920, free_memory_mb=20000, compute_capability=(8, 0)),
        GPUInfo(index=1, name="NVIDIA A100-SXM4-80GB", total_memory_mb=81920, free_memory_mb=81000, compute_capability=(8, 0)),
        GPUInfo(index=2, name="NVIDIA A100-SXM4-80GB", total_memory_mb=81920, free_memory_mb=60000, compute_capability=(8, 0)),
    ]
    system = fake_system(gpus)

    def pick(**kw: Any) -> list[int]:
        rep = CheckReport()
        r = resolve_hardware(HardwareConfig(profile="a100_80gb", **kw), system, rep)
        assert rep.get("device").status == "pass", rep.format_failures()  # type: ignore[union-attr]
        return r.gpu_indices

    assert pick() == [0, 1, 2]
    assert pick(num_gpus=2) == [0, 1]
    assert pick(gpu_selection="most_free") == [1, 2, 0]
    assert pick(gpu_selection="most_free", num_gpus=1) == [1]
    assert pick(gpu_ids=[2, 0]) == [2, 0]  # explicit ids win and keep their order
    rep = CheckReport()
    resolve_hardware(HardwareConfig(profile="a100_80gb", num_gpus=4), system, rep)
    assert "num_gpus=4" in rep.get("device").message  # type: ignore[union-attr]
    busy = CheckReport()
    resolve_hardware(HardwareConfig(profile="a100_80gb", gpu_ids=[0]), system, busy)
    assert busy.get("gpu_busy.0").status == "warn" and "another process" in busy.get("gpu_busy.0").message  # type: ignore[union-attr]
    from forgellm.errors import ConfigError

    with pytest.raises(Exception, match="disagrees"):
        HardwareConfig(gpu_ids=[0, 1], num_gpus=3)
    with pytest.raises(Exception, match="duplicates"):
        HardwareConfig(gpu_ids=[0, 0])
    assert ConfigError  # config-level error mapping is covered in test_config


def test_bind_device_logs_without_colliding_with_logrecord_fields(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """Regression: an `extra={"name": ...}` raised KeyError on the first real CUDA run (only when INFO logging was enabled)."""
    import logging
    from types import SimpleNamespace

    import torch

    from forgellm.core.engine import TrainingEngine

    chosen: list[int] = []
    monkeypatch.setattr(torch.cuda, "set_device", chosen.append)
    resolved = SimpleNamespace(device="cuda", gpus=[SimpleNamespace(index=3, name="Fake GPU")])
    dist = SimpleNamespace(is_distributed=False)
    with caplog.at_level(logging.INFO, logger="forgellm"):
        TrainingEngine._bind_device(resolved, dist)  # type: ignore[arg-type]
    assert chosen == [3]
