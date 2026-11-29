"""Hardware tests. ``gpu``-marked tests are skipped automatically without CUDA-enabled PyTorch.

CPU-runnable tests here parse real-world ``nvidia-smi`` output formats (including newer drivers) so detection
logic is verified without a GPU.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import forgellm.hardware.detect as detect
from forgellm.hardware import detect_system
from forgellm.monitoring import GPUMonitor

SMI_QUERY = "0, NVIDIA A100-SXM4-80GB, 81920, 81050, 550.54.15, 8.0\n1, NVIDIA A100-SXM4-80GB, 81920, 80900, 550.54.15, 8.0\n"
SMI_HEADER_OLD = "| NVIDIA-SMI 550.54.15   Driver Version: 550.54.15   CUDA Version: 12.4 |"
SMI_HEADER_NEW = "| NVIDIA-SMI 610.88   KMD Version: 610.88   CUDA UMD Version: 13.3 |"


@pytest.mark.parametrize("header,expected", [(SMI_HEADER_OLD, "12.4"), (SMI_HEADER_NEW, "13.3")])
def test_nvidia_smi_parsing(monkeypatch: pytest.MonkeyPatch, header: str, expected: str) -> None:
    def fake(args: list[str]) -> str | None:
        return header if not args else SMI_QUERY

    monkeypatch.setattr(detect, "_run_smi", fake)
    gpus, driver, cuda = detect._gpus_smi()  # type: ignore[misc]
    assert [g.name for g in gpus] == ["NVIDIA A100-SXM4-80GB"] * 2
    assert gpus[0].total_memory_mb == 81920 and gpus[0].compute_capability == (8, 0) and gpus[0].supports_bf16
    assert driver == "550.54.15" and cuda == expected


def test_nvidia_smi_without_compute_cap_field_still_works(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def fake(args: list[str]) -> str | None:
        calls.append(args)
        if args and "compute_cap" in args[0]:
            return None  # older drivers reject the field
        return SMI_HEADER_OLD if not args else "0, Tesla V100-SXM2-16GB, 16384, 16000, 470.82\n"

    monkeypatch.setattr(detect, "_run_smi", fake)
    gpus, _, _ = detect._gpus_smi()  # type: ignore[misc]
    assert gpus[0].compute_capability is None and gpus[0].supports_bf16 is None  # unknown stays unknown


def test_no_nvidia_smi_means_no_gpus_not_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(detect, "_run_smi", lambda args: None)
    monkeypatch.setattr(detect, "_gpus_nvml", lambda: None)
    monkeypatch.setattr(detect, "_gpus_torch", lambda: [])
    gpus, driver, cuda = detect.detect_gpus()
    assert gpus == [] and driver is None and cuda is None
    assert detect_system(probe_torch=False).gpu_count == 0


# ------------------------------------------------------------------------------------ real GPU
@pytest.mark.gpu
def test_cuda_detection_matches_torch() -> None:
    import torch

    s = detect_system()
    assert s.torch_cuda_available is True and s.gpu_count == torch.cuda.device_count() >= 1
    assert s.gpus[0].total_memory_mb > 1000 and s.gpus[0].compute_capability == tuple(torch.cuda.get_device_capability(0))


@pytest.mark.gpu
def test_bf16_capability_report_is_consistent() -> None:
    import torch

    g = detect_system().gpus[0]
    assert g.supports_bf16 == (g.compute_capability >= (8, 0))  # type: ignore[operator]
    if g.supports_bf16:
        assert torch.cuda.is_bf16_supported()


@pytest.mark.gpu
def test_gpu_memory_reporting_tracks_allocations() -> None:
    import torch

    mon = GPUMonitor(0)
    mon.reset_peak()
    before = mon.snapshot()["gpu_mem_allocated_gb"]
    x = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda:0")  # 256 MiB
    after = mon.snapshot()
    assert after["gpu_mem_allocated_gb"] - before == pytest.approx(0.25, abs=0.02)
    assert after["gpu_mem_peak_gb"] >= after["gpu_mem_allocated_gb"] and after["gpu_mem_total_gb"] > after["gpu_mem_free_gb"] > 0
    del x


@pytest.mark.gpu
def test_quantization_compatibility_detected() -> None:
    bnb = pytest.importorskip("bitsandbytes")
    from forgellm.config.model import QuantizationConfig
    from forgellm.models.quantization import QuantizationAdapter

    qa = QuantizationAdapter(QuantizationConfig(enabled=True, bits=4), "fp16")
    cfg = qa.build()
    assert cfg.load_in_4bit and cfg.bnb_4bit_quant_type == "nf4" and cfg.bnb_4bit_use_double_quant
    assert qa.describe()["bitsandbytes"] == bnb.__version__


@pytest.mark.gpu
def test_single_gpu_smoke_train_and_qlora(tmp_path: Path, tiny_model_dir: Path, cfg_factory: Any) -> None:
    """One real LoRA run on the GPU (fp16 so it also works on pre-Ampere cards); then QLoRA if bitsandbytes works."""
    from forgellm.core.engine import TrainingEngine

    eng = TrainingEngine(runs_dir=tmp_path / "reg")
    over: dict[str, Any] = {
        "hardware": {"profile": "generic_cuda", "precision": "fp16", "attention": "sdpa", "memory_check": "enforce"},
        "training": {"max_steps": 3, "eval_strategy": "no", "learning_rate": 1e-3},
        "evaluation": {"enabled": False},
        "output": {"directory": str(tmp_path / "out")},
    }
    rec = eng.train(cfg_factory(**over))
    assert rec.status == "completed", rec.failure
    assert rec.hardware_profile == "generic_cuda" and rec.gpu_info and rec.resolved_hardware["device"] == "cuda"
    try:
        import bitsandbytes  # noqa: F401
    except ImportError:
        pytest.skip("bitsandbytes not installed: QLoRA smoke skipped")
    q = {**over, "training": {**over["training"], "method": "qlora"}, "quantization": {"enabled": True, "bits": 4}}
    qrec = eng.train(cfg_factory(**q))
    assert qrec.status == "completed", qrec.failure
