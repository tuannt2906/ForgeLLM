"""System and GPU detection.

Detection order for GPUs: NVML (``nvidia-ml-py``, no CUDA context) -> ``nvidia-smi`` ->
PyTorch. Importing torch is only done when ``probe_torch`` is true and never allocates
GPU memory.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

import psutil
from pydantic import BaseModel, Field

from forgellm.utils.imports import package_version

GB = 1024**3
TRACKED_LIBS = {
    "torch": "torch",
    "transformers": "transformers",
    "tokenizers": "tokenizers",
    "peft": "peft",
    "trl": "trl",
    "accelerate": "accelerate",
    "bitsandbytes": "bitsandbytes",
    "datasets": "datasets",
    "pyarrow": "pyarrow",
    "pydantic": "pydantic",
    "mlflow": "mlflow",
    "boto3": "boto3",
    "flash_attn": "flash-attn",
    "deepspeed": "deepspeed",
    "nvidia_ml_py": "nvidia-ml-py",
}


class GPUInfo(BaseModel):
    index: int
    name: str
    total_memory_mb: int
    free_memory_mb: int | None = None
    compute_capability: tuple[int, int] | None = None
    source: str = "unknown"

    @property
    def total_gb(self) -> float:
        return self.total_memory_mb / 1024

    @property
    def supports_bf16(self) -> bool | None:
        return None if self.compute_capability is None else self.compute_capability >= (8, 0)

    @property
    def supports_flash_attention(self) -> bool | None:
        return None if self.compute_capability is None else self.compute_capability >= (8, 0)


class SystemInfo(BaseModel):
    cpu_model: str
    cpu_physical_cores: int | None
    cpu_logical_cores: int | None
    ram_total_gb: float
    ram_available_gb: float
    os: str
    os_version: str
    python_version: str
    gpus: list[GPUInfo] = Field(default_factory=list)
    driver_version: str | None = None
    nvidia_smi_cuda_version: str | None = None
    torch_version: str | None = None
    torch_cuda_build: str | None = None
    torch_cuda_available: bool | None = None
    libraries: dict[str, str | None] = Field(default_factory=dict)
    disk_path: str | None = None
    disk_free_gb: float | None = None

    @property
    def gpu_count(self) -> int:
        return len(self.gpus)

    @property
    def has_cuda_gpu(self) -> bool:
        return bool(self.gpus)


def _cpu_model() -> str:
    try:
        if sys.platform == "win32":
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            ) as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        if sys.platform.startswith("linux"):
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        if sys.platform == "darwin":
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5
            )
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip()
    except Exception:
        pass
    return platform.processor() or platform.machine() or "unknown"


def _gpus_nvml() -> tuple[list[GPUInfo], str | None] | None:
    try:
        import pynvml
    except ImportError:
        return None
    try:
        pynvml.nvmlInit()
    except Exception:
        return None
    try:
        gpus: list[GPUInfo] = []
        n = pynvml.nvmlDeviceGetCount()
        for i in range(n):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(h)
            name = name.decode() if isinstance(name, bytes) else str(name)
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            try:
                cc: tuple[int, int] | None = tuple(pynvml.nvmlDeviceGetCudaComputeCapability(h))
            except Exception:
                cc = None
            gpus.append(
                GPUInfo(
                    index=i,
                    name=name,
                    total_memory_mb=int(mem.total // (1024**2)),
                    free_memory_mb=int(mem.free // (1024**2)),
                    compute_capability=cc,
                    source="nvml",
                )
            )
        drv = pynvml.nvmlSystemGetDriverVersion()
        drv = drv.decode() if isinstance(drv, bytes) else str(drv)
        return gpus, drv
    except Exception:
        return None
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def _run_smi(args: list[str]) -> str | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, *args], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def _gpus_smi() -> tuple[list[GPUInfo], str | None, str | None] | None:
    fields = "index,name,memory.total,memory.free,driver_version,compute_cap"
    out = _run_smi([f"--query-gpu={fields}", "--format=csv,noheader,nounits"])
    has_cc = out is not None
    if out is None:
        out = _run_smi(
            ["--query-gpu=index,name,memory.total,memory.free,driver_version", "--format=csv,noheader,nounits"]
        )
    if out is None:
        return None
    gpus: list[GPUInfo] = []
    driver: str | None = None
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        cc: tuple[int, int] | None = None
        if has_cc and len(parts) >= 6 and re.match(r"^\d+\.\d+$", parts[5]):
            major, minor = parts[5].split(".")
            cc = (int(major), int(minor))
        try:
            gpus.append(
                GPUInfo(
                    index=int(parts[0]),
                    name=parts[1],
                    total_memory_mb=int(float(parts[2])),
                    free_memory_mb=int(float(parts[3])),
                    compute_capability=cc,
                    source="nvidia-smi",
                )
            )
        except ValueError:
            continue
        driver = parts[4]
    header = _run_smi([]) or ""
    m = re.search(r"CUDA (?:UMD )?Version:\s*([0-9.]+)", header)
    return gpus, driver, (m.group(1) if m else None)


def _gpus_torch() -> list[GPUInfo]:
    try:
        import torch
    except ImportError:
        return []
    if not torch.cuda.is_available():
        return []
    gpus = []
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        try:
            free, _ = torch.cuda.mem_get_info(i)
            free_mb: int | None = int(free // (1024**2))
        except Exception:
            free_mb = None
        gpus.append(
            GPUInfo(
                index=i,
                name=p.name,
                total_memory_mb=int(p.total_memory // (1024**2)),
                free_memory_mb=free_mb,
                compute_capability=(p.major, p.minor),
                source="torch",
            )
        )
    return gpus


def detect_gpus() -> tuple[list[GPUInfo], str | None, str | None]:
    """Return ``(gpus, driver_version, nvidia_smi_cuda_version)``."""
    nv = _gpus_nvml()
    smi = _gpus_smi()
    if nv is not None and nv[0]:
        gpus, driver = nv
        cuda_ver = smi[2] if smi else None
        if any(g.compute_capability is None for g in gpus) and smi:
            by_idx = {g.index: g for g in smi[0]}
            for g in gpus:
                if g.compute_capability is None and g.index in by_idx:
                    g.compute_capability = by_idx[g.index].compute_capability
        return gpus, driver, cuda_ver
    if smi is not None and smi[0]:
        return smi
    return _gpus_torch(), None, None


def nearest_existing(path: str | Path) -> Path:
    p = Path(path).expanduser().resolve()
    while not p.exists() and p != p.parent:
        p = p.parent
    return p


def detect_system(*, probe_torch: bool = True, disk_path: str | Path | None = None) -> SystemInfo:
    """Collect facts about the machine. Never allocates GPU memory."""
    vm = psutil.virtual_memory()
    gpus, driver, smi_cuda = detect_gpus()
    torch_version = package_version("torch")
    cuda_build: str | None = None
    cuda_available: bool | None = None
    if probe_torch and torch_version is not None:
        try:
            import torch

            cuda_build = torch.version.cuda
            cuda_available = bool(torch.cuda.is_available())
            if not gpus and cuda_available:
                gpus = _gpus_torch()
            for g in gpus:
                if g.compute_capability is None and cuda_available:
                    try:
                        g.compute_capability = tuple(torch.cuda.get_device_capability(g.index))  # type: ignore[assignment]
                    except Exception:
                        pass
        except Exception:
            cuda_available = None
    disk_free = None
    disk_p = None
    if disk_path is not None:
        disk_p = str(nearest_existing(disk_path))
        disk_free = shutil.disk_usage(disk_p).free / GB
    return SystemInfo(
        cpu_model=_cpu_model(),
        cpu_physical_cores=psutil.cpu_count(logical=False),
        cpu_logical_cores=psutil.cpu_count(logical=True),
        ram_total_gb=round(vm.total / GB, 2),
        ram_available_gb=round(vm.available / GB, 2),
        os=platform.system(),
        os_version=platform.version(),
        python_version=platform.python_version(),
        gpus=gpus,
        driver_version=driver,
        nvidia_smi_cuda_version=smi_cuda,
        torch_version=torch_version,
        torch_cuda_build=cuda_build,
        torch_cuda_available=cuda_available,
        libraries={name: _lib_version(name, dist) for name, dist in TRACKED_LIBS.items()},
        disk_path=disk_p,
        disk_free_gb=round(disk_free, 2) if disk_free is not None else None,
    )


def _lib_version(name: str, dist: str) -> str | None:
    v = package_version(dist)
    if v is None and name == "mlflow":
        v = package_version("mlflow-skinny")  # client-only distribution is sufficient for tracking
    return v


def world_size_from_env() -> int:
    for var in ("WORLD_SIZE", "ACCELERATE_NUM_PROCESSES"):
        v = os.environ.get(var)
        if v and v.isdigit():
            return int(v)
    return 1
