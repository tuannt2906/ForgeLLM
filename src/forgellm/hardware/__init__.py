"""Hardware detection, profiles, memory estimation and preflight validation."""

from forgellm.hardware.detect import GPUInfo, SystemInfo, detect_system
from forgellm.hardware.memory import MemoryEstimate, ModelDims, estimate_memory
from forgellm.hardware.preflight import PreflightResult, run_preflight
from forgellm.hardware.profiles import (
    HardwareProfile,
    ResolvedHardware,
    builtin_profiles,
    resolve_hardware,
)

__all__ = [
    "GPUInfo",
    "HardwareProfile",
    "MemoryEstimate",
    "ModelDims",
    "PreflightResult",
    "ResolvedHardware",
    "SystemInfo",
    "builtin_profiles",
    "detect_system",
    "estimate_memory",
    "resolve_hardware",
    "run_preflight",
]
