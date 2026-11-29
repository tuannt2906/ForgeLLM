"""Optional distributed backends, kept separate from trainers.

HF ``Trainer`` already speaks Accelerate/torch.distributed, so a backend here only (1) validates
the launch, (2) exposes rank/world-size for rank-zero side effects, (3) contributes
``TrainingArguments`` overrides. DeepSpeed ZeRO and FSDP are reserved names (rejected by the
config schema with an explicit message).

Launch multi-GPU runs with::

    accelerate launch --num_processes N -m forgellm.cli.main train --config cfg.yaml --run-id <ID>

A shared ``--run-id`` is mandatory so all ranks write into the same run directory.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any

from forgellm.checks import CheckReport
from forgellm.config.root import ForgeConfig
from forgellm.config.training import DistributedConfig
from forgellm.errors import NotImplementedFeatureError


def _env_int(*names: str, default: int) -> int:
    for n in names:
        v = os.environ.get(n)
        if v is not None and v.lstrip("-").isdigit():
            return int(v)
    return default


class DistributedBackend(ABC):
    name = "base"

    @property
    def rank(self) -> int:
        return _env_int("RANK", "ACCELERATE_PROCESS_INDEX", default=0)

    @property
    def local_rank(self) -> int:
        return _env_int("LOCAL_RANK", "ACCELERATE_LOCAL_PROCESS_INDEX", default=0)

    @property
    def world_size(self) -> int:
        return _env_int("WORLD_SIZE", "ACCELERATE_NUM_PROCESSES", default=1)

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    @abstractmethod
    def validate(self, cfg: ForgeConfig, run_id_provided: bool) -> CheckReport: ...

    @abstractmethod
    def training_args(self, cfg: ForgeConfig) -> dict[str, Any]: ...


class NoDistributed(DistributedBackend):
    name = "none"

    def validate(self, cfg: ForgeConfig, run_id_provided: bool) -> CheckReport:
        rep = CheckReport(title="distributed")
        if self.world_size > 1:
            rep.add(
                "distributed.backend",
                "fail",
                f"{self.world_size} processes were launched but distributed.backend is 'none'",
                "Set distributed.backend: accelerate",
            )
        return rep

    def training_args(self, cfg: ForgeConfig) -> dict[str, Any]:
        return {}


class AccelerateBackend(DistributedBackend):
    name = "accelerate"

    def __init__(self, dcfg: DistributedConfig) -> None:
        self.dcfg = dcfg

    def validate(self, cfg: ForgeConfig, run_id_provided: bool) -> CheckReport:
        rep = CheckReport(title="distributed")
        if self.is_distributed and not run_id_provided:
            rep.add(
                "distributed.run_id",
                "fail",
                "multi-process launch requires an explicit shared --run-id (or $FORGELLM_RUN_ID) so that every "
                "rank uses the same run directory",
                "finetune train --config ... --run-id my-run-001",
            )
        if cfg.model.device_map == "auto" and self.is_distributed:
            rep.add("distributed.device_map", "fail", "model.device_map: auto cannot be combined with multi-process DDP")
        rep.add("distributed.world", "info", f"rank {self.rank}/{self.world_size} (local {self.local_rank})")
        return rep

    def training_args(self, cfg: ForgeConfig) -> dict[str, Any]:
        if not self.is_distributed:
            return {}
        return {
            "ddp_find_unused_parameters": self.dcfg.ddp_find_unused_parameters,
            "ddp_timeout": self.dcfg.ddp_timeout_s,
        }


def build_backend(cfg: DistributedConfig) -> DistributedBackend:
    if cfg.backend == "none":
        return NoDistributed()
    if cfg.backend == "accelerate":
        return AccelerateBackend(cfg)
    raise NotImplementedFeatureError(f"distributed backend '{cfg.backend}' is planned but not implemented")
