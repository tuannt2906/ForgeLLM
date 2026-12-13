"""Common trainer interface (one implementation per *objective*; the *method* is handled by
``models.adaptation``) and the training context shared with the engine."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from forgellm.artifacts.manager import ArtifactRef
from forgellm.checkpoints.manager import CheckpointManager
from forgellm.checks import CheckReport
from forgellm.config.root import ForgeConfig
from forgellm.core.stop import StopFlag
from forgellm.data.pipeline import PreparedData
from forgellm.distributed.backend import DistributedBackend
from forgellm.experiments.records import RunRecord, RunStore
from forgellm.experiments.trackers.base import Tracker
from forgellm.hardware.memory import MemoryEstimate
from forgellm.hardware.profiles import ResolvedHardware
from forgellm.models.adaptation import AdaptationResult
from forgellm.models.adapters.base import ModelAdapter
from forgellm.monitoring.gpu import GPUMonitor
from forgellm.storage.base import StorageBackend
from forgellm.tokenization.loader import TokenizerBundle


@dataclass
class TrainContext:
    cfg: ForgeConfig
    store: RunStore
    record: RunRecord
    run_dir: Path
    resolved: ResolvedHardware
    adapter: ModelAdapter
    bundle: TokenizerBundle
    prepared: PreparedData
    tracker: Tracker
    manager: CheckpointManager
    stop: StopFlag
    dist: DistributedBackend
    monitor: GPUMonitor
    estimate: MemoryEstimate | None = None
    remote: tuple[StorageBackend, str] | None = None
    benchmark: bool = False
    profile: bool = False
    extra_callbacks: list[Any] = field(default_factory=list)

    @property
    def checkpoint_dir(self) -> Path:
        return self.run_dir / "checkpoints"


@dataclass
class TrainResult:
    global_step: int
    train_loss: float | None
    metrics: dict[str, Any] = field(default_factory=dict)
    interrupted: bool = False
    best_checkpoint: str | None = None
    last_checkpoint: str | None = None


class Trainer(ABC):
    """Lifecycle: validate_config -> prepare_model -> prepare_dataset -> train -> evaluate -> export."""

    objective: ClassVar[str] = ""

    def __init__(self, ctx: TrainContext) -> None:
        self.ctx = ctx
        self.cfg = ctx.cfg

    @abstractmethod
    def validate_config(self) -> CheckReport:
        """Objective-specific config validation (runs before any model is loaded)."""

    @abstractmethod
    def prepare_model(self) -> AdaptationResult:
        """Load the base model and apply the training method (full / LoRA / QLoRA)."""

    @abstractmethod
    def prepare_dataset(self) -> tuple[Any, Any | None]:
        """Return ``(train_dataset, eval_dataset_or_None)`` from the prepared data shards."""

    @abstractmethod
    def train(self, resume_from: Path | None = None) -> TrainResult: ...

    @abstractmethod
    def evaluate(self) -> dict[str, float]: ...

    @abstractmethod
    def save_checkpoint(self, tag: str = "manual") -> Path: ...

    def resume(self, checkpoint: Path) -> TrainResult:
        return self.train(resume_from=checkpoint)

    @abstractmethod
    def export(self, kind: str, checkpoint: Path | None = None) -> ArtifactRef: ...
