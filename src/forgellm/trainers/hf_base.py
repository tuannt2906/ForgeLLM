"""Shared implementation on top of Hugging Face ``Trainer`` (used by SFT, CPT and the TRL trainers)."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path
from typing import Any

from transformers import EarlyStoppingCallback, TrainingArguments
from transformers.trainer_callback import PrinterCallback

from forgellm.artifacts.manager import ArtifactManager, ArtifactRef
from forgellm.callbacks import (
    CheckpointCallback,
    FinalStepCallback,
    NaNGuardCallback,
    ProfilingCallback,
    StopFlagCallback,
    StructuredProgressCallback,
    ThroughputCallback,
    TrackingCallback,
)
from forgellm.checks import CheckReport
from forgellm.errors import CheckpointNotFoundError, ForgeError, TrainingError
from forgellm.log import get_logger
from forgellm.models.adaptation import AdaptationResult, apply_adaptation
from forgellm.models.loader import LoadedModel, load_model, model_task
from forgellm.trainers.base import Trainer, TrainResult

log = get_logger("trainers")


def filter_kwargs(cls: type, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Keep only kwargs the installed version of ``cls`` accepts (cross-version safety); log the rest."""
    params = inspect.signature(cls).parameters
    ok = {k: v for k, v in kwargs.items() if k in params}
    dropped = sorted(set(kwargs) - set(ok))
    if dropped:
        log.warning("TrainingArguments not supported by the installed transformers/trl; ignored", extra={"ignored": dropped})
    return ok


class HFTrainerBase(Trainer):
    wrap_peft = True  # False: TRL wraps the model itself from a peft_config

    def __init__(self, ctx: Any) -> None:
        super().__init__(ctx)
        self.loaded: LoadedModel | None = None
        self.adaptation: AdaptationResult | None = None
        self.hf_trainer: Any = None
        self.train_ds: Any = None
        self.eval_ds: Any = None
        self.throughput: ThroughputCallback | None = None
        self.profiling: ProfilingCallback | None = None

    # ------------------------------------------------------------------ validation
    def validate_config(self) -> CheckReport:
        return CheckReport(title=f"{self.objective} trainer")

    # ------------------------------------------------------------------ model
    def prepare_model(self) -> AdaptationResult:
        c = self.ctx
        self.loaded = load_model(c.cfg, c.resolved, c.adapter, c.bundle.tokenizer, for_training=True)
        self.adaptation = apply_adaptation(self.loaded.model, c.cfg, c.adapter, wrap=self.wrap_peft)
        a = self.adaptation
        c.record.event("model_ready", f"method={a.method} trainable={a.trainable_params} total={a.total_params}")
        return a

    # ------------------------------------------------------------------ args / callbacks
    def build_args_dict(self) -> dict[str, Any]:
        c = self.ctx
        cfg, t, o = c.cfg, c.cfg.training, c.cfg.output
        r = c.resolved
        is_cuda = r.device == "cuda"
        eval_on = t.eval_strategy != "no" and self.eval_ds is not None
        args: dict[str, Any] = {
            "output_dir": str(c.checkpoint_dir),
            "per_device_train_batch_size": t.per_device_train_batch_size,
            "per_device_eval_batch_size": t.per_device_eval_batch_size or t.per_device_train_batch_size,
            "gradient_accumulation_steps": t.gradient_accumulation_steps,
            "num_train_epochs": t.epochs,
            "max_steps": t.max_steps if t.max_steps is not None else -1,
            "learning_rate": t.learning_rate,
            "weight_decay": t.weight_decay,
            "lr_scheduler_type": t.lr_scheduler,
            "max_grad_norm": t.max_grad_norm,
            "optim": t.optimizer,
            "bf16": r.precision == "bf16",
            "fp16": r.precision == "fp16",
            "use_cpu": not is_cuda,
            "gradient_checkpointing": t.gradient_checkpointing,
            "gradient_checkpointing_kwargs": {"use_reentrant": False} if t.gradient_checkpointing else None,
            "eval_strategy": t.eval_strategy if eval_on else "no",
            "eval_steps": t.eval_steps,
            "logging_steps": t.logging_steps,
            "logging_first_step": True,
            "save_strategy": o.save_strategy,
            "save_steps": o.save_steps or 500,
            "save_total_limit": None,  # retention is explicit (CheckpointManager), never implicit
            "save_only_model": not o.save_optimizer_state,
            "save_safetensors": True,
            "seed": cfg.experiment.seed,
            "data_seed": cfg.experiment.seed,
            "full_determinism": t.deterministic,
            "dataloader_num_workers": t.dataloader_num_workers,
            "dataloader_pin_memory": is_cuda,
            "report_to": [],
            "disable_tqdm": not sys.stderr.isatty(),
            "remove_unused_columns": False,
            "group_by_length": t.group_by_length,
            "include_num_input_tokens_seen": True,
            "label_names": ["labels"],
        }
        if t.warmup_steps is not None:
            args["warmup_steps"] = t.warmup_steps
        else:
            args["warmup_ratio"] = t.warmup_ratio
        if eval_on:
            args["metric_for_best_model"] = "eval_loss"
            args["greater_is_better"] = False
            args["load_best_model_at_end"] = bool(t.early_stopping.enabled)
        args.update(c.dist.training_args(cfg))
        return args

    def build_training_args(self, args_cls: type = TrainingArguments, **extra: Any) -> Any:
        args = self.build_args_dict()
        args.update(extra)
        return args_cls(**filter_kwargs(args_cls, args))

    def callbacks(self) -> list[Any]:
        c = self.ctx
        t = c.cfg.training
        cbs: list[Any] = [
            StructuredProgressCallback(),
            StopFlagCallback(c.stop),
            FinalStepCallback(),
            TrackingCallback(c.tracker, c.store, c.record, c.monitor),
            CheckpointCallback(c.manager, c.store, c.record, remote=c.remote),
        ]
        if t.stop_on_nonfinite:
            # fp16 uses dynamic loss scaling: a few inf grad-norms at the start are normal and tolerated
            cbs.insert(1, NaNGuardCallback(tolerate_grad_overflows=30 if c.resolved.precision == "fp16" else 0))
        if t.early_stopping.enabled and self.eval_ds is not None:
            cbs.append(
                EarlyStoppingCallback(
                    early_stopping_patience=t.early_stopping.patience,
                    early_stopping_threshold=t.early_stopping.threshold,
                )
            )
        if c.benchmark:
            self.throughput = ThroughputCallback(warmup_steps=1)
            cbs.append(self.throughput)
            self.profiling = ProfilingCallback(c.monitor, c.run_dir, profile=c.profile)
            cbs.append(self.profiling)
        # user callbacks run first so a stop request they make is honoured in the same step
        return [*c.extra_callbacks, *cbs]

    # ------------------------------------------------------------------ training
    def build_hf_trainer(self) -> Any:  # pragma: no cover - implemented by subclasses
        raise NotImplementedError

    def _ensure_ready(self) -> None:
        if self.loaded is None:
            self.prepare_model()
        if self.train_ds is None:
            self.train_ds, self.eval_ds = self.prepare_dataset()
        if self.hf_trainer is None:
            self.hf_trainer = self.build_hf_trainer()
            # HF's PrinterCallback dumps raw log dicts to stdout; our structured logger replaces it
            # (stdout stays reserved for command output such as --json)
            self.hf_trainer.remove_callback(PrinterCallback)

    def train(self, resume_from: Path | None = None) -> TrainResult:
        self._ensure_ready()
        trainer = self.hf_trainer
        ckpt = str(resume_from) if resume_from is not None else None
        if resume_from is not None and not Path(resume_from).is_dir():
            raise CheckpointNotFoundError(f"checkpoint not found: {resume_from}")
        out = trainer.train(resume_from_checkpoint=ckpt)
        state = trainer.state
        c = self.ctx
        if c.cfg.output.save_strategy == "no" and not c.stop.is_set():
            self.save_checkpoint("final")
        last = c.manager.latest()
        best = c.manager.best()
        return TrainResult(
            global_step=state.global_step,
            train_loss=float(out.training_loss) if getattr(out, "training_loss", None) is not None else None,
            metrics=dict(getattr(out, "metrics", {}) or {}),
            interrupted=c.stop.is_set() and state.global_step < state.max_steps,
            best_checkpoint=best.path if best else None,
            last_checkpoint=last.path if last else None,
        )

    def evaluate(self) -> dict[str, float]:
        self._ensure_ready()
        if self.eval_ds is None:
            raise TrainingError("no evaluation dataset is configured (dataset.validation_path / validation_split)")
        return {k: float(v) for k, v in self.hf_trainer.evaluate().items() if isinstance(v, int | float)}

    def save_checkpoint(self, tag: str = "manual") -> Path:
        """Model-only checkpoint (no optimizer state): suitable for export, not for exact resume."""
        self._ensure_ready()
        step = self.hf_trainer.state.global_step
        path = self.ctx.checkpoint_dir / f"checkpoint-{step}"
        self.hf_trainer.save_model(str(path))
        self.ctx.manager.register(path, step=step, epoch=self.hf_trainer.state.epoch, metrics={})
        self.ctx.record.checkpoint_paths = [x.path for x in self.ctx.manager.list()]
        self.ctx.record.last_checkpoint = str(path)
        self.ctx.store.save(self.ctx.record)
        log.info("checkpoint saved", extra={"path": str(path), "tag": tag})
        return path

    def export(self, kind: str, checkpoint: Path | None = None) -> ArtifactRef:
        c = self.ctx
        am = ArtifactManager(c.run_dir, c.record, c.cfg, c.store, task=model_task(c.adapter))
        ck = checkpoint
        if ck is None:
            info = c.manager.latest()
            if info is None:
                raise CheckpointNotFoundError("no complete checkpoint to export")
            ck = Path(info.path)
        tok = c.bundle.tokenizer
        if kind == "adapter":
            return am.export_adapter(ck, tokenizer=tok)
        if kind == "merged":
            return am.export_merged(ck, tokenizer=tok)
        if kind == "full":
            return am.export_full(ck, tokenizer=tok)
        raise ForgeError(f"unknown export kind '{kind}' (adapter | merged | full)")
