"""TrainingEngine: the single place that sequences the run lifecycle.

    run record -> hardware/model/config preflight -> tokenizer -> data -> trainer -> train/resume
    -> evaluate -> export -> finalize (every failure is recorded; OOM keeps its original error)

Subsystems stay independent; the engine only wires them together.
"""

from __future__ import annotations

import gc
import json
import time
import traceback
from pathlib import Path
from typing import Any

from forgellm import __version__
from forgellm.checkpoints.manager import CheckpointManager
from forgellm.checks import CheckReport
from forgellm.config.loader import config_from_dict
from forgellm.config.paths import absolutize_local_paths
from forgellm.config.root import ForgeConfig
from forgellm.core.env import collect_environment, git_info
from forgellm.core.seed import seed_everything
from forgellm.core.stop import StopFlag, graceful_signals
from forgellm.data.pipeline import DataPipeline, PreparedData, load_prepared
from forgellm.distributed.backend import DistributedBackend, build_backend
from forgellm.errors import (
    CheckpointNotFoundError,
    DataError,
    ForgeError,
    ModelCompatibilityError,
    NonFiniteLossError,
    OutOfMemoryDiagnostic,
    PreflightError,
    TrainingError,
)
from forgellm.experiments.records import RunRecord, RunStore, new_run_id, now_iso, validate_run_id
from forgellm.experiments.trackers import CompositeTracker, build_tracker
from forgellm.hardware.detect import SystemInfo, detect_system
from forgellm.hardware.preflight import PreflightResult, run_preflight
from forgellm.hardware.profiles import ResolvedHardware, resolve_hardware
from forgellm.log import attach_run_log, get_logger
from forgellm.models.adapters.base import ModelAdapter
from forgellm.models.inspection import build_dims_from_config, detect_task, load_hf_config
from forgellm.models.loader import model_task
from forgellm.models.registry import ModelRegistry, default_registry
from forgellm.monitoring.gpu import GPUMonitor
from forgellm.monitoring.oom import diagnose_oom, is_oom
from forgellm.storage.factory import locate_prefix
from forgellm.tokenization.adapter import TokenizerAdapter
from forgellm.tokenization.loader import TokenizerBundle
from forgellm.trainers import get_trainer_class
from forgellm.trainers.base import TrainContext, TrainResult
from forgellm.utils.io import write_json, write_yaml

log = get_logger("engine")


class _Session:
    """Everything resolved *before* the trainer is built (also used by evaluate/export)."""

    def __init__(self) -> None:
        self.system: SystemInfo
        self.resolved: ResolvedHardware
        self.adapter: ModelAdapter
        self.preflight: PreflightResult
        self.bundle: TokenizerBundle
        self.prepared: PreparedData
        self.dims: Any = None
        self.model_family: str | None = None


class TrainingEngine:
    def __init__(self, runs_dir: str | Path | None = None, registry: ModelRegistry | None = None) -> None:
        self.runs_dir = runs_dir
        self.registry = registry or default_registry()

    # ================================================================== public API
    def train(
        self,
        cfg: ForgeConfig,
        *,
        run_id: str | None = None,
        stop: StopFlag | None = None,
        kind: str = "train",
        extra_callbacks: list[Any] | None = None,
        profile: bool = False,
    ) -> RunRecord:
        if run_id is not None:
            validate_run_id(run_id)
        cfg = absolutize_local_paths(cfg)  # the stored config must stay valid when resumed from another directory
        dist = build_backend(cfg.distributed)
        store = RunStore(self.runs_dir, read_only=not dist.is_main)
        rid = run_id or new_run_id(cfg.experiment.name)
        run_dir = Path(cfg.output.directory) / rid
        if dist.is_main:
            commit, dirty = git_info()
            record = RunRecord(
                run_id=rid,
                experiment_name=cfg.experiment.name,
                kind=kind,
                config=cfg.to_dict(),
                config_hash=cfg.config_hash(),
                seed=cfg.experiment.seed,
                model_id=cfg.model.name_or_path,
                model_revision=cfg.model.revision,
                git_commit=commit,
                git_dirty=dirty,
                tags=dict(cfg.experiment.tags),
                start_time=now_iso(),
            )
            record.event("created")
            store.create(record, run_dir)
            write_yaml(run_dir / "config.resolved.yaml", cfg.to_dict())
        else:
            run_dir = store.attach(rid, wait_s=120)
            record = store.load(str(run_dir))
        return self._execute(cfg, store, record, run_dir, dist, resume_checkpoint=None, stop=stop or StopFlag(),
                             run_id_provided=run_id is not None, extra_callbacks=extra_callbacks or [], profile=profile)

    def resume(self, run_id: str, *, checkpoint: str | Path | None = None, stop: StopFlag | None = None) -> RunRecord:
        store = RunStore(self.runs_dir)
        run_dir = store.locate(run_id)
        record = store.load(str(run_dir))
        if record.status == "completed":
            raise TrainingError(f"run {record.run_id} already completed; nothing to resume (start a new run with `finetune train`)")
        cfg = config_from_dict(record.config)
        dist = build_backend(cfg.distributed)
        store.read_only = not dist.is_main
        manager = CheckpointManager(run_dir / "checkpoints", cfg.output.retention, config_hash=record.config_hash, run_id=record.run_id)
        if checkpoint is not None:
            ck = Path(checkpoint)
            if not ck.is_dir():
                raise CheckpointNotFoundError(f"checkpoint not found: {ck}")
        else:
            info = manager.resumable()
            if info is None:
                raise CheckpointNotFoundError(
                    f"run {record.run_id} has no complete checkpoint in {run_dir / 'checkpoints'}; "
                    "start over with `finetune train` (incomplete checkpoints are ignored)"
                )
            ck = Path(info.path)
        record.resume_count += 1
        record.event("resume", f"from {ck.name}")
        record.status = "created"
        record.failure = None
        store.save(record)
        return self._execute(cfg, store, record, run_dir, dist, resume_checkpoint=ck, stop=stop or StopFlag(),
                             run_id_provided=True, extra_callbacks=[], profile=False)

    def reproduce(self, run_id: str, *, new_run_id: str | None = None, tolerance: float = 1e-3) -> dict[str, Any]:
        """Re-run a recorded experiment from its stored configuration and compare inputs and results.

        "Reproduced" means: the configuration (ignoring tags), dataset fingerprint, tokenizer fingerprint and library
        versions are identical AND the final train/eval losses agree within ``tolerance`` (relative). Differences in
        any input are reported (they explain a mismatch); GPU kernels may need a looser tolerance than CPU.
        """
        from forgellm.utils.hashing import sha256_obj

        _store, original, _run_dir, cfg = self._reopen(run_id)
        if original.status != "completed":
            raise TrainingError(f"run {original.run_id} is '{original.status}': only completed runs can be reproduced")
        cfg2 = cfg.model_copy(deep=True)
        cfg2.experiment.tags = {**cfg.experiment.tags, "reproduces": original.run_id}
        new = self.train(cfg2, run_id=new_run_id)

        def core_hash(c: ForgeConfig) -> str:
            d = c.to_dict()
            d["experiment"]["tags"] = {}
            return sha256_obj(d)

        inputs = {
            "config": core_hash(cfg) == core_hash(config_from_dict(new.config)),
            "dataset_fingerprint": original.dataset_fingerprint == new.dataset_fingerprint,
            "tokenizer_fingerprint": original.tokenizer_fingerprint == new.tokenizer_fingerprint,
            "seed": original.seed == new.seed,
            "software_versions": original.software_versions == new.software_versions,
            "hardware": (original.resolved_hardware.get("device"), original.resolved_hardware.get("precision"), original.resolved_hardware.get("attention"))
            == (new.resolved_hardware.get("device"), new.resolved_hardware.get("precision"), new.resolved_hardware.get("attention"))
            and [g.get("name") for g in original.gpu_info] == [g.get("name") for g in new.gpu_info],
        }
        diffs = {
            k: {"original": original.software_versions.get(k), "new": new.software_versions.get(k)}
            for k in sorted(set(original.software_versions) | set(new.software_versions))
            if original.software_versions.get(k) != new.software_versions.get(k)
        }
        metrics: dict[str, dict[str, float | bool | None]] = {}
        for name in ("train_loss", "eval_loss", "best_eval_loss"):
            a, b = getattr(original, name), getattr(new, name)
            ok = a is not None and b is not None and abs(a - b) <= tolerance * max(abs(a), 1e-12)
            metrics[name] = {"original": a, "new": b, "within_tolerance": bool(ok) if (a is not None and b is not None) else None}
        compared = [m["within_tolerance"] for m in metrics.values() if m["within_tolerance"] is not None]
        reproduced = bool(compared) and all(compared) and all(inputs.values()) and new.global_step == original.global_step
        return {
            "original_run_id": original.run_id,
            "new_run_id": new.run_id,
            "reproduced": reproduced,
            "tolerance": tolerance,
            "inputs_identical": inputs,
            "software_differences": diffs,
            "metrics": metrics,
            "steps": {"original": original.global_step, "new": new.global_step},
        }

    def benchmark(self, cfg: ForgeConfig, *, steps: int = 10, run_id: str | None = None, profile: bool = False) -> dict[str, Any]:
        """Short real run measuring throughput and peak memory (no eval/checkpoints/export)."""
        bcfg = cfg.model_copy(deep=True)
        bcfg.training.max_steps = steps
        bcfg.training.eval_strategy = "no"
        bcfg.training.early_stopping.enabled = False
        bcfg.dataset.streaming = False
        bcfg.output.save_strategy = "no"
        bcfg.output.export_on_finish = []
        bcfg.evaluation.enabled = False
        bcfg.tracking.backend = "none"
        bcfg.output.directory = str(Path(cfg.output.directory) / "_benchmarks")
        bcfg.experiment.name = f"bench-{cfg.experiment.name}"
        rec = self.train(bcfg, run_id=run_id, kind="benchmark", profile=profile)
        path = Path(rec.run_dir) / "benchmark_report.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"run_id": rec.run_id, "status": rec.status}

    def preflight_only(self, cfg: ForgeConfig, *, run_id_provided: bool = False) -> tuple[PreflightResult, CheckReport]:
        """Config + hardware + model compatibility checks without creating a run or touching the GPU.

        Returns the preflight result and the tokenizer/data-independent model checks (already merged in).
        """
        dist = build_backend(cfg.distributed)
        s = _Session()
        s.system = detect_system(probe_torch=True, disk_path=cfg.output.directory)
        compat = self._resolve_model(cfg, s)
        compat.extend(dist.validate(cfg, run_id_provided))
        pf = run_preflight(
            cfg, system=s.system, dims=s.dims, model_checks=compat,
            adapter_attn_support=list(s.adapter.capabilities.attn_implementations),
            adapter_recommended_attention=s.adapter.capabilities.recommended_attention,
            model_is_remote=not Path(cfg.model.name_or_path).exists(),
        )
        return pf, pf.report

    # ================================================================== session building
    def _resolve_model(self, cfg: ForgeConfig, session: _Session) -> CheckReport:
        hf_config = load_hf_config(
            cfg.model.name_or_path, revision=cfg.model.revision, trust_remote_code=cfg.model.trust_remote_code,
            local_files_only=cfg.model.local_files_only, cache_dir=cfg.model.cache_dir,
        )
        mt = getattr(hf_config, "model_type", "") or ""
        archs = list(getattr(hf_config, "architectures", None) or [])
        res = self.registry.resolve(mt, archs, forced=cfg.model.adapter)
        if res.adapter is None:
            raise ModelCompatibilityError(
                f"{res.reason}. Registered families: {[a.family for a in self.registry.adapters()]}. "
                "Register an adapter via the 'forgellm.model_adapters' entry-point group."
            )
        session.adapter = res.adapter
        session.model_family = res.adapter.family
        dims, _targets, notes = build_dims_from_config(hf_config, res.adapter, trust_remote_code=cfg.model.trust_remote_code)
        session.dims = dims
        pre = resolve_hardware(cfg.hardware, session.system, CheckReport())
        compat = res.adapter.check_compatibility(cfg, precision=pre.precision)
        for n in notes:
            compat.add("model.structure", "warn", n)
        return compat

    def _build_session(self, cfg: ForgeConfig, record: RunRecord, run_dir: Path, store: RunStore, dist: DistributedBackend,
                       run_id_provided: bool, *, wait_for_data: bool) -> _Session:
        s = _Session()
        s.system = detect_system(probe_torch=True, disk_path=run_dir)
        compat = self._resolve_model(cfg, s)
        compat.extend(dist.validate(cfg, run_id_provided))
        model_is_remote = not Path(cfg.model.name_or_path).exists()
        s.preflight = run_preflight(
            cfg, system=s.system, dims=s.dims, model_checks=compat,
            adapter_attn_support=list(s.adapter.capabilities.attn_implementations),
            adapter_recommended_attention=s.adapter.capabilities.recommended_attention, model_is_remote=model_is_remote,
        )
        s.resolved = s.preflight.resolved  # type: ignore[assignment]
        if dist.is_main:
            write_json(run_dir / "preflight.json", {
                "report": s.preflight.report.model_dump(), "memory": s.preflight.memory.model_dump() if s.preflight.memory else None,
                "notes": s.preflight.notes,
            })
        for w in s.preflight.report.warnings:
            log.warning("preflight warning", extra={"check": w.id, "detail": w.message})
        s.preflight.report.raise_if_failed(PreflightError)
        log.info("preflight passed", extra={"summary": s.preflight.report.summary()})

        # ---- tokenizer
        tok_adapter = TokenizerAdapter(cfg.tokenizer, cfg.model, s.adapter)
        s.bundle = tok_adapter.load()
        tok_adapter.validate(s.bundle).raise_if_failed(PreflightError)

        # ---- data
        pipe = DataPipeline(cfg, bundle=s.bundle, task=model_task(s.adapter))
        if wait_for_data:  # non-main rank: rank 0 prepares the shared cache
            target = pipe.expected_dir()
            deadline = time.monotonic() + 3600
            while not (target / "_COMPLETE").exists():
                if time.monotonic() > deadline:
                    raise DataError(f"timed out waiting for rank 0 to prepare the dataset at {target}")
                time.sleep(1.0)
            s.prepared = load_prepared(target)
        else:
            s.prepared = pipe.run(mode="prepare")
        if record.dataset_fingerprint and record.dataset_fingerprint != s.prepared.fingerprint:
            raise DataError(
                f"dataset changed since the original run (fingerprint {record.dataset_fingerprint[:12]} -> "
                f"{s.prepared.fingerprint[:12]}); refusing to resume on different data"
            )
        return s

    # ================================================================== execution
    def _execute(self, cfg: ForgeConfig, store: RunStore, record: RunRecord, run_dir: Path, dist: DistributedBackend, *,
                 resume_checkpoint: Path | None, stop: StopFlag, run_id_provided: bool, extra_callbacks: list[Any],
                 profile: bool = False) -> RunRecord:
        handler = attach_run_log(run_dir / "run.log.jsonl") if dist.is_main else None
        t0 = time.monotonic()
        prior_duration = record.duration_s or 0.0
        tracker: CompositeTracker | None = None
        estimate = None
        trainer: Any = None
        try:
            record.status = "running"
            record.event("started" if resume_checkpoint is None else "resumed")
            store.save(record)
            log.info("run started", extra={"run_id": record.run_id, "run_dir": str(run_dir), "registry": str(store.registry)})

            session = self._build_session(cfg, record, run_dir, store, dist, run_id_provided, wait_for_data=not dist.is_main)
            estimate = session.preflight.memory
            self._fill_record(record, cfg, session, run_dir, store, dist)

            seed_info = seed_everything(cfg.experiment.seed, deterministic=cfg.training.deterministic, tf32=session.resolved.tf32)
            record.event("seeded", json.dumps(seed_info))
            self._bind_device(session.resolved, dist)

            manager = CheckpointManager(run_dir / "checkpoints", cfg.output.retention, config_hash=record.config_hash, run_id=record.run_id)
            tracker = build_tracker(cfg, run_dir)
            if dist.is_main:
                record.tracking = tracker.start_run(record.run_id, cfg.experiment.name, cfg.to_dict(),
                                                    {**record.tags, "forgellm.version": __version__, "model": cfg.model.name_or_path})
                store.save(record)
            remote = self._remote(cfg, record.run_id)
            ctx = TrainContext(
                cfg=cfg, store=store, record=record, run_dir=run_dir, resolved=session.resolved, adapter=session.adapter,
                bundle=session.bundle, prepared=session.prepared, tracker=tracker, manager=manager, stop=stop, dist=dist,
                monitor=GPUMonitor(
                    session.resolved.gpus[0].index if session.resolved.gpus else None,
                    enabled=session.resolved.device == "cuda",
                ),
                estimate=estimate, remote=remote, benchmark=record.kind == "benchmark", profile=profile, extra_callbacks=extra_callbacks,
            )
            trainer = get_trainer_class(cfg.training.objective, model_task(session.adapter))(ctx)
            trep = trainer.validate_config()
            for w in trep.warnings:
                log.warning("trainer warning", extra={"check": w.id, "detail": w.message})
            trep.raise_if_failed(PreflightError)

            with graceful_signals(stop):
                ctx.monitor.reset_peak()
                result: TrainResult = trainer.train(resume_from=resume_checkpoint)
            peak = ctx.monitor.peak_gb()
            throughput = trainer.throughput.summary() if getattr(trainer, "throughput", None) else None

            record.global_step = result.global_step
            record.train_loss = result.train_loss if result.train_loss is not None else record.train_loss
            record.last_checkpoint = result.last_checkpoint or record.last_checkpoint
            record.best_checkpoint = result.best_checkpoint or record.best_checkpoint
            if result.interrupted:
                record.status = "interrupted"
                record.event("interrupted", stop.reason or "")
                log.warning("run interrupted; resume with: finetune resume --run-id %s", record.run_id)
                self._finish(record, store, tracker, t0, prior_duration, dist)
                return record

            if record.kind == "benchmark" and dist.is_main:
                self._write_benchmark(record, run_dir, cfg, session, estimate, peak, throughput, result, getattr(trainer, "profiling", None))
            del trainer  # release model/optimizer memory before evaluation reloads the checkpoint
            self._free_memory()

            # post-training stages touch shared files: rank 0 only (other ranks are done after train())
            if dist.is_main:
                if record.kind == "train" and cfg.evaluation.enabled:
                    self._post_train_eval(cfg, store, record, run_dir, session, manager, tracker)
                if record.kind == "train" and cfg.output.export_on_finish:
                    self._post_train_export(cfg, store, record, run_dir, session, manager)

            record.status = "completed"
            record.event("completed")
            self._finish(record, store, tracker, t0, prior_duration, dist)
            log.info("run completed", extra={"run_id": record.run_id, "steps": record.global_step, "duration_s": record.duration_s})
            return record

        except KeyboardInterrupt:
            record.status = "interrupted"
            record.event("interrupted", "second interrupt")
            self._finish(record, store, tracker, t0, prior_duration, dist)
            raise
        except BaseException as exc:
            exc.forge_run_id = record.run_id  # type: ignore[attr-defined]  # lets the CLI report the run ID
            self._fail(exc, cfg, record, store, run_dir, estimate, tracker, t0, prior_duration, dist)
            if is_oom(exc):
                oom = OutOfMemoryDiagnostic(
                    f"CUDA out of memory: {exc}\nDiagnostics: {run_dir / 'oom_report.json'}\n"
                    "Suggestions: " + "; ".join(diagnose_oom(exc, cfg, estimate)["suggestions"][:4]),
                )
                oom.forge_run_id = record.run_id  # type: ignore[attr-defined]
                raise oom from exc
            raise
        finally:
            if handler is not None:
                import logging

                logging.getLogger("forgellm").removeHandler(handler)
                handler.close()

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _bind_device(resolved: ResolvedHardware, dist: DistributedBackend) -> None:
        """Make the GPU chosen by hardware.gpu_ids / num_gpus / gpu_selection the *current* device.

        Without this, HF/accelerate would silently train on cuda:0 whatever was configured. Multi-process launches
        are left to Accelerate (rank == local device); use CUDA_VISIBLE_DEVICES to pick GPUs there.
        """
        if resolved.device != "cuda" or not resolved.gpus or dist.is_distributed:
            return
        import torch

        torch.cuda.set_device(resolved.gpus[0].index)
        log.info("training device selected", extra={"cuda_device": resolved.gpus[0].index, "gpu_name": resolved.gpus[0].name})

    def _remote(self, cfg: ForgeConfig, run_id: str) -> Any:
        """(backend, prefix) for checkpoint uploads; always namespaced by run id so runs never collide."""
        if cfg.storage.artifact_uri and cfg.storage.upload_checkpoints:
            loc = locate_prefix(cfg.storage.artifact_uri, cfg.storage)
            return loc.backend, f"{loc.key}/{run_id}".strip("/")
        return None

    def _fill_record(self, record: RunRecord, cfg: ForgeConfig, s: _Session, run_dir: Path, store: RunStore, dist: DistributedBackend) -> None:
        record.model_family = s.model_family
        record.tokenizer_fingerprint = s.bundle.fingerprint
        record.dataset_fingerprint = s.prepared.fingerprint
        record.dataset_version = s.prepared.version.version
        record.hardware_profile = s.resolved.profile.name
        record.resolved_hardware = {
            "device": s.resolved.device, "precision": s.resolved.precision, "attention": s.resolved.attention,
            "tf32": s.resolved.tf32, "notes": s.resolved.selection_notes,
        }
        record.gpu_info = [g.model_dump() for g in s.resolved.gpus]
        record.software_versions = {**s.system.libraries, "python": s.system.python_version}
        if dist.is_main:
            env = collect_environment(s.system)
            write_json(run_dir / "environment.json", env)
            data_dir = run_dir / "data"
            data_dir.mkdir(exist_ok=True)
            src = Path(s.prepared.directory)
            for name in ("quality_report.json", "dataset_version.json"):
                if (src / name).exists():
                    (data_dir / name).write_bytes((src / name).read_bytes())
            record.data_report = str(data_dir / "quality_report.json")
        store.save(record)

    def _free_memory(self) -> None:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def _finish(self, record: RunRecord, store: RunStore, tracker: CompositeTracker | None, t0: float, prior: float, dist: DistributedBackend) -> None:
        record.end_time = now_iso()
        record.duration_s = round(prior + (time.monotonic() - t0), 3)
        store.save(record)
        if tracker is not None and dist.is_main:
            try:
                tracker.end_run(record.status)
            except Exception as exc:
                log.warning("tracker end_run failed", extra={"error": str(exc)})

    def _fail(self, exc: BaseException, cfg: ForgeConfig, record: RunRecord, store: RunStore, run_dir: Path, estimate: Any,
              tracker: CompositeTracker | None, t0: float, prior: float, dist: DistributedBackend) -> None:
        tb = traceback.format_exc()
        failure: dict[str, Any] = {
            "type": type(exc).__name__, "message": str(exc), "step": record.global_step, "traceback": tb,
            "last_checkpoint": record.last_checkpoint, "resumable": record.last_checkpoint is not None,
        }
        if isinstance(exc, NonFiniteLossError):
            failure["kind"] = "non_finite_loss"
        if is_oom(exc):
            failure["kind"] = "cuda_oom"
            if dist.is_main:
                write_json(run_dir / "oom_report.json", diagnose_oom(exc, cfg, estimate))
        record.status = "failed"
        record.failure = failure
        record.event("failed", f"{type(exc).__name__}: {str(exc)[:200]}")
        if dist.is_main:
            write_json(run_dir / "failure.json", failure)
        log.error("run failed", extra={"run_id": record.run_id, "error_type": type(exc).__name__, "resumable": failure["resumable"]})
        self._finish(record, store, tracker, t0, prior, dist)

    def _write_benchmark(self, record: RunRecord, run_dir: Path, cfg: ForgeConfig, s: _Session, estimate: Any,
                         peak_gb: float | None, throughput: dict[str, float] | None, result: TrainResult,
                         profiling: Any = None) -> None:
        tokens_per_step = cfg.training.per_device_train_batch_size * cfg.training.gradient_accumulation_steps * cfg.dataset.max_seq_length
        rep = {
            "run_id": record.run_id,
            "steps": result.global_step,
            "throughput": throughput,
            "peak_gpu_memory_gb": peak_gb,
            "estimated_total_gb": round(estimate.total / 2**30, 3) if estimate else None,
            "estimate_vs_measured": (round(peak_gb / (estimate.total / 2**30), 3) if (peak_gb and estimate) else None),
            "device": s.resolved.device,
            "precision": s.resolved.precision,
            "attention": s.resolved.attention,
            "per_device_batch": cfg.training.per_device_train_batch_size,
            "grad_accum": cfg.training.gradient_accumulation_steps,
            "max_seq_length": cfg.dataset.max_seq_length,
            "max_tokens_per_step_upper_bound": tokens_per_step,
            "memory_timeline": profiling.memory_timeline if profiling else [],
            "profile": ({"trace": profiling.trace_path, "top_ops": profiling.top_ops} if profiling and profiling.profile else None),
            "note": "tokens_per_second counts padded input tokens seen by the trainer; peak memory is torch.cuda.max_memory_allocated (None on CPU).",
        }
        write_json(run_dir / "benchmark_report.json", rep)

    # ------------------------------------------------------------------ evaluation / export stages
    def _pick_checkpoint(self, manager: CheckpointManager, which: str = "auto") -> Path | None:
        best, last = manager.best(), manager.latest()
        if which == "best":
            c = best or last
        elif which == "last":
            c = last
        else:  # auto: best if tracked, otherwise last
            c = best or last
        return Path(c.path) if c else None

    def _post_train_eval(self, cfg: ForgeConfig, store: RunStore, record: RunRecord, run_dir: Path, s: _Session,
                         manager: CheckpointManager, tracker: CompositeTracker | None) -> None:
        ck = self._pick_checkpoint(manager)
        if ck is None:
            log.warning("evaluation skipped: no checkpoint was saved (output.save_strategy: no)")
            return
        rep = self._evaluate_checkpoint(cfg, store, record, run_dir, s, ck)
        if tracker is not None and rep is not None:
            flat = {f"final/{n}_{k}": v for n, r in rep.tuned.items() for k, v in (("loss", r.loss), ("ppl", r.perplexity)) if v is not None}
            tracker.log_metrics(flat, step=record.global_step)
            tracker.log_artifact(run_dir / "evaluation_report.json")

    def _evaluate_checkpoint(self, cfg: ForgeConfig, store: RunStore, record: RunRecord, run_dir: Path, s: _Session, ck: Path,
                             *, compare: bool | None = None, extra_sets: Any = None) -> Any:
        from forgellm.evaluation.engine import EvaluationEngine
        from forgellm.evaluation.loading import device_for, load_base_model, load_tuned_model
        from forgellm.evaluation.sets import build_eval_sets

        sets = build_eval_sets(cfg, s.prepared)
        if extra_sets:
            sets.extend(extra_sets)
        if not sets and not cfg.evaluation.generation_prompts:
            log.info("evaluation skipped: no validation/test data configured")
            return None
        model = load_tuned_model(cfg, s.resolved, s.adapter, s.bundle.tokenizer, ck)
        eng = EvaluationEngine(cfg if compare is None else _with_compare(cfg, compare), s.bundle, device_for(s.resolved), task=model_task(s.adapter))
        report = eng.run(
            model, sets,
            base_provider=lambda: load_base_model(cfg, s.resolved, s.adapter, s.bundle.tokenizer),
            run_id=record.run_id, checkpoint=str(ck), train_dataset_fingerprint=s.prepared.fingerprint,
        )
        stamp = time.strftime("%Y%m%d-%H%M%S")
        data = report.model_dump(mode="json")
        write_json(run_dir / "evaluation_report.json", data)
        write_json(run_dir / f"evaluation_report-{stamp}.json", data)
        record.evaluation_report = str(run_dir / "evaluation_report.json")
        for name, r in report.tuned.items():
            record.eval_metrics[f"{name}/loss"] = r.loss
            record.eval_metrics[f"{name}/perplexity"] = r.perplexity
            for k, v in r.text_metrics.items():
                record.eval_metrics[f"{name}/{k}"] = v
        store.save(record)
        del model
        self._free_memory()
        return report

    def _post_train_export(self, cfg: ForgeConfig, store: RunStore, record: RunRecord, run_dir: Path, s: _Session, manager: CheckpointManager) -> None:
        from forgellm.artifacts.manager import ArtifactManager

        ck = self._pick_checkpoint(manager)
        if ck is None:
            log.warning("export skipped: no checkpoint was saved")
            return
        am = ArtifactManager(run_dir, record, cfg, store, task=model_task(s.adapter))
        for kind in cfg.output.export_on_finish:
            ref = self._export_kind(am, kind, ck, s.bundle.tokenizer)
            self._publish_artifact(cfg, record, ref.path, kind, ref.version)

    @staticmethod
    def _export_kind(am: Any, kind: str, ck: Path, tokenizer: Any) -> Any:
        if kind == "adapter":
            return am.export_adapter(ck, tokenizer=tokenizer)
        if kind == "merged":
            return am.export_merged(ck, tokenizer=tokenizer)
        if kind == "full":
            return am.export_full(ck, tokenizer=tokenizer)
        raise ForgeError(f"unknown export kind '{kind}'")

    def _publish_artifact(self, cfg: ForgeConfig, record: RunRecord, path: str, kind: str, version: int) -> None:
        if not (cfg.storage.artifact_uri and cfg.storage.upload_artifacts):
            return
        from forgellm.storage.publish import publish_directory

        loc = locate_prefix(cfg.storage.artifact_uri, cfg.storage)
        prefix = f"{loc.key}/{record.run_id}/artifacts/{kind}/v{version}".strip("/")
        publish_directory(loc.backend, path, prefix, metadata={"run_id": record.run_id, "kind": kind, "version": version}, overwrite=False)
        record.remote_uri = f"{cfg.storage.artifact_uri.rstrip('/')}/{record.run_id}"
        record.event("published", f"{kind} v{version} -> {prefix}")

    # ================================================================== operations on finished runs
    def _reopen(self, run_id: str) -> tuple[RunStore, RunRecord, Path, ForgeConfig]:
        store = RunStore(self.runs_dir)
        run_dir = store.locate(run_id)
        record = store.load(str(run_dir))
        return store, record, run_dir, config_from_dict(record.config)

    def evaluate(self, run_id: str, *, which: str = "auto", checkpoint: str | Path | None = None,
                 extra_datasets: list[tuple[str, str]] | None = None, compare_with_base: bool | None = None,
                 extra_format: str | None = None) -> Any:
        """Evaluate a finished/interrupted run's checkpoint (best, last or explicit)."""
        from forgellm.config.runtime import EvalDatasetConfig
        from forgellm.evaluation.sets import _external_set

        store, record, run_dir, cfg = self._reopen(run_id)
        manager = CheckpointManager(run_dir / "checkpoints", cfg.output.retention, config_hash=record.config_hash, run_id=record.run_id)
        ck = Path(checkpoint) if checkpoint else self._pick_checkpoint(manager, which)
        if ck is None or not ck.is_dir():
            raise CheckpointNotFoundError(f"run {record.run_id} has no checkpoint to evaluate")
        s = self._build_light_session(cfg, record, run_dir, store)
        extra = []
        train_hashes = s.prepared.hashes("train")
        for name, path in extra_datasets or []:
            extra.append(_external_set(cfg, EvalDatasetConfig(name=name, path=path, format=extra_format), train_hashes, cfg.evaluation.max_eval_samples))
        report = self._evaluate_checkpoint(cfg, store, record, run_dir, s, ck, compare=compare_with_base, extra_sets=extra)
        if report is None:
            raise TrainingError("nothing to evaluate: configure dataset.validation_path/test data, evaluation.datasets or --eval-data")
        return report

    def export(self, run_id: str, kind: str, *, which: str = "auto", checkpoint: str | Path | None = None) -> Any:
        from forgellm.artifacts.manager import ArtifactManager

        store, record, run_dir, cfg = self._reopen(run_id)
        manager = CheckpointManager(run_dir / "checkpoints", cfg.output.retention, config_hash=record.config_hash, run_id=record.run_id)
        ck = Path(checkpoint) if checkpoint else self._pick_checkpoint(manager, which)
        if ck is None or not ck.is_dir():
            raise CheckpointNotFoundError(f"run {record.run_id} has no checkpoint to export")
        am = ArtifactManager(run_dir, record, cfg, store, task=detect_task(cfg.model, self.registry))
        ref = self._export_kind(am, kind, ck, None)
        self._publish_artifact(cfg, record, ref.path, kind, ref.version)
        store.save(record)
        return ref

    @staticmethod
    def _config_from_artifact(path: Path) -> tuple[ForgeConfig, ForgeConfig, Path]:
        """(config used to load the weights, original training config, weights dir) for an exported artifact."""
        import yaml

        from forgellm.errors import ConfigError

        cfg_file, meta_file = path / "training_config.yaml", path / "model_metadata.json"
        if not (path.is_dir() and cfg_file.exists() and meta_file.exists()):
            raise ConfigError(f"{path} is not an artifact exported by `finetune export` (needs training_config.yaml and model_metadata.json)")
        original = config_from_dict(yaml.safe_load(cfg_file.read_text(encoding="utf-8")))
        kind = json.loads(meta_file.read_text(encoding="utf-8")).get("artifact_kind")
        load_cfg = original
        if kind in {"merged", "full"}:  # the directory *is* a full model: load it as such (never re-quantized)
            load_cfg = original.model_copy(update={
                "training": original.training.model_copy(update={"method": "full"}),
                "quantization": original.quantization.model_copy(update={"enabled": False}),
                # resolve everything from the artifact itself: it must work offline and without the base model
                "model": original.model.model_copy(update={"name_or_path": str(path), "revision": None, "local_files_only": True}),
            })
        if (path / "tokenizer_config.json").exists():  # the artifact's own tokenizer is authoritative
            load_cfg = load_cfg.model_copy(update={"tokenizer": load_cfg.tokenizer.model_copy(update={"name_or_path": str(path)})})
        return load_cfg, original, path

    def generate(
        self,
        prompts: list[str],
        *,
        run_id: str | None = None,
        artifact: str | Path | None = None,
        system: str | None = None,
        which: str = "auto",
        checkpoint: str | Path | None = None,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        compare_base: bool = False,
    ) -> list[dict[str, Any]]:
        """Generate with a run's checkpoint or an exported artifact (no dataset needed); optionally also with the base model."""
        from forgellm.config.runtime import GenerationConfig
        from forgellm.errors import ConfigError
        from forgellm.evaluation.engine import EvaluationEngine
        from forgellm.evaluation.loading import device_for, load_base_model, load_tuned_model

        if (run_id is None) == (artifact is None):
            raise ConfigError("give exactly one of --run-id or --artifact")
        if not prompts:
            raise ConfigError("no prompt given (use --prompt or --prompt-file)")
        if run_id is not None:
            _store, record, run_dir, cfg = self._reopen(run_id)
            original = cfg
            manager = CheckpointManager(run_dir / "checkpoints", cfg.output.retention, config_hash=record.config_hash, run_id=record.run_id)
            ck = Path(checkpoint) if checkpoint else self._pick_checkpoint(manager, which)
            if ck is None or not ck.is_dir():
                raise CheckpointNotFoundError(f"run {record.run_id} has no checkpoint to generate with")
        else:
            assert artifact is not None
            cfg, original, ck = self._config_from_artifact(Path(artifact))

        s = _Session()
        s.system = detect_system(probe_torch=True)
        self._resolve_model(cfg, s)
        rep = CheckReport(title="hardware")
        s.resolved = resolve_hardware(
            cfg.hardware, s.system, rep,
            model_attention=list(s.adapter.capabilities.attn_implementations),
            recommended_attention=s.adapter.capabilities.recommended_attention,
        )
        rep.raise_if_failed(PreflightError)
        s.bundle = TokenizerAdapter(cfg.tokenizer, cfg.model, s.adapter).load()
        tok = s.bundle.tokenizer
        model = load_tuned_model(cfg, s.resolved, s.adapter, tok, ck)
        eng = EvaluationEngine(cfg, s.bundle, device_for(s.resolved), task=model_task(s.adapter))
        eng.gen = GenerationConfig(
            max_new_tokens=max_new_tokens, do_sample=temperature > 0, temperature=temperature if temperature > 0 else 1.0,
            seed=cfg.evaluation.generation.seed,
        )

        def render(prompt: str) -> str:
            if eng.seq2seq or not s.bundle.has_chat_template:  # encoder-decoder models take the raw source text
                return prompt
            msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
            return str(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

        results: list[dict[str, Any]] = []
        try:
            for p in prompts:
                results.append({"prompt": p, "generation": eng.generate(model, render(p))})
            if compare_base:
                if hasattr(model, "disable_adapter"):
                    with model.disable_adapter():
                        for r in results:
                            r["base_generation"] = eng.generate(model, render(r["prompt"]))
                else:
                    base = load_base_model(original, s.resolved, s.adapter, tok)
                    try:
                        for r in results:
                            r["base_generation"] = eng.generate(base, render(r["prompt"]))
                    finally:
                        del base
        finally:
            del model
            self._free_memory()
        return results

    def _build_light_session(self, cfg: ForgeConfig, record: RunRecord, run_dir: Path, store: RunStore) -> _Session:
        """Session for evaluation of an existing run: no preflight failure on memory, data from cache."""
        s = _Session()
        s.system = detect_system(probe_torch=True, disk_path=run_dir)
        self._resolve_model(cfg, s)
        rep = CheckReport(title="hardware")
        s.resolved = resolve_hardware(
            cfg.hardware, s.system, rep,
            model_attention=list(s.adapter.capabilities.attn_implementations),
            recommended_attention=s.adapter.capabilities.recommended_attention,
        )
        rep.raise_if_failed(PreflightError)
        s.bundle = TokenizerAdapter(cfg.tokenizer, cfg.model, s.adapter).load()
        s.prepared = DataPipeline(cfg, bundle=s.bundle, task=model_task(s.adapter)).run(mode="prepare")
        if record.dataset_fingerprint and record.dataset_fingerprint != s.prepared.fingerprint:
            raise DataError("dataset content changed since this run was trained; evaluation would not be comparable")
        return s


def _with_compare(cfg: ForgeConfig, compare: bool) -> ForgeConfig:
    c = cfg.model_copy(deep=True)
    c.evaluation.compare_with_base = compare
    return c
