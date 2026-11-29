# ForgeLLM — System Design (Phase 0)

Status: written on 2026-11-29. The project owner instructed that the whole system be built and that the
architecture be improved wherever justified, so the "wait for architecture approval" gate of `requirements.MD`
§22 was *superseded*; the owner has **not reviewed this document**. Deviations from `requirements.MD` are
listed in §9 and justified in `TECHNICAL_DECISIONS.md`. What was actually executed is tracked in
`IMPLEMENTATION_ROADMAP.md` (verification status) - this document describes the design.

## 1. Environment inspected (Phase 0)

| Item | Observed on the development machine | Consequence |
|---|---|---|
| OS | Windows 11 Pro 10.0.26200 | All file I/O uses explicit UTF-8; no `fork`-only code; dataloader workers default to 0; signals tested through a stop flag. |
| Python | 3.11.9 | Matches the `>=3.11` floor. |
| GPU | NVIDIA GeForce RTX 2060, 6 GB, driver 610.88 (Turing, no native BF16) | Dev box is *not* the A100 target. Only CPU tests plus an optional small CUDA smoke test can be run here. |
| RAM / disk | 16 GB / 202 GB free | Tiny local models only; no multi-billion-parameter downloads in tests. |
| Installed ML stack | none (fresh venv created) | Stack pinned in `DEPENDENCY_MATRIX.md`; PyPI Windows `torch` is CPU-only. |
| Repository | empty besides `requirements.MD`, not a git repo | "Git commit" run metadata degrades to `null`. |
| Latest PyPI | transformers 5.x, TRL 1.x, torch 2.15 | Not blindly used: the framework is validated against a pinned set whose APIs were probed (see matrix). |

Nothing about the A100 server (CUDA version, driver, libraries) is assumed: `finetune doctor`
and the preflight subsystem detect it at run time.

## 2. Guiding principles

1. **Layered, one-way dependencies**: `config → (hardware, storage) → (data, tokenization, models) → trainers → core engine → cli/sdk`. Nothing imports "upwards".
2. **Heavy imports are lazy.** `torch`/`transformers`/`peft`/`trl` are imported only inside functions that need them, so `finetune doctor`, config validation and `validate-data` work before any GPU initialisation (enforced by a unit test).
3. **Objective × adaptation are orthogonal.** *Objective* (`sft`, `cpt`, `dpo`, `orpo`, `kto`) decides the loss and dataset schema; *method* (`full`, `lora`, `qlora`) decides which parameters train. Hence there is no `lora/` or `qlora/` trainer package (§9).
4. **Fail early, never silently.** Config → preflight → data validation all complete before the first GPU allocation. Every dropped record or masked example is counted and written to a report.
5. **The run directory is the source of truth.** MLflow is a mirror; a local `run.json` + `metrics.jsonl` always exist, so `resume/evaluate/export/inspect-run` work without a tracking server.
6. **Library reuse over re-implementation.** HF `Trainer` (SFT/CPT), TRL (DPO/ORPO/KTO), PEFT (adapters), Accelerate (multi-GPU), MLflow, fsspec-free minimal storage layer.

## 3. Package layout (`src/forgellm/`)

```
config/        Pydantic schemas (11+ sections), YAML loader (extends, env interpolation, --set overrides), config hash
hardware/      detect.py (system/GPU facts) · profiles.py (auto/a100_80gb/generic_cuda/cpu_test + custom YAML)
               memory.py (memory estimator) · preflight.py (checks → PreflightReport)
storage/       StorageBackend ABC · Local · S3 (boto3, optional) · HDFS (pyarrow, optional) · publish.py (complete-marker uploads)
data/          readers (jsonl/json/csv/parquet/HF/streaming) · formats+validation · dedup · split · fingerprint · quality report · pipeline · cache
tokenization/  loader · chat template adapter · loss masking · packing · collator · stats
models/        capabilities · registry · adapters/ (family adapters, generic fallback, seq2seq tier-2) · loader · quantization · adaptation (PEFT) · inspect
trainers/      Trainer ABC · registry · HF-based SFT/CPT · TRL-based preference (DPO/ORPO/KTO)
callbacks/     progress · metrics→tracker · NaN guard · GPU memory · checkpoint registration · graceful stop
distributed/   DistributedBackend ABC · none · accelerate (deepspeed/fsdp reserved, rejected with a clear message)
evaluation/    loss/perplexity · deterministic generation · benchmarks · base-vs-tuned comparison · leakage check · JSON report
experiments/   RunRecord · RunStore (+ registry locator) · trackers (local, mlflow)
checkpoints/   CheckpointManager (completion markers, best/last, retention policy)
artifacts/     versioned exports (adapter / merged / full) with manifests + sha256, merge, verify
monitoring/    GPU/CPU memory sampler · OOM diagnostics
core/          engine (orchestrator) · run lifecycle · seeding · env snapshot · stop flag
cli/           Typer app (thin layer over the SDK) · exit-code mapping · logging setup
sdk.py         public Python API (load_config, doctor, inspect_model, prepare_data, train, resume, evaluate, export, …)
```

## 4. Module responsibilities and interfaces

| Subsystem | Responsibility | Key interface |
|---|---|---|
| config | Parse + validate the *whole* config before any GPU/model access. Clear, path-qualified errors. Resolved config is printed/saved (no hidden defaults). | `load_config(path, overrides) -> ForgeConfig`; `ForgeConfig.config_hash()` |
| hardware | Detect, profile, estimate, validate. | `detect_system() -> SystemInfo`; `resolve_hardware(cfg, system) -> ResolvedHardware`; `estimate_memory(...) -> MemoryEstimate`; `run_preflight(cfg, ...) -> PreflightReport` |
| storage | Uniform object access without assuming rename semantics. | `StorageBackend.{exists,list,read,write,copy,delete,get_metadata}`; `publish_directory()` writes data first, `_COMPLETE.json` last |
| data | Streaming ingest → validate → normalise → dedup → split → (tokenise) → report. | `DataPipeline(cfg).validate()/prepare() -> PreparedData`; `QualityReport`; `DatasetVersion` |
| tokenization | Template rendering, assistant-only masking, truncation, packing. | `TokenizerBundle`; `SFTEncoder.encode(record) -> EncodedExample`; `DataCollatorForCausalLM` |
| models | Architecture knowledge as data (capabilities) plus code only where a family really differs. | `ModelRegistry.resolve(hf_config) -> (ModelAdapter, CompatibilityReport)`; `ModelLoader.load(...)`; `QuantizationAdapter.build(...)` |
| trainers | One interface per objective; method handled by model preparation. | `Trainer.{validate_config,prepare_model,prepare_dataset,train,evaluate,save_checkpoint,resume,export}` |
| distributed | Keep rank/world-size/launch concerns out of trainers. | `DistributedBackend.{validate,rank,world_size,is_main,device_map}` |
| evaluation | Independent of trainers; operates on (model, tokenizer, dataset). | `EvaluationEngine.evaluate(...) -> EvaluationReport` |
| experiments | Run IDs, metadata, tracking mirrors. | `RunStore.create/load/update`, `Tracker.{start,log_params,log_metrics,log_artifact,end}` |
| checkpoints / artifacts | Durable, verifiable outputs. | `CheckpointManager.{register,latest,best,resumable,apply_retention}`; `ArtifactManager.export(kind)` |
| core.engine | The only place that sequences the lifecycle: run record → preflight → data → model → train → evaluate → export → finalise. | `TrainingEngine.run(cfg, run_id)`, `.resume(run_id)` |

## 5. Run lifecycle & on-disk layout

```
<output.directory>/<run_id>/
  run.json                 RunRecord (config, hardware, versions, dataset fingerprint, status, metrics, paths)
  config.resolved.yaml     fully resolved config (reproducibility)
  environment.json         pip versions, git commit (or null), GPU info
  preflight.json           preflight report
  data/                    quality_report.json, dataset_version.json, rejected.jsonl (prepared shards live in dataset.cache_dir)
  metrics.jsonl            one JSON object per logging step
  checkpoints/checkpoint-N/…  + forgellm_checkpoint.json (completion marker, written last; `resumable` = trainer_state.json present)
  artifacts/<kind>/v<N>/…  + manifest.json
  evaluation_report.json
  failure.json | oom_report.json   (only on failure)
<runs registry>/<run_id>.json   pointer → run dir (registry = --runs-dir | $FORGELLM_RUNS_DIR | ./runs)
```

Run states: `created → running → completed | failed | interrupted`. `interrupted` runs are resumable.
Run IDs: `<experiment>-<UTC yyyymmdd-HHMMSS>-<6 hex>`.

## 6. Data flow

```
source URI ─► reader (stream, chunked) ─► validator/normaliser ─► dedup ─► splitter ─► canonical shards
                                              │ rejects → rejected.jsonl (reason codes, never silent)
canonical ─► SFTEncoder (template → text, char-span masking, offsets→labels, truncation) ─► packer? ─► encoded shards
                                              │ stats → QualityReport (percentiles, truncation, fully-masked counts)
encoded shards ─► datasets (memory-mapped) ─► HF Trainer       preference/kto canonical ─► TRL trainers
```
Deterministic hash splitting guarantees duplicates cannot straddle train/validation; explicit
validation/test files are additionally checked for leakage against train (policy: error|warn|remove_from_train).

## 7. Hardware independence

`HardwareProfile` is data (YAML-overridable): preferred/fallback precision, attention priority list,
VRAM headroom, TF32, loader workers. The core never branches on "A100"; the `a100_80gb` profile just
says *prefer bf16, prefer flash_attention_2→sdpa, 10% headroom*. `auto` selects a profile from the
detected GPU. Explicit user choices that the hardware cannot honour **fail** (never silently downgrade).

## 8. Failure model

| Situation | Behaviour | Exit code |
|---|---|---|
| Invalid config | Path-qualified errors, nothing initialised | 2 |
| Preflight failure (hardware, library, **model-family compatibility checks** such as unsupported method/precision/attention, memory, disk) | Report with remedies, nothing allocated | 3 |
| Data quality gate failed (invalid fraction, leakage, no valid records, over-length/fully-masked under `error` policy) | Reports written first, then error; **never cached as complete**; `validate-data` returns the same verdict | 4 |
| Unknown / unsupported architecture, model config not loadable (`train`, `inspect-model`) | Compatibility report / explicit error | 5 |
| Training failure (NaN/Inf, exception) | `failure.json`, last good checkpoint kept, status `failed` | 6 |
| CUDA OOM | Original error preserved + `oom_report.json` with memory summary and advice | 6 |
| Storage error | Raised with backend/key context | 7 |
| Run/checkpoint not found | Clear message with registry path | 8 |
| SIGINT/SIGTERM | Graceful stop → checkpoint → status `interrupted` | 130 |

## 9. Deviations from `requirements.MD` §17 (all justified in TECHNICAL_DECISIONS.md)

1. Package is `forgellm` (repo name); console scripts `finetune` **and** `forgellm`.
2. `trainers/lora`, `trainers/qlora`, `trainers/full_finetuning` are replaced by **method** handling in `models/adaptation.py`; `trainers/` holds *objectives* (sft, cpt, preference).
3. `data/storage` moved to a top-level `storage/` package (shared by data, checkpoints, artifacts).
4. `experiments/` also contains the tracker backends; a local tracker is always on.
5. YAML configs support `extends:` composition and `--set key=value` overrides (reuses `configs/{hardware,models,…}`).
6. Custom model adapters can be added through the `forgellm.model_adapters` entry-point group.
