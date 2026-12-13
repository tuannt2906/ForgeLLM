# Implementation roadmap, acceptance criteria and verification status

Status legend - **E**: *executed* here (test or real run) - **I**: implemented, **not executed** in this environment (needs the
A100/Linux/real servers) - **P**: planned, not implemented.

Evidence environments: A = Windows/Python 3.11/CPU torch (227 tests passed, 6 skipped); B = same machine + RTX 2060 6 GB with
CUDA torch 2.8.0+cu126 and bitsandbytes 0.49.2 (see `DEPENDENCY_MATRIX.md`). **The A100 target has not been available.**

The original rule "wait for architecture approval" was superseded by the owner's instruction to build the whole system and to improve the
architecture where justified; the design was therefore implemented in one pass, phase by phase, with each phase's acceptance criteria
turned into tests. The owner has not reviewed the design documents themselves.

## Phase 0 - Environment and architecture
Deliverables: the four documents in this directory (+ `EXTENDING.md`). **E** (inspected: OS, Python, GPU via nvidia-smi, disk, RAM, installed libs).
Acceptance: environment facts recorded; interfaces defined; risks listed (below).

## Phase 1 - Core framework  **E**
| Acceptance criterion | Evidence |
|---|---|
| Whole config validated before any GPU/model access; clear path-qualified errors | `tests/unit/test_config.py` (31 cases) |
| The requirements' example YAML loads unchanged | `test_requirements_example_loads_unchanged` |
| `import forgellm`, config, hardware, storage, data, sdk, CLI import none of torch/transformers/peft/trl/datasets/mlflow/boto3/pyarrow | `test_importing_package_and_cli_does_not_import_heavy_libraries` |
| CLI exit codes 0/2/3/4/5/6/8/130 behave as documented, `--json` stdout is clean | `tests/integration/test_resume_equivalence_and_cli.py` |
| Hardware detection never needs a GPU; nvidia-smi formats (old/new drivers) parsed | `tests/hardware` |
| Preflight fails early with remedies (profile, precision, attention, quantization, memory, disk, distributed, sequence length) | `tests/unit/test_hardware.py` |

## Phase 2 - Data engine  **E** (jsonl/json/csv/parquet), **I** (hf://, real S3/HDFS data)
| Criterion | Evidence |
|---|---|
| Never silently discard: every row accounted (`valid+invalid+duplicate+leakage = total`), `rejected.jsonl` with reasons | `test_pipeline_reports_everything_and_never_drops_silently` |
| Duplicates, normalized dedup, null/empty/schema/role/label errors, column mapping | `test_record_processor_reasons`, `test_normalization_and_formats` |
| Deterministic, order-independent hash splits; leakage policies error/warn/remove | `test_hash_split_*`, `test_leakage_policies` |
| Quality report: totals, reasons, token distribution, mean/max/percentiles, estimated size | CLI `validate-data`, `test_pipeline_reports_everything...` |
| Fingerprint stable/sensitive; cache reuse; packing; UTF-8 | `test_cache_reuse_*`, `test_packing_output`, `test_utf8_*` |
| **A failed data gate is never cached and `validate-data` agrees with `train`** (exit 4) | `test_failed_data_gate_is_never_cached_and_validate_agrees`, `test_validate_data_cli_exits_4...` |
| S3 data source materialised once | `test_s3_data_source_is_materialized_locally` (in-memory client) |

## Phase 3 - Model engine  **E** structure, **E** one real model (Qwen3-8B config/tokenizer, Qwen3-0.6B weights)
| Criterion | Evidence |
|---|---|
| Registry, adapters, capabilities, plugins, generic fallback, unknown -> report | `tests/unit/test_model_families.py` |
| LoRA targets verified per family by instantiating tiny configs + forward/backward + LoRA: qwen2, qwen3, llama, mistral, gemma, gemma2, gemma3_text, phi, phi3, falcon, deepseek_v2, deepseek_v3 | `test_family_structure_forward_backward_and_lora`, `test_deepseek_structure`, `test_every_declared_model_type_is_covered...` |
| `min_transformers`, remote-code opt-in, method/precision/quantization compat | `test_compatibility_checks`, `test_min_transformers_is_enforced` |
| **Attention `auto` is resolved over hardware ∩ model family (+ recommendation, e.g. eager for Gemma 2)** | `test_attention_auto_is_resolved_over_hardware_and_model_family` |
| Requested dtype is honoured by the loader (bf16 stays bf16, not silently fp32) | `test_load_model_honours_requested_dtype` |
| Real checkpoint: `inspect-model Qwen/Qwen3-8B` -> 8.19B params, LoRA targets, tokenizer + chat template, estimates (LoRA 26.7 GB, QLoRA 16.1 GB, full 76.5 GB "tight" at seq 4096 / batch 1) | manual run (network; not part of the offline suite) |
| 4-bit NF4 + double quantization + compute dtype on a real GPU | `tests/hardware` (RTX 2060), Qwen3-0.6B real run |
Caveat: structure checks on tiny configs prove module names and a working forward/backward, **not** that a given real checkpoint's tokenizer/template/quantization behave. The model IDs in `configs/models/` other than Qwen3 were never resolved.

## Phase 4 - Training engine  **E** (CPU + one real GPU run)
| Criterion | Evidence |
|---|---|
| SFT+LoRA, QLoRA, full FT, CPT, DPO, ORPO, KTO; packing; streaming dataset | `test_sft_lifecycle`, `test_methods_and_objectives`, `test_streaming_dataset_trains`; QLoRA: `tests/hardware`, real run |
| Checkpoint -> graceful interrupt -> resume; **resumed weights == uninterrupted weights (max|dw|<1e-6)** | `test_resume_is_equivalent_to_uninterrupted_training` |
| Incomplete / model-only checkpoints are never resumed; retention never deletes by default; keep_last+best inside a real run | `test_runtime_components`, `test_retention_policy_inside_a_real_run` |
| Best checkpoint tracking; early stopping with `load_best_model_at_end` | `test_best_checkpoint_tracking_and_early_stopping_with_load_best` |
| NaN/Inf detection (loss fatal; fp16 grad-scale overflows tolerated with a bound) | `test_nan_guard_*` + the real fp16 run that exposed the false positive |
| **CUDA OOM: original error chained, `oom_report.json`, ranked suggestions, run ID reported** | `test_cuda_oom_is_diagnosed_chained_and_attributed` (simulated `torch.OutOfMemoryError`; a *real* OOM was not provoked) |
| Failure recorded (`failure.json`, status `failed`, resumable flag) | `test_failure_is_recorded` |
| GPU memory monitoring | `test_gpu_memory_reporting_tracks_allocations` (RTX 2060) |

## Phase 5 - Experiment and artifact management  **E**, **I** (real object stores)
Run IDs, `run.json` (all requirement §11 fields; `git_commit` degrades to `null` outside a repo), registry locator, local tracker, MLflow tracker
against a real client + local store (`test_mlflow_tracker_real_file_store`), adapter/merged/full export with manifests + sha256 + tokenizer guarantee, merge
verified against the adapter model (|dlogit|<1e-3), artifact versioning, checkpoint/artifact upload with completion markers (in-memory S3 client; **not** a MinIO/AWS server),
`export_on_finish: [adapter, merged]`. The SQLite MLflow default and `hf://` datasets are implemented but **not executed**.

## Phase 6 - Evaluation  **E**
Loss, set-level perplexity (`exp(ΣNLL/Σtokens)`, asserted), deterministic generation, text metrics, qualitative samples, before/after comparison (LoRA: adapter disabled;
full FT: base reloaded), preference accuracy, fingerprinted eval sets, leakage detection, structured JSON report with caveats. `finetune benchmark`: real GPU run measured
384 tok/s and 1.53 GB peak vs. a 3.4 GB estimate (the estimator is conservative: it includes the CUDA context/fragmentation margin that `max_memory_allocated` does not count;
it has been compared with exactly one measurement).

## Phase 7 - Advanced training  **E** (DPO/ORPO/KTO/CPT), **I** (distributed)
Accelerate backend: rank-zero side effects, shared run-id enforcement, DDP arguments (unit-tested with simulated environments). On the Windows dev machine a real 2-process run reached the
process-group initialisation on both ranks and then failed in `gloo` device resolution (host-specific). On **Linux CI** the same test
(`tests/integration/test_distributed_cpu.py`: 2 processes, shared `--run-id`, one run record written by rank 0 only) **passed** ([run](https://github.com/tuannt2906/ForgeLLM/actions/runs/46271688397)).
Real multi-GPU (NCCL) training is **not verified**. DeepSpeed ZeRO / FSDP: **P** (rejected with a message).

## Phase 8 - Production hardening  partially executed
Docs **E**; example configs **E** (all experiment configs validate); lint (ruff) + types (mypy, 92 files) clean **E**; Dockerfiles (CUDA + CPU) built in CI **E**, CUDA image never run on a GPU **I**; failure recovery **E**;
performance/memory profiling = `finetune benchmark` **E** (1 measurement).

## Known risks and limitations
1. **A100 / bf16 / FlashAttention / Ampere / multi-GPU never exercised.** Run `finetune doctor`, `pytest -m gpu tests/hardware`, `finetune train --dry-run`, `finetune benchmark` first.
2. Memory estimator: low confidence by design; one measured data point.
3. Chat-template masking: `template_diff` (strict) -> `content_anchor` fallback -> loud failure. With `content_anchor` role headers are not trained and end-of-turn tokens are; Qwen3's empty `<think>` block of the last turn is part of the (untrained) header in multi-turn data but trained in single-turn data.
4. Packing without FlashAttention-2 uses a block-diagonal mask (equivalence tested on CPU; costs an S x S mask per row; not benchmarked at length).
5. Dedup/leakage hashes are in RAM by default; `dedup_backend: disk` moves the duplicate index to SQLite (the leakage keys of eval splits remain in memory - they are small).
6. Tier 2 (encoder-decoder) trains with SFT (full/LoRA) validated on tiny random T5/BART only; Tier 3 (multimodal) has no trainer (reported as unsupported). DeepSpeed/FSDP are rejected explicitly.
7. Real AWS/MinIO and HDFS services, the CUDA image on a GPU host and the SQLite MLflow default: implemented, not executed. `hf://` (real Hub) and S3 over HTTP (moto server) were executed in 0.3.0.
