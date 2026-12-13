# Verification report (v0.3.0, 2026-12-13)

What was actually run, with the numbers, and what was *not*. Companion to `docs/architecture/IMPLEMENTATION_ROADMAP.md`
(per-criterion status) and `DEPENDENCY_MATRIX.md` (versions). Nothing below is extrapolated: items not listed under
"Executed" were not executed.

## 1. Environment

| | |
|---|---|
| Machine | Windows 11 Pro, Intel i5-12600K (10c/16t), 16 GB RAM, NVIDIA GeForce RTX 2060 6 GB (Turing, cc 7.5, no native bf16), driver 610.88 |
| Environment A (CPU) | Python 3.11.9, torch 2.8.0 (CPU), transformers 4.57.6, TRL 0.24.0, PEFT 0.17.1, Accelerate 1.10.1, datasets 4.8.5, MLflow-skinny 3.18.0 |
| Environment B (GPU) | same libraries with torch 2.8.0+cu126 and bitsandbytes 0.49.2 (created for the GPU runs, deleted afterwards; recreated and deleted again for 0.3.0) |
| **Not available** | NVIDIA A100, Ampere/Hopper GPUs, multi-GPU, FlashAttention, a real AWS/MinIO/HDFS service, a running Docker daemon (images are built in CI) |

## 2. Automated test-suite (Environment A, final run)

**227 passed, 6 skipped, 0 failed** (233 collected, ~230 s). ruff: clean. mypy: clean (100 source files). (0.2.0: 204 passed. One earlier run of this 0.3.0 suite showed 2 failures that passed when re-run alone and in the next full run; their output was not captured, so the cause is unknown - suspected Windows file-system flakiness, see bug 15.)
The 6 skips are by design: 5 `gpu`-marked tests (need CUDA torch; they passed in Environment B) and the 2-process distributed test
(`gloo` unusable on this Windows machine).

**Linux CI (GitHub Actions, Environment C):** the same suite on Ubuntu with PyTorch CPU and the tested library versions gave **205 passed, 5 skipped (only the GPU tests)** on
Python 3.11 and on 3.12, plus ruff and mypy clean ([run](https://github.com/tuannt2906/ForgeLLM/actions/runs/46271688397)). So the 2-process gloo DDP test (1 more pass than on Windows) **passed on Linux**, and the CLI demo
ended with exactly the same losses as on Windows (train 5.8311 / eval 5.7403), i.e. the result is reproducible across OS and Python minor versions.

| Area | Tests | What it proves |
|---|---:|---|
| `unit/test_config.py` | 27 | schema, cross-section rules, `extends`, env interpolation, overrides, secret rejection, **the requirements' example YAML loads unchanged** |
| `unit/test_hardware.py` | 14 | profiles/auto-selection, precision + attention resolution (hardware ∩ model family), memory estimator components, preflight fail-early cases, tested-vs-allowed versions |
| `unit/test_data_pipeline.py` | 14 | every row accounted for, null/empty/duplicate/leakage handling, deterministic hash splits, fingerprints/cache, packing, jsonl/json/csv/parquet readers |
| `unit/test_tokenization.py` | 22 | assistant-only masking, EOS/BOS/pad/truncation/attention-mask behaviour, double-BOS, pad==EOS, `{% generation %}` masks, `content_anchor` (incl. answers that occur inside the scaffold), packing |
| `unit/test_model_families.py` | 20 | registry/plugins/generic fallback, forward+backward+LoRA for all 12 declared model types, `min_transformers`, remote-code opt-in, `inspect-model` |
| `unit/test_storage.py` | 15 | one contract suite over Local, S3 (in-memory client), HDFS (pyarrow chroot FS); marker-last publication, checksum failures, missing optional deps |
| `unit/test_runtime_components.py` | 18 | checkpoint manager/retention, run store, trackers incl. **real MLflow client**, distributed backend, callbacks, OOM diagnostics, lazy-import guarantee |
| `unit/test_paths_hf_mlflow.py` | 4 | path absolutization, `hf://` reader (stand-in for the Hub), MLflow default-store selection, missing dataset = DataError |
| `integration/test_sft_lifecycle.py` | 7 | train → checkpoints → evaluate → export (adapter/merged), graceful interrupt → resume, failure recording |
| `integration/test_methods_and_objectives.py` | 6 | full fine-tuning, CPT, packing, DPO, ORPO, KTO |
| `integration/test_resume_equivalence_and_cli.py` | 5 | **resumed weights == uninterrupted weights (max abs diff < 1e-6)**, full CLI flow with exit codes and `--json`, benchmark, object-storage upload (in-memory) |
| `integration/test_requirement_gaps.py` | 10 | simulated CUDA OOM, best checkpoint, early stopping + load-best, retention in a real run, streaming, merged export on finish, dtype honoured, data gates |
| `integration/test_formats_and_options_e2e.py` | 9 | instruction/prompt_completion (plain + chat), CSV + `column_mapping`, Parquet, gradient checkpointing, warmup steps, epoch strategies, CRLF/BOM |
| `integration/test_bug_fixes.py` | 12 | regression tests for the bugs in section 5 |
| `unit/test_benchmarks.py` | 3 | ROUGE-L values, multiple-choice record validation, log-likelihood scoring (accuracy / accuracy_norm) against an independent reference implementation (added in 0.3.0) |
| `unit/test_packing_attention.py` | 3 | block-diagonal mask semantics; packed logits == unpacked logits with the mask (sdpa and eager) and != without it (added in 0.3.0) |
| `integration/test_tier2_and_extensions.py` | 12 | reproduce (match + refusal), benchmark memory timeline + profiler, disk vs memory dedup equivalence and 64-bit key range, multiple-choice through the SDK, **T5 and BART**: LoRA train -> eval -> generate -> merged export, rejected combinations, seq2seq encoder/collator, named adapter classes, bf16 on CPU (added in 0.3.0) |
| `integration/test_s3_server.py` | 3 | S3 backend against a real HTTP endpoint (standalone `moto` server, real boto3): contract suite, 12 MiB multipart, 1105-key listing, training run uploading checkpoints + artifacts (added in 0.3.0) |
| `unit/test_scaffold.py` | 12 | `finetune init`: method/batch recommendation under different memory budgets, qlora requirements, revision pinning, generated config validity, CLI + dry-run (added in 0.2.0) |
| `integration/test_generate.py` | 5 | `finetune generate` from a run and from adapter/merged artifacts, determinism, base comparison, argument errors, CLI (added in 0.2.0) |
| `integration/test_distributed_cpu.py` | 1 (skipped on Windows, **passes on Linux CI**) | 2-process CPU DDP (gloo): shared run id, run record written once by rank 0 |
| `hardware/test_hardware_runtime.py` | 9 | nvidia-smi parsing (old/new drivers) on CPU; 5 `gpu` tests: CUDA detection, bf16 capability, memory reporting, bitsandbytes config, single-GPU LoRA + **QLoRA** smoke |

## 3. Real-model and real-GPU results

All on the RTX 2060 (Environment B) unless stated.

### 3.1 `inspect-model Qwen/Qwen3-8B` (config + tokenizer only, network)
- family `qwen`, model_type `qwen3`, tier 1, support level `declared`; **8.191 B parameters**; structure validated on the meta device.
- LoRA targets resolved: `q_proj k_proj v_proj o_proj gate_proj up_proj down_proj`.
- Memory estimates (seq 4096, batch 1, gradient checkpointing, 80 GB budget): full **76.5 GB (tight)**, LoRA 26.7 GB (fits), QLoRA 16.1 GB (fits) — *estimates, low confidence*.
- Tokenizer `Qwen2TokenizerFast`, vocab 151,669, pad `<|endoftext|>`, EOS `<|im_end|>`, chat template present.
- The real template **re-renders earlier assistant turns without `<think>` blocks**; the strict prefix check rejected it, which led to the `content_anchor`
  strategy (section 5). After the fix the template self-test passes and short answers (`a`, `end`, `assistant`, `4.`) train exactly `answer<|im_end|>` per assistant turn.

### 3.2 Real training run: Qwen3-0.6B, QLoRA, via the CLI (`finetune train`)
| Item | Value |
|---|---|
| Resolved hardware | profile `generic_cuda`, precision **fp16** (auto: Turing has no bf16), attention **sdpa**, 4-bit NF4 + double quantization |
| Preflight | all checks passed; memory estimate 3.4 GB vs 4.1 GB budget (82 %, "fits") |
| Trainable parameters | 10,092,544 of 606,142,464 (1.665 %), LoRA r=16 on 7 projection types |
| Run | 30 optimizer steps (batch 4 × grad-accum 2, seq 192, gradient checkpointing, `paged_adamw_8bit`), checkpoints at steps 15 and 30 (73.7 MB each) |
| Training time | 29.5 s train runtime (55.9 s whole run incl. evaluation and export), ≈ 350–365 tokens/s |
| fp16 loss-scaling | one tolerated `grad_norm=inf` at step 1 (GradScaler search), recovered |
| Eval loss (training-time) | 2.6e-4 (step 15) → 1.25e-4 (step 30) |
| Final evaluation (best checkpoint reloaded from disk, 4-bit) | validation loss 1.26e-4 / ppl 1.0001; test loss 1.20e-4 / ppl 1.0001 |
| Base model on the same sets | validation loss 2.750 / ppl 15.64; test loss 2.568 / ppl 13.03 |
| Export | `adapter/v1`, 12 files, manifest + sha256 |

**Interpretation limits:** the dataset is a synthetic arithmetic template ("The answer is N."); the near-zero loss shows the pipeline learns and evaluates
correctly, **not** that the model improved on anything useful. The 6.4 GB card restricts this to a 0.6 B model.

### 3.3 `finetune benchmark` (same config, 6 steps)
Mean step time 0.956 s, 384.2 tokens/s, **peak GPU memory 1.53 GB** (`torch.cuda.max_memory_allocated`) vs. estimator 3.40 GB (ratio 0.45).
The estimator is conservative here (it adds a fixed 1.2 GB CUDA-context margin and fragmentation that `max_memory_allocated` does not count) and has
been compared with exactly this one measurement.

### 3.3b 0.3.0 checks on the real GPU (RTX 2060, torch 2.8.0+cu126, bitsandbytes 0.49.2)
- `pytest -m gpu tests/hardware`: **5 passed**.
- **Real CUDA OOM** (a callback allocates 40 GB on the 6 GB card): raised as `OutOfMemoryDiagnostic` chained to the CUDA error, `oom_report.json` written.
- **Packing on GPU** (block-diagonal mask, sdpa, fp16): completed, finite loss. **8-bit** weights (bitsandbytes LLM.int8) + LoRA: 3 steps completed.
- `hardware.gpu_ids: [0]` run completed; `hardware.num_gpus: 4` fails preflight with "only 1 GPU(s) detected".
- `finetune benchmark --profile` on GPU: memory timeline + profiler trace + top ops recorded (tiny model; ~10.9k tokens/s, 0.018 GB peak - a plumbing check, not a performance claim).
- **`finetune init --model Qwen/Qwen3-0.6B`** against the real Hub: config written, revision pinned to a commit hash, warns that the estimate exceeds the 4.6 GB free budget (the card is shared with the desktop: preflight reports "another process is using it").
- A real **Qwen3-0.6B** QLoRA run from that generated config (10 steps, synthetic chat data): completed, train loss 0.628, eval loss 0.0024; `finetune generate --compare-base`: tuned model answers `The answer is 7.`, the base model starts a `<think>` block.
- **`finetune reproduce`** of that run on the GPU: all inputs identical (config, dataset/tokenizer fingerprints, seed, library versions, hardware) and train/eval loss identical to 6 digits -> `REPRODUCED`.
- `hf://tatsu-lab/alpaca:train` (real Hub, `max_samples: 200`, `validation_split: 0.1`): 169 train / 31 validation rows, unpinned-revision warning shown.

### 3.4 CPU lifecycle demo (`examples/tiny_cpu`, tiny random llama)
20 steps in ≈ 5.5 s; eval loss 5.74 vs base 5.98 on validation (delta −0.237); merged export verified against the adapter model (max |Δlogit| = 8.9e-8).

## 4. Not executed (please validate on the target)

| Item | Why | How to validate |
|---|---|---|
| NVIDIA **A100 80GB**, bf16, FlashAttention-2, Ampere+ kernels | hardware not available | `finetune doctor`; `pytest -m gpu tests/hardware -rs`; `finetune train -c configs/experiments/qwen3_8b_qlora_a100.yaml --dry-run`; `finetune benchmark …` |
| Linux, CUDA 12.x on Ampere, bitsandbytes on cc 8.0 | Windows-only machine | same as above |
| Multi-GPU (NCCL) | no multi-GPU hardware. The 2-process *CPU* DDP test passes on Linux CI; it fails on this Windows host only because gloo cannot resolve a device here | `accelerate launch --num_processes N …` on the GPU server |
| DeepSpeed, FSDP | planned, rejected with an explicit message | — |
| Real AWS S3 / MinIO | MinIO's community binaries are no longer distributed (HTTP 410); a downloaded SeaweedFS binary was not run. The S3 code was exercised over HTTP against a standalone `moto` server instead | `docker compose -f docker/compose.yaml up -d`, then a run with `storage.artifact_uri` |
| HDFS | no namenode (pyarrow local-filesystem stand-in only) | one publish/fetch against a real cluster |
| SQLite MLflow store | selection logic tested only | one run with `tracking.backend: mlflow` |
| Docker images | no Docker daemon on the dev machine; both images are built in CI (job `docker`), the CPU image runs `doctor` + the tiny demo there. The CUDA image was never run on a GPU host | `docker run --gpus all forgellm:0.3.0 doctor` |
| Real models other than Qwen3 | only Qwen3 ids were resolved/trained; **T5/BART were validated only as tiny random models** | `finetune inspect-model --model <id>` and a short smoke run per family |
| Packing/profiler/mask performance at real sequence lengths | only correctness (CPU equivalence, tiny GPU runs) was checked | `finetune benchmark --profile` on the target |

## 5. Bugs found and fixed (with regression tests)

Found by running real flows rather than by reading code. "Test" = the test that fails without the fix.

| # | Bug | Found by | Fix | Test |
|---|---|---|---|---|
| 1 | CLI turned every `Exit(n)` into exit code 0 (Click returns the code with `standalone_mode=False`); usage errors not caught (Typer vendors click) | CLI exit-code test | return value honoured, duck-typed usage errors | `test_cli_full_flow_exit_codes_and_json` |
| 2 | HF's `PrinterCallback` printed raw log dicts to stdout, corrupting `--json` | CLI `--json` test | callback removed; stdout redirected during JSON commands | same |
| 3 | Failed data builds were marked complete in the cache; `validate-data` exited 0 on data `train` rejects | review | gate persisted (`gate_failure`), failed builds kept as `*.failed`, never complete | `test_failed_data_gate_is_never_cached_and_validate_agrees`, `test_validate_data_cli_exits_4…` |
| 4 | Real Qwen3 chat template rejected by the strict prefix check | real model inspection | `content_anchor` fallback | `test_content_anchor_handles_templates_that_rerender_history` |
| 5 | First `content_anchor` mislabelled scaffold text for short answers (`a` → `<|im_start|>an`) | review → failing test | scaffold derived from placeholder render; content-dependent templates fail loudly | `test_content_anchor_is_not_fooled_by_contents_that_appear_in_the_scaffold` |
| 6 | `attention: auto` ignored the model family (e.g. Gemma 2 should use eager) | review | resolved over hardware ∩ family, family recommendation first | `test_attention_auto_is_resolved_over_hardware_and_model_family` |
| 7 | MLflow ≥ 3 rejects the plain file store (default URI would crash) | real MLflow client | SQLite default, explicit opt-in file-store fallback with warning | `test_mlflow_tracker_real_file_store`, `test_mlflow_default_store_selection` |
| 8 | HDFS `copy()` did not create the destination directory | storage contract test | create parent first | `test_backend_contract[hdfs]` |
| 9 | Checkpoint uploads were not namespaced by run id (runs would overwrite each other) | integration test | prefix `…/<run_id>/checkpoints/…` | `test_checkpoint_and_artifact_upload_to_object_storage` |
| 10 | Model-only "final" checkpoints were offered for resume and crashed HF | integration test | `resumable` flag (needs `trainer_state.json`) | `test_resume_without_checkpoint_fails_clearly` |
| 11 | `torch.cuda.reset_peak_memory_stats(i)` fails before CUDA init | first real GPU run | lazy `torch.cuda.init()` in `GPUMonitor` | `test_gpu_memory_reporting_tracks_allocations` |
| 12 | NaN guard killed a healthy fp16 run (transient `grad_norm=inf` from the GradScaler) | real fp16 run | loss fatal immediately; grad-norm overflow tolerated up to 30 (fp16 only) | `test_nan_guard_tolerates_fp16_loss_scale_search_but_not_bad_loss` |
| 13 | `GPUMonitor` reported CUDA numbers for a CPU run | CUDA-env full-suite run | `enabled=False` unless the resolved device is CUDA | `test_benchmark_reports_throughput_and_estimate` |
| 14 | `bitsandbytes` 0.50 pulled torch 2.15 over the pinned CUDA build and broke the environment | GPU env setup | extra bounded `<0.50` | `pyproject.toml` |
| 15 | Windows: directory rename randomly failed with `PermissionError` | flaky tests | `robust_replace` with retry | `test_cache_reuse_*` (no longer flaky) |
| 16 | Relative local paths in the stored config broke `resume`/`evaluate` from another directory | review | paths absolutized at run creation | `test_resume_and_evaluate_work_from_a_different_working_directory` |
| 17 | `--run-id` accepted path separators / `..` (directory escape) | review | strict `[A-Za-z0-9_.-]` validation | `test_run_id_must_be_a_safe_name` |
| 18 | Reusing a `--run-id` raised a raw `FileExistsError` traceback | review | `RunExistsError` with guidance (exit 2) | `test_reusing_a_run_id_is_a_clear_error_not_a_traceback` |
| 19 | Tokenizer remote-code failure gave no hint that `tokenizer.trust_remote_code` is separate; `inspect-model` ignored `--trust-remote-code` for the tokenizer probe | review | hint + parameter passed | `test_tokenizer_remote_code_hint`, `test_inspect_model_passes_trust_remote_code…` |
| 20 | `evaluate` printed a guessed report path | review | real path from the run record | `test_evaluate_cli_prints_the_real_report_path` |
| 21 | Missing local dataset file exited 7 (storage) instead of 4 (data) | CLI error probe | `DataError` | `test_missing_local_dataset_is_a_data_error_not_a_storage_error` |
| 22 | (0.3.0) The new device-binding log call used `extra={"name": ...}`, which collides with a `LogRecord` field: every real CUDA run failed with `KeyError` (invisible on CPU and with INFO logging off) | first real GPU run of the new code | field renamed `gpu_name` | `test_bind_device_logs_without_colliding_with_logrecord_fields` |
| 23 | (0.3.0) `gpu_ids` selected GPUs for the preflight only; training always used `cuda:0` | review while adding GPU selection | `torch.cuda.set_device` for single-process CUDA runs | same test + GPU run with `gpu_ids` |

Limitations that are **not** bugs but remain: single memory-estimator measurement; block-diagonal packing costs an S x S mask per row (FlashAttention-2 avoids it; not benchmarked);
the eval-split leakage keys stay in RAM even with `dedup_backend: disk`; tier 2 is validated on tiny random T5/BART only; tier 3 (multimodal) has no trainer; DeepSpeed/FSDP are rejected explicitly.
