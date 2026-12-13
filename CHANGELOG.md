# Changelog

All notable changes to this project are documented here. Config schema changes bump `schema_version`
(currently `1`); backward compatibility of the configuration schema is maintained where practical.

## [0.3.0] - 2026-12-13

### Added
- **Tier 2 (encoder-decoder) training:** T5/BART-style models (`t5, mt5, umt5, longt5, bart, mbart, pegasus, marian, led`) fine-tune with full or LoRA SFT on
  `instruction` / `prompt_completion` data (`Seq2SeqEncoder`, `Seq2SeqCollator`, `Seq2SeqSFTTrainerImpl`); evaluation loss, generation, merge export and `finetune generate`
  are encoder-decoder aware. Chat, preference, QLoRA and packing are rejected by preflight with a clear message. Validated with tiny random T5/BART models, not real checkpoints.
- **Benchmarks:** `multiple_choice` data format scored by log-likelihood (`accuracy`, `accuracy_norm`, chance-level note), `rouge_l` text metric, `finetune evaluate --eval-format`.
- `finetune reproduce --run-id R`: re-run a completed run from its recorded config and compare inputs (config, dataset/tokenizer fingerprints, seed, library versions, hardware) and final losses.
  Exit code 9 when it does not reproduce.
- `finetune benchmark --profile`: memory timeline (train begin / after step 1 / end) always, plus a `torch.profiler` Chrome trace and the heaviest operators.
- Packing without FlashAttention-2 now uses a block-diagonal attention mask (sdpa/eager): packed logits equal unpacked logits (tested). The cross-example attention warning is gone.
- `dataset.quality.dedup_backend: disk`: the duplicate index lives in SQLite instead of RAM (equivalent results; tested over the full 64-bit key range).
- GPU management: `hardware.num_gpus`, `hardware.gpu_selection` (`index` | `most_free`), consistency checks with `gpu_ids`, a warning for GPUs already in use by another process,
  and the selected device is now actually bound for single-process CUDA runs (previously `gpu_ids` only affected the preflight).
- Named classes `TokenizerAdapter`, `ChatTemplateAdapter`, `ModelLoader` (the former functions remain as thin wrappers); `vllm` extra declared (not wired).
- `Dockerfile.cpu`, a `docker` CI job that builds both images (CUDA image build only), real-HTTP S3 tests (`moto` server) in CI, bf16-on-CPU test.

### Changed
- Tier-2 families are no longer reported as "training not implemented"; Tier 3 (multimodal) still is.

## [0.2.0] - 2026-11-29

### Added
- `finetune init`: generate a validated configuration from a model + dataset using the detected hardware and the model's real dimensions
  (cheapest fitting method, largest fitting micro-batch, learning rate, optimizer, cadence, revision pinned to a commit hash).
- `finetune generate`: try a fine-tuned model from a run's checkpoint or from an exported adapter/merged/full artifact (offline-capable), with optional base-model comparison.
- `docs/RUNBOOK.md`: end-to-end instructions (install -> model -> data -> init -> dry-run -> train -> resume -> evaluate -> generate -> export -> multi-GPU).
- GitHub Actions CI: ruff, mypy and the full CPU suite on Linux (Python 3.11; 3.12 reported, non-blocking), including the 2-process gloo DDP test (verified passing on Linux: 205 passed, 5 GPU tests skipped).

### Fixed
- Relative local paths in the stored config broke `resume`/`evaluate` from another directory; unsafe `--run-id` values; raw traceback on run-id reuse;
  guessed report path in `evaluate`; missing local dataset exited 7 instead of 4; tokenizer remote-code hint; see `docs/reports/VERIFICATION_REPORT.md` (bugs 16-21).

## [0.1.0] - 2026-11-29

First complete implementation (all roadmap phases 0-8, see `docs/architecture/IMPLEMENTATION_ROADMAP.md` for the
verification status of each item).

### Added
- Python SDK (`forgellm.sdk`) and `finetune` / `forgellm` CLI (doctor, inspect-model, validate-data, prepare-data, train,
  resume, evaluate, export, inspect-run, list-runs, benchmark, show-config, list-models) with stable exit codes.
- YAML + Pydantic configuration with `extends:` composition, `${ENV}` interpolation, `--set` overrides, secret rejection.
- Hardware detection (NVML / nvidia-smi / torch), profiles (`auto`, `a100_80gb`, `generic_cuda`, `cpu_test`, custom YAML),
  memory estimator, preflight with fail-early semantics.
- Data engine: JSON/JSONL/CSV/Parquet/Hugging Face readers, streaming validation, dedup, hash-based splits, leakage policy,
  quality report, fingerprints, dataset versions, prepared-data cache, packing.
- Tokenization engine: chat templates (builtin/inline/file), assistant-only loss masking by character spans (+ native
  `{% generation %}` masks), truncation policies, position-based padding/attention masks.
- Model engine: capability declarations, adapter registry (+ entry-point plugins), generic fallback, quantization
  adapter (NF4/FP4, double quant, compute dtype), PEFT LoRA/QLoRA, meta-device inspection.
- Trainers: SFT, CPT, DPO, ORPO, KTO (TRL), full fine-tuning, LoRA, QLoRA; callbacks (progress, NaN guard, checkpoint
  registration, graceful stop, tracking); resume with completion-marked checkpoints; retention policy.
- Evaluation engine: loss, perplexity (set-level), deterministic generation, text metrics, base-vs-tuned comparison,
  leakage check, JSON report.
- Artifact export (adapter / merged with logit-equivalence check / full) with manifests and sha256 verification.
- Experiment tracking: local run store (source of truth) + MLflow mirror; run registry locator.
- Storage: Local, S3-compatible (boto3), HDFS (pyarrow) backends; marker-based safe publication.
- Distributed: Accelerate backend (rank-zero side effects, shared run id); DeepSpeed/FSDP reserved.
- Docs, example configs, Dockerfile, Makefile, test-suite (unit / integration / hardware).

### Notes
- Pinned and tested: transformers 4.57.6, TRL 0.24.0, PEFT 0.17.1, Accelerate 1.10.1, PyTorch 2.8.0.
  transformers 5.x and TRL 1.x are intentionally excluded until validated.
