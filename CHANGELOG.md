# Changelog

All notable changes to this project are documented here. Config schema changes bump `schema_version`
(currently `1`); backward compatibility of the configuration schema is maintained where practical.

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
