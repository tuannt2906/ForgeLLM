# ForgeLLM

A professional, model-agnostic **LLM fine-tuning framework**: Python SDK + CLI (`finetune`), YAML configuration,
streaming dataset pipeline, model registry/adapters, SFT / LoRA / QLoRA / full fine-tuning, preference training
(DPO, ORPO, KTO), continued pretraining, evaluation, checkpointing, versioned artifacts, experiment tracking
(local run store + optional MLflow) and storage backends (local, S3/MinIO, HDFS).

Primary reference hardware is **NVIDIA A100 80GB**, but nothing in the core is A100-specific: hardware is described by
*profiles* (`auto`, `a100_80gb`, `generic_cuda`, `cpu_test`, or your own YAML) and verified by a preflight before any
GPU memory is allocated.

> **Honest status:** see [Verification status](#verification-status). Everything marked *executed* was run on the
> development machine (Windows 11; CPU PyTorch with tiny local models, plus a CUDA PyTorch environment on an RTX 2060 6 GB
> with one real Qwen3-0.6B QLoRA run). **A100, bf16, FlashAttention, Linux, multi-GPU and real object-storage servers have
> not been exercised** and must be validated on the target server (`finetune doctor`, `pytest -m gpu`).

## Install

```bash
python -m venv .venv && . .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[train,data,tracking,dev]"            # core + training stack + MLflow + dev tools
pip install -e ".[quant]"                              # optional: bitsandbytes (4/8-bit, QLoRA, 8-bit optimizers)
pip install -e ".[s3]"                                 # optional: S3 / MinIO       (.[hdfs] for HDFS)
# A100 / Linux: install a CUDA build of PyTorch first, see docs/installation/README.md
finetune doctor                                        # what can run on this machine?
```

Tested dependency set: [`constraints/tested-cpu-py311-win.txt`](constraints/tested-cpu-py311-win.txt) /
[`docs/architecture/DEPENDENCY_MATRIX.md`](docs/architecture/DEPENDENCY_MATRIX.md). Newer majors (transformers 5.x,
TRL 1.x) are deliberately **not** allowed by `pyproject.toml` until validated.

## 60-second CPU demo (no downloads, no GPU)

```bash
python scripts/make_tiny_model.py --out models_local/tiny-llama --data-dir examples/tiny_cpu/data
finetune validate-data --config examples/tiny_cpu/sft_lora.yaml
finetune train        --config examples/tiny_cpu/sft_lora.yaml          # prints the Run ID
finetune list-runs
finetune evaluate     --run-id <RUN_ID>                                  # loss, perplexity, base-vs-tuned, samples
finetune export       --run-id <RUN_ID> --format merged                  # versioned artifact with tokenizer + manifest
```

The tiny model is randomly initialised: it validates the *plumbing* (train → checkpoint → resume → evaluate → export),
not model quality.

## Your own model + data (full walkthrough: [`docs/RUNBOOK.md`](docs/RUNBOOK.md))

```bash
finetune doctor
finetune init --model MODEL --train data/train.jsonl --validation data/validation.jsonl --out finetune.yaml   # config from your hardware
finetune train -c finetune.yaml --dry-run && finetune train -c finetune.yaml
finetune evaluate --run-id <RUN_ID> && finetune generate --run-id <RUN_ID> -p "Your question" --compare-base
finetune export --run-id <RUN_ID> --format merged
```

## A real run (A100 80GB)

```bash
finetune train --config configs/experiments/qwen3_8b_qlora_a100.yaml --dry-run   # config + hardware + memory preflight only
finetune train --config configs/experiments/qwen3_8b_qlora_a100.yaml
finetune resume --run-id <RUN_ID>                    # after Ctrl-C / crash: continues from the last complete checkpoint
finetune benchmark --config configs/experiments/qwen3_8b_qlora_a100.yaml --steps 20
```

Configs compose through `extends:` (`configs/{hardware,models,datasets,training,evaluation}` fragments) and can be
overridden from the command line: `--set training.learning_rate=1e-4 --set lora.r=32`.

## CLI

| Command | Purpose |
|---|---|
| `finetune doctor` | Hardware/driver/library report; what is usable here |
| `finetune init --model ID --train FILE` | Generate a validated config from the detected hardware + the model's dimensions (method, batch, lr, pinned revision) |
| `finetune inspect-model --model ID` | Family, capabilities, LoRA targets, parameter count, memory estimates (no weights loaded) |
| `finetune validate-data --config C` | Schema/null/empty/duplicate/leakage checks + token statistics, no cache written |
| `finetune prepare-data --config C` | Normalise, dedup, split, tokenize, cache (fingerprinted) |
| `finetune train --config C [--dry-run]` | Full lifecycle; always prints the **Run ID** |
| `finetune resume --run-id R` | Resume from the last *complete, resumable* checkpoint |
| `finetune evaluate --run-id R` | Evaluation report (JSON) with before/after comparison |
| `finetune generate --run-id R -p TEXT` | Try the tuned model (or `--artifact DIR`); `--compare-base` shows the base answer too |
| `finetune export --run-id R --format adapter\|merged\|full` | Versioned artifact |
| `finetune inspect-run --run-id R` / `list-runs` | Everything recorded about runs |
| `finetune benchmark --config C [--profile]` | Tokens/s, step time, peak memory vs. estimate, memory timeline, optional profiler trace + top ops |
| `finetune reproduce --run-id R` | Re-run a completed run from its recorded config and compare inputs and final losses (exit 9 if not reproduced) |
| `finetune show-config`, `list-models` | Resolved config (no hidden defaults), registered model families |

Exit codes: `0` ok · `1` unexpected · `2` config/usage · `3` preflight · `4` data · `5` model/compat · `6` training ·
`7` storage · `8` run/checkpoint not found · `9` not reproduced · `130` interrupted. Add `--json` for machine-readable output
(stdout carries only the JSON), `--log-format json` for structured logs.

Runs are found by ID through a **run registry** directory: `--runs-dir` > `$FORGELLM_RUNS_DIR` > `./runs` (printed by
every command).

## Python SDK

```python
from forgellm import sdk

cfg = sdk.load_config("configs/experiments/qwen3_8b_qlora_a100.yaml", overrides=["training.epochs=1"])
sdk.preflight(cfg).report.raise_if_failed()      # hardware, memory estimate, library versions, model compatibility
record = sdk.train(cfg)                           # -> RunRecord (run_id, metrics, checkpoints, artifacts, ...)
report = sdk.evaluate(record.run_id)
ref = sdk.export(record.run_id, "merged")
```

## Architecture in one picture

```
config ─► hardware preflight ─► tokenizer ─► data pipeline ─► trainer (objective × method) ─► evaluation ─► export
  │            │ memory estimate   │ chat templates   │ validate/dedup/split/encode        │ callbacks:      │ versioned
  │            │ profiles          │ loss masking     │ quality report, fingerprints       │ NaN guard,      │ artifacts +
  └─ YAML + Pydantic               └─ packing         └─ storage (local / S3 / HDFS)       │ checkpoints,    │ manifests
                                                                                           │ tracking        │
                                      run store (run.json, metrics.jsonl) ◄── MLflow mirror (optional)
```

Design details, module responsibilities, interfaces and every deviation from the original requirements:
[`docs/architecture/SYSTEM_DESIGN.md`](docs/architecture/SYSTEM_DESIGN.md),
[`TECHNICAL_DECISIONS.md`](docs/architecture/TECHNICAL_DECISIONS.md),
[`IMPLEMENTATION_ROADMAP.md`](docs/architecture/IMPLEMENTATION_ROADMAP.md).

## Supported models (declared, tier 1: decoder-only causal LMs)

Qwen/Qwen2/Qwen3, Llama (and Llama-architecture models incl. DeepSeek-LLM/Coder, R1-distill-Llama), Mistral,
Gemma/Gemma2/Gemma3-text, Phi/Phi-3, Falcon, DeepSeek-V2/V3. Unknown `*ForCausalLM` architectures fall back to a
**generic, explicitly "unvalidated"** adapter. **Tier 2 (encoder-decoder: T5, BART, ...)** trains with full or LoRA SFT on instruction/prompt-completion data
(validated with tiny random models only); multimodal (tier 3) is reported as unsupported. "Declared" means: LoRA target names were verified by instantiating tiny
configs of each family against the pinned transformers, and a forward/backward + LoRA step runs on CPU for each. It does
**not** mean that a specific real checkpoint, its tokenizer or its chat template has been validated.

## Verification status

| Area | Status |
|---|---|
| Config (YAML+Pydantic, `extends`, env, overrides, secret rejection) | executed (unit tests) |
| Data pipeline (jsonl/json/csv/parquet, quality report, dedup, leakage, hash split, fingerprint, packing) | executed |
| Tokenization / assistant-only masking / BOS-EOS-pad-truncation-attention tests | executed |
| Model registry; structural validation (tiny configs: forward/backward + LoRA) for all 12 declared model types (qwen2, qwen3, llama, mistral, gemma, gemma2, gemma3_text, phi, phi3, falcon, deepseek_v2, deepseek_v3); inspect-model | executed |
| SFT + LoRA, full FT, CPT, DPO, ORPO, KTO (TRL 0.24) on tiny model, CPU | executed |
| Checkpoint → graceful interrupt → resume (weights identical to uninterrupted run) | executed |
| Evaluation (loss, perplexity, generation, base-vs-tuned, leakage), export adapter/merged/full, manifests | executed |
| MLflow tracker (real client, local store) | executed |
| S3 / HDFS backends | in-memory / local-filesystem stand-ins (HDFS: only these); S3 additionally over real HTTP, see below |
| **QLoRA 4-bit NF4 + fp16 + SDPA on a real GPU** (RTX 2060 6 GB, CUDA torch 2.8.0+cu126, bitsandbytes 0.49.2): `tests/hardware` + a real **Qwen3-0.6B** run via the CLI (30 steps, checkpoints, evaluate, export, benchmark) | executed |
| Real-model inspection: Qwen3-8B config/tokenizer/chat template (params 8.19B, LoRA targets, memory estimates) | executed (network, not in the offline suite) |
| **A100, bf16, FlashAttention-2, Ampere+, Linux, multi-GPU** | **NOT executed** (not available) - run `finetune doctor`, `pytest -m gpu tests/hardware`, `finetune train --dry-run`, `finetune benchmark` first |
| Multi-process distributed (Accelerate) | **2-process CPU DDP (gloo) executed and passed on Linux CI** ([run](https://github.com/tuannt2906/ForgeLLM/actions/runs/46271688397)); real multi-GPU/NCCL **not** executed; unusable on the Windows dev machine |
| Linux, Python 3.11 and 3.12 | full CPU suite: **205 passed, 5 skipped (GPU only)** on GitHub Actions ([run](https://github.com/tuannt2906/ForgeLLM/actions/runs/46271688397)); the tiny CPU demo gives the same final losses as on Windows (train 5.8311 / eval 5.7403) |
| S3 backend against a real HTTP endpoint (standalone `moto` server + real boto3: contract suite, 12 MiB multipart, 1105-key listing, checkpoint + artifact upload of a training run) | executed (not real AWS/MinIO) |
| `hf://` dataset from the real Hub (`tatsu-lab/alpaca`, streaming + `max_samples`) | executed |
| HDFS against a real namenode | **not** executed (pyarrow local-filesystem stand-in only) |
| Docker images | built in CI (see the `docker` job); the CUDA image has **not** been run on a GPU host |

Results with numbers: [`docs/reports/VERIFICATION_REPORT.md`](docs/reports/VERIFICATION_REPORT.md). Per-criterion evidence and known limitations: [`docs/architecture/IMPLEMENTATION_ROADMAP.md`](docs/architecture/IMPLEMENTATION_ROADMAP.md).

## Development

```bash
make test          # CPU suite (unit + integration, offline, tiny models)
make lint type     # ruff + mypy
make test-gpu      # pytest -m gpu (needs CUDA-enabled PyTorch)
```

Layout: `src/forgellm/` (package) · `configs/` (composable YAML) · `examples/` · `scripts/` · `tests/{unit,integration,hardware}` ·
`docs/` · `docker/` · `constraints/`.

License: Apache-2.0.
