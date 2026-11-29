# Dependency matrix

Two different things are tracked and never conflated:

* **Tested** - the exact versions the test-suite was *executed* with (below). Machine-readable twin:
  `constraints/tested-cpu-py311-win.txt`; `finetune doctor` labels each library `exact version tested` or
  `inside the allowed range but NOT the version tested`.
* **Allowed** - the ranges `pyproject.toml` permits (and `forgellm.hardware.compat.TESTED_RANGES` warns outside of).
  Allowed-but-untested versions are *expected* to work, not verified.

The latest PyPI releases at the time of writing (transformers 5.x, TRL 1.x, PyTorch 2.15, bitsandbytes 0.50) were
**deliberately not adopted**: the framework relies on version-specific APIs, so only a probed, pinned set is allowed.

## Executed environments

| | Environment A (CPU) | Environment B (GPU) |
|---|---|---|
| OS / Python | Windows 11, Python 3.11.9 | Windows 11, Python 3.11.9 |
| Hardware | i5-12600K, 16 GB RAM, no CUDA torch | same machine + **NVIDIA GeForce RTX 2060 6 GB** (Turing, cc 7.5, driver 610.88) |
| torch | 2.8.0 (CPU) | 2.8.0+cu126 |
| transformers / trl / peft / accelerate | 4.57.6 / 0.24.0 / 0.17.1 / 1.10.1 | same |
| datasets / tokenizers / safetensors | 4.8.5 / 0.22.2 / 0.8.0 | same |
| bitsandbytes | not installed | 0.49.2 |
| pydantic / typer / rich | 2.14.4 / 0.29.3 / 15.0.0 | same |
| mlflow | mlflow-skinny 3.18.0 | mlflow-skinny 3.18.0 |
| boto3 / pyarrow / numpy | 1.44.13 / 26.0.1 / 2.4.6 | same |
| What ran | full suite (latest run, 210 tests): 204 passed, 6 skipped (the 5 GPU tests + the 2-process test) | `tests/hardware` (9 passed) and a real Qwen3-0.6B QLoRA run via the CLI. A full-suite run in this environment gave 163 passed / **1 failed** (a CPU-only assumption in the benchmark test that exposed `GPUMonitor` reporting CUDA numbers for a CPU run; fixed); only the two affected test files (14 tests) were re-run there afterwards - the rest of the suite was **not** re-run on CUDA torch after later changes |

Not executed anywhere: **A100**, Linux, CUDA 12.x on Ampere, **bf16**, FlashAttention-2, multi-GPU, DeepSpeed/FSDP, a real
S3/MinIO/HDFS server, Docker build.

**Environment C (Linux CI, GitHub Actions `ubuntu-latest`):** Python 3.11 and 3.12, torch 2.8.0 (CPU), the same tested library versions (`constraints/tested-cpu-py311-win.txt`): ruff + mypy clean, **205 passed / 5 skipped (the GPU tests)** including the 2-process gloo DDP test and the CLI demo ([run](https://github.com/tuannt2906/ForgeLLM/actions/runs/46271688397)).

## Compatibility matrix (target vs. evidence)

| Component | Allowed (pyproject) | Tested | Notes |
|---|---|---|---|
| Python | >=3.11 | 3.11.9 (Windows, Linux CI) | 3.12 passed the full CPU suite on Linux CI (not used for the GPU runs) |
| PyTorch | 2.4 - <2.9 | 2.8.0 (CPU), 2.8.0+cu126 | CUDA wheels cu124/cu126/cu128 expected for A100; install the CUDA build *before* the framework |
| CUDA | runtime from the torch wheel | 12.6 on a Turing GPU | driver 610 (CUDA 13.3 UMD) ran the cu126 wheel |
| transformers | 4.56 - <5 | 4.57.6 | 5.x renames/removes APIs; `dtype` kwarg verified honoured (`torch_dtype` is deprecated) |
| TRL | 0.23 - <0.26 | 0.24.0 | DPO/ORPO/KTO trainer + config argument names probed against 0.24 |
| PEFT | 0.17.x | 0.17.1 | |
| Accelerate | 1.10.x | 1.10.1 | 2-process CPU path executed on Linux CI; multi-GPU/NCCL not executed |
| bitsandbytes | 0.45 - <0.50 | 0.49.2 (cc 7.5) | **0.50.2 pulled torch 2.15 over the pinned CUDA build and broke the install** - hence the upper bound. A100 (cc 8.0) untested |
| datasets | 3 - <5 | 4.8.5 | |
| MLflow | 2.14 - <4 | 3.18.0 (skinny, local store) | MLflow >= 3 refuses the plain file store: default is SQLite when SQLAlchemy exists, else the file store with an explicit opt-in + warning |
| FlashAttention | optional | - | only chosen when it imports, cc >= 8.0 and precision is bf16/fp16 |
| DeepSpeed / FSDP / vLLM | reserved | - | `distributed.backend: deepspeed|fsdp` is rejected with an explicit message |

## Facts discovered while validating APIs (kept because they affected the design)

* `from_pretrained(dtype=...)` works on transformers 4.57.6 (old `torch_dtype` still accepted, deprecated) - verified by test.
* `trl.DPOTrainer/ORPOTrainer/KTOTrainer` take `processing_class=` and `peft_config=`; the model must be passed *unwrapped* with a PEFT config.
* `TrainingArguments(eval_strategy=...)` (not `evaluation_strategy`).
* `torch.cuda.reset_peak_memory_stats(index)` raises "Invalid device argument" before CUDA is initialised (found on the GPU run).
* fp16 + GradScaler produces transient `grad_norm=inf` at the start of training (found on the GPU run) - the NaN guard tolerates a bounded number of those and still fails immediately on a non-finite *loss*.
* Typer >= 0.20 vendors its own click: `standalone_mode=False` *returns* `typer.Exit` codes and usage errors are not `click.ClickException`.
* `torchrun`'s static rendezvous and gloo are not usable with the PyTorch Windows wheels used here.
* Real Qwen3 chat template re-renders earlier assistant turns without `<think>` blocks - the strict prefix check rejected it, which led to the `content_anchor` loss-mask strategy.

## How to upgrade a dependency

1. Install the candidate in a fresh environment, run `finetune doctor`.
2. `pytest tests` (CPU) and `pytest -m gpu tests/hardware` (GPU) - fix API drift behind `filter_kwargs` / `dtype_kwarg_name`-style shims, not with scattered `if version` branches.
3. Update `pyproject.toml` ranges, `TESTED_RANGES` (`hardware/compat.py`), `constraints/*.txt` and this file in the same commit.
