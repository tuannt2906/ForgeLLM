# Installation

## Requirements

- Python **3.11+** (tested: 3.11.9)
- For GPU training: an NVIDIA driver and a **CUDA build of PyTorch**. The framework never assumes a CUDA version:
  `finetune doctor` reports what it finds, and the preflight refuses to start when the setup cannot satisfy the config.

## Extras

| Extra | Adds | Needed for |
|---|---|---|
| *(core)* | pydantic, pyyaml, typer, rich, psutil, numpy | config validation, `doctor`, CLI shell |
| `train` | torch, transformers, tokenizers, trl, peft, accelerate, datasets, pyarrow, pandas, safetensors | training, evaluation, `inspect-model`, `validate-data` with token statistics |
| `data` | pyarrow, pandas, datasets | data pipeline without the training stack |
| `quant` | bitsandbytes | QLoRA, 8-bit optimizers, 8-bit loading |
| `nvml` | nvidia-ml-py | GPU detection without creating a CUDA context |
| `tracking` | mlflow | `tracking.backend: mlflow` (the full package includes SQLAlchemy for the SQLite backend) |
| `s3` / `hdfs` | boto3 / pyarrow | S3-compatible storage / HDFS |
| `flash`, `deepspeed` | flash-attn, deepspeed | optional (DeepSpeed is not wired in v0.1) |
| `dev` | pytest, ruff, mypy, type stubs | development |

Nothing optional is installed by default. Missing optional packages produce a message such as
`quantization requires the optional package 'bitsandbytes'. Install it with: pip install 'forgellm[quant]'`.

## Linux + NVIDIA GPU (A100 reference)

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126      # match your driver
pip install -c constraints/target-a100-linux-cuda.txt -e ".[train,data,quant,nvml,tracking,s3,dev]"
finetune doctor
pytest -m gpu tests/hardware -rs            # CUDA detection, bf16, memory reporting, bitsandbytes, 1-GPU smoke (+QLoRA)
```

`constraints/target-a100-linux-cuda.txt` is an **untested target set** - run the GPU tests and pin what passes.
FlashAttention is optional (`pip install flash-attn --no-build-isolation`, compiled against the installed torch); with
`hardware.attention: auto` it is only selected when it imports, the GPU has compute capability >= 8.0 and the precision is
bf16/fp16; otherwise `sdpa` is used. An explicit `flash_attention_2` that cannot be satisfied fails with the reason.

## Windows

Everything except CUDA-only features works with the CPU wheel of PyTorch (`pip install -e ".[train,dev]"`). Notes:

- All files are read/written as UTF-8; console output is switched to UTF-8 with replacement (cp1252 pipes are safe).
- DataLoader workers default to `0`.
- Multi-process (`torchrun`) training requires gloo/NCCL support that PyTorch's Windows CPU wheel does not provide
  (no libuv in the elastic launcher). Use Linux for multi-GPU.
- bitsandbytes on Windows needs a CUDA PyTorch build and a recent bitsandbytes (see its docs).

## Docker

`Dockerfile` (CUDA 12.6 runtime) is provided but **was not built or run** in the development environment. Credentials are
never baked in: pass `HF_TOKEN`, `AWS_*`, `MLFLOW_*` as environment variables.
`docker/compose.yaml` starts an optional MLflow server + MinIO for development.

## Offline use

Set `model.local_files_only: true` (and `HF_HUB_OFFLINE=1`) and point `model.name_or_path` at a local directory. The test
suite runs entirely offline against tiny local models (`scripts/make_tiny_model.py`).

## Verify the installation

```bash
finetune doctor                              # hardware + library ranges
make tiny-model && make demo                 # a complete CPU run, no downloads
make test                                    # 190+ tests, CPU, offline
```

## Disk footprint (what a full setup really costs)

Measured on the development machine while building and validating this repository:

| Item | Size | Location | Needed? |
|---|---:|---|---|
| Project virtual environment (`.venv`, CPU PyTorch 1.3 GB inside) | ~2.1 GB | `<repo>/.venv` (git-ignored) | yes, per environment |
| pip download cache (includes the 2.9 GB CUDA PyTorch wheel) | ~3.4 GB | `pip cache dir` (for Microsoft-Store Python: under `%LOCALAPPDATA%\Packages\PythonSoftwareFoundation...\LocalCache`) | no - `pip cache purge` |
| Hugging Face cache (`Qwen/Qwen3-0.6B` weights 1.5 GB + Qwen3-8B config/tokenizer) | ~1.5 GB | `%USERPROFILE%\.cache\huggingface` | no - re-downloaded on demand |
| pytest temp directories | ~0.06 GB | `%TEMP%\pytest-of-<user>` | no |
| A temporary CUDA environment (PyTorch cu126 ≈ 5 GB installed) | ~5 GB while it existed | removed after the GPU tests | no |
| Repository itself (source, docs, tests) | ~1 MB | | |

Reclaim space safely: `pip cache purge`, delete `%USERPROFILE%\.cache\huggingface\hub\models--Qwen--*`, `rm -rf runs outputs .forgellm_cache models_local`.
Real training adds checkpoints (`output.directory`; set `output.retention.keep_last`) and prepared-data caches (`dataset.cache_dir`).
