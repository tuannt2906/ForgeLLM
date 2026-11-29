# ForgeLLM training image (CUDA 12.6 runtime). NOT BUILT/VALIDATED in the development environment:
# build and run `finetune doctor` + `make test-gpu` on the target A100 host before relying on it.
#
#   docker build -t forgellm:0.1.0 .
#   docker run --gpus all --rm -it \
#     -v $PWD/data:/workspace/data -v $PWD/outputs:/workspace/outputs -v $PWD/runs:/workspace/runs \
#     -e HF_TOKEN -e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY \
#     forgellm:0.1.0 train --config configs/experiments/qwen3_8b_qlora_a100.yaml
FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/workspace/.cache/hf \
    FORGELLM_RUNS_DIR=/workspace/runs

RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common curl git ca-certificates build-essential \
    && add-apt-repository -y ppa:deadsnakes/ppa && apt-get update \
    && apt-get install -y --no-install-recommends python3.11 python3.11-venv python3.11-dev \
    && rm -rf /var/lib/apt/lists/*

RUN python3.11 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

WORKDIR /workspace
COPY pyproject.toml README.md ./
COPY constraints ./constraints
COPY src ./src

# CUDA build of PyTorch (matches the base image), then the framework with pinned, tested libraries.
RUN pip install --upgrade pip \
    && pip install "torch==2.8.0" --index-url https://download.pytorch.org/whl/cu126 \
    && pip install -c constraints/target-a100-linux-cuda.txt ".[train,data,quant,nvml,tracking,s3]"

COPY configs ./configs
COPY examples ./examples
COPY scripts ./scripts

# FlashAttention is optional and must be compiled against the installed torch; enable it explicitly:
#   docker build --build-arg WITH_FLASH=1 ...
ARG WITH_FLASH=0
RUN if [ "$WITH_FLASH" = "1" ]; then pip install flash-attn --no-build-isolation; fi

# credentials are NEVER baked into the image: pass them as environment variables at run time
ENTRYPOINT ["finetune"]
CMD ["doctor"]
