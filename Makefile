PY ?= python
VENV ?= .venv
BIN := $(VENV)/bin
ifeq ($(OS),Windows_NT)
BIN := $(VENV)/Scripts
endif

.PHONY: help venv install install-dev lint type test test-unit test-integration test-gpu test-slow doctor demo tiny-model clean docker-build

help:            ## list targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | sed 's/:.*##/ -/'

venv:            ## create the virtual environment
	$(PY) -m venv $(VENV)

install: venv    ## install the framework with the training stack (CPU or whatever torch is present)
	$(BIN)/python -m pip install -U pip
	$(BIN)/python -m pip install -e ".[train,data,tracking]"

install-dev: install  ## + dev tools
	$(BIN)/python -m pip install -e ".[dev]"

lint:            ## ruff
	$(BIN)/ruff check src tests

type:            ## mypy
	$(BIN)/python -m mypy

test:            ## CPU test-suite (offline; GPU tests are skipped automatically)
	HF_HUB_OFFLINE=1 $(BIN)/python -m pytest tests -q

test-unit:
	HF_HUB_OFFLINE=1 $(BIN)/python -m pytest tests/unit -q

test-integration:
	HF_HUB_OFFLINE=1 $(BIN)/python -m pytest tests/integration -q

test-gpu:        ## requires CUDA-enabled PyTorch and an NVIDIA GPU
	$(BIN)/python -m pytest -m gpu tests/hardware -q -rs

test-slow:       ## includes the 2-process distributed test (Linux)
	HF_HUB_OFFLINE=1 $(BIN)/python -m pytest -m slow tests -q -rs

doctor:
	$(BIN)/finetune doctor

tiny-model:      ## tiny random model + demo data for CPU demos
	$(BIN)/python scripts/make_tiny_model.py --out models_local/tiny-llama --data-dir examples/tiny_cpu/data

demo: tiny-model ## end-to-end CPU demo
	$(BIN)/finetune train --config examples/tiny_cpu/sft_lora.yaml

docker-build:
	docker build -t forgellm:0.2.0 .

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist *.egg-info runs outputs .forgellm_cache
