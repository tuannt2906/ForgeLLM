# PROJECT: UNIVERSAL LLM FINE-TUNING FRAMEWORK

## 1. ROLE AND EXPECTATIONS

Act as a Principal Machine Learning Engineer, Senior LLM Engineer, and MLOps Architect.

Your mission is to design and implement a professional, reusable, extensible LLM Fine-tuning Framework.

This is an engineering framework, NOT a simple training script, NOT a notebook collection, and NOT a web application.

The framework must support multiple LLM architectures, datasets, fine-tuning algorithms, GPU configurations, and storage backends.

Primary target hardware: NVIDIA A100 80GB.

However, the framework must remain hardware-independent and must not hardcode A100-specific assumptions into its core implementation.

Engineering priorities:

1. Modular architecture.
2. Model independence.
3. Hardware independence.
4. Reproducibility.
5. Training stability.
6. GPU memory efficiency.
7. Dataset quality.
8. Experiment management.
9. Extensibility.
10. Maintainability.

## 2. PROJECT SCOPE

Build a standalone framework providing:

- Python SDK.
- Command Line Interface.
- YAML-based configuration.
- Dataset processing pipeline.
- Model registry and adapter system.
- Fine-tuning engine.
- GPU resource management.
- Experiment tracking.
- Checkpoint management.
- Evaluation engine.
- Model artifact management.
- Storage abstraction.
- Automated testing.

Do NOT build:

- Web frontend.
- REST API.
- Multi-user management.
- Job queue service.
- Kubernetes operator.
- Microservice architecture.

These may be added in future versions without changing the core framework.

## 3. TARGET HARDWARE

Primary reference environment:

NVIDIA A100 80GB.

Expected capabilities:

- CUDA acceleration.
- BF16 training.
- FP16 training.
- FP32 where appropriate.
- 4-bit quantization.
- 8-bit quantization.
- Gradient checkpointing.
- Gradient accumulation.
- LoRA.
- QLoRA.
- Full fine-tuning when resource requirements permit.

The framework must NOT assume that every model fits into 80GB VRAM.

Implement a hardware preflight subsystem.

Detect:

- CPU model and core count.
- System RAM.
- Operating system.
- Python version.
- NVIDIA GPU count.
- GPU model.
- GPU VRAM.
- CUDA version.
- Driver version.
- PyTorch version.
- Available GPU memory.
- Available disk space.

Before training:

1. Validate hardware compatibility.
2. Validate CUDA and library compatibility.
3. Inspect model requirements.
4. Estimate memory consumption where practical.
5. Validate batch size and sequence length.
6. Warn about potentially unsafe configurations.
7. Fail early when requirements cannot be satisfied.

Provide hardware profiles:

- auto
- a100_80gb
- generic_cuda
- cpu_test

Hardware profiles must be configurable.

## 4. UNIVERSAL MODEL ARCHITECTURE

Build a model abstraction layer.

Do not hardcode model-specific logic into the training engine.

Use Hugging Face AutoModel APIs when compatible.

Initial model families:

- Qwen / Qwen2 / Qwen3
- Llama
- Mistral
- Gemma
- Phi
- Falcon
- DeepSeek

Support different model architectures through registered adapters.

Architecture tiers:

Tier 1:
Decoder-only causal language models.

Tier 2:
Encoder-decoder models and models requiring specialized loading logic.

Tier 3:
Multimodal and custom architectures.

Do not claim universal compatibility without validation.

Implement:

- ModelRegistry.
- ModelAdapter interface.
- TokenizerAdapter.
- ModelLoader.
- QuantizationAdapter.
- ChatTemplateAdapter.
- ModelCapabilityRegistry.

Each model adapter should declare supported capabilities:

- Supported task types.
- Supported training methods.
- Supported precision.
- Quantization compatibility.
- LoRA target modules.
- Tokenizer requirements.
- Chat template requirements.
- Special loading requirements.

Unknown model architectures should produce a clear compatibility report.

Support:

- Hugging Face model IDs.
- Local model directories.
- Custom tokenizers.
- Custom chat templates.
- Offline loading.
- Explicit remote code configuration.

Never silently enable trust_remote_code.

## 5. FINE-TUNING ALGORITHMS

Build a pluggable training engine.

### Initial implementation

- Supervised Fine-Tuning (SFT).
- Full Fine-tuning.
- LoRA.
- QLoRA.

### Advanced implementation

- DPO.
- ORPO.
- KTO.
- Continued Pretraining.

Each algorithm must implement a common trainer interface.

Example responsibilities:

- validate_config()
- prepare_model()
- prepare_dataset()
- train()
- evaluate()
- save_checkpoint()
- resume()
- export()

Use Hugging Face TRL, PEFT, Transformers, and PyTorch as appropriate.

Do not duplicate framework functionality without a strong reason.

## 6. DATA ENGINEERING

Implement an independent dataset subsystem.

Supported formats:

- JSON.
- JSONL.
- CSV.
- Parquet.
- Hugging Face Datasets.
- Streaming datasets.

Support data sources through pluggable storage interfaces:

- Local filesystem.
- HDFS.
- S3-compatible storage.
- MinIO.
- Hugging Face Hub.

For HDFS and S3-compatible storage, keep implementation optional and isolate external dependencies.

Do not require HDFS or MinIO to run the framework.

### Standard dataset formats

Instruction:

{
  "instruction": "...",
  "input": "...",
  "output": "..."
}

Prompt-completion:

{
  "prompt": "...",
  "completion": "..."
}

Chat:

{
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
}

Preference:

{
  "prompt": "...",
  "chosen": "...",
  "rejected": "..."
}

Implement:

- Schema validation.
- Null detection.
- Empty record detection.
- Duplicate detection.
- Data normalization.
- Invalid record filtering.
- Configurable data quality rules.
- Train/validation/test splitting.
- Tokenization.
- Chat template application.
- Sequence length statistics.
- Dataset fingerprinting.
- Dataset version metadata.

Never silently discard records.

Generate a dataset quality report including:

- Total samples.
- Valid samples.
- Invalid samples.
- Duplicate samples.
- Rejection reasons.
- Token distribution.
- Average token length.
- Maximum token length.
- Length percentiles.
- Estimated dataset size.

Support chunk-based processing and streaming for large datasets.

Avoid loading entire datasets into RAM unnecessarily.

## 7. TOKENIZATION ENGINE

Implement a dedicated tokenization subsystem.

Responsibilities:

- Tokenizer loading.
- Chat template application.
- Special token validation.
- Padding configuration.
- Truncation strategy.
- Sequence packing where appropriate.
- Maximum sequence length validation.
- Token length statistics.
- Tokenization caching.

Support different model tokenizers.

Do not assume every model uses the same chat template.

Ensure training labels and loss masking are correct.

For chat SFT, support configurable assistant-only loss masking.

Test EOS, BOS, padding, truncation, and attention mask behavior.

## 8. TRAINING ENGINE

Build an independent and extensible training engine.

All training parameters must be configuration-driven.

Support:

- Learning rate.
- Epochs.
- Per-device batch size.
- Gradient accumulation.
- Gradient checkpointing.
- Warmup.
- Weight decay.
- LR scheduler.
- Maximum sequence length.
- Mixed precision.
- Optimizer.
- Gradient clipping.
- Evaluation strategy.
- Checkpoint strategy.
- Logging interval.
- Random seed.
- Early stopping.

Implement:

- Training lifecycle management.
- Training callbacks.
- Periodic checkpointing.
- Resume from checkpoint.
- Best checkpoint tracking.
- Training progress monitoring.
- Loss monitoring.
- NaN/Inf detection.
- Graceful interruption handling.
- GPU memory monitoring.
- Training failure reporting.

Training must be restartable when possible.

Separate model preparation, dataset preparation, trainer implementation, and experiment orchestration.

## 9. GPU OPTIMIZATION

Implement configurable GPU optimization.

Support:

- BF16.
- FP16.
- FP32.
- 4-bit quantization.
- 8-bit quantization.
- Gradient checkpointing.
- Gradient accumulation.
- FlashAttention when compatible.
- Efficient optimizers where compatible.
- Memory-efficient attention backends.

A100 reference profile should prefer BF16 when the selected model and operations support it.

For QLoRA, expose:

- NF4.
- Double quantization.
- Compute dtype.
- LoRA rank.
- LoRA alpha.
- LoRA dropout.
- Target modules.

Do not force FlashAttention or optional CUDA extensions.

Automatically select a compatible attention backend or fail with an informative message.

Never hide CUDA OOM errors.

Provide diagnostic information when OOM occurs.

## 10. DISTRIBUTED TRAINING

Design an optional distributed backend.

Initial support:

- Single GPU.
- Multi-GPU through Accelerate.

Future support:

- DeepSpeed ZeRO.
- PyTorch FSDP.

Keep distributed training separate from the core trainer interface.

Do not make distributed dependencies mandatory.

Ensure checkpoints and experiment metadata remain compatible with distributed training.

## 11. EXPERIMENT MANAGEMENT

Every training run must have a unique run ID.

Track:

- Run ID.
- Experiment name.
- Model ID.
- Model revision.
- Dataset fingerprint.
- Dataset version.
- Training configuration.
- Hardware profile.
- GPU information.
- Software versions.
- Git commit when available.
- Start time.
- End time.
- Duration.
- Training loss.
- Evaluation loss.
- Evaluation metrics.
- Checkpoint paths.
- Artifact paths.

Use MLflow as the initial experiment tracking backend.

Implement a tracking abstraction so other backends can be added.

An experiment must be reproducible using its recorded configuration and metadata.

## 12. EVALUATION ENGINE

Build evaluation as an independent subsystem.

Support:

- Evaluation loss.
- Perplexity where mathematically meaningful.
- Text generation.
- Configurable benchmark datasets.
- Before/after fine-tuning comparisons.
- Sample-based qualitative evaluation.
- JSON reports.

Evaluation requirements:

- Keep evaluation data isolated from training.
- Avoid test data leakage.
- Use reproducible generation settings.
- Support configurable generation parameters.
- Track evaluation dataset fingerprints.

Generate a structured evaluation report.

Do not claim that training loss reduction proves model improvement.

## 13. CHECKPOINT AND ARTIFACT MANAGEMENT

Support:

- Periodic checkpoints.
- Best checkpoint.
- Last checkpoint.
- Resume metadata.
- LoRA adapter export.
- Merged model export.
- Tokenizer export.
- Training configuration export.
- Model metadata.
- Artifact versioning.

Implement configurable retention policies.

Never automatically delete important checkpoints without explicit configuration.

Support local and object-storage artifact backends.

Ensure model export does not silently lose tokenizer configuration or model metadata.

## 14. STORAGE ABSTRACTION

Create a common StorageBackend interface.

Implement:

- LocalStorageBackend.
- S3StorageBackend.
- HDFSStorageBackend as optional integration.

Storage interface should support:

- exists()
- list()
- read()
- write()
- copy()
- delete()
- get_metadata()

Use suitable libraries for each backend.

Do not assume object storage supports normal filesystem rename semantics.

Implement safe checkpoint uploads using temporary objects and completion metadata where appropriate.

Do not place cloud credentials in YAML or source code.

Use environment variables or supported credential providers.

## 15. CONFIGURATION SYSTEM

Use YAML + Pydantic.

Separate configurations into:

- ModelConfig.
- DatasetConfig.
- TokenizerConfig.
- TrainingConfig.
- LoRAConfig.
- QuantizationConfig.
- HardwareConfig.
- DistributedConfig.
- EvaluationConfig.
- StorageConfig.
- ExperimentConfig.

Validate the entire configuration before initializing GPU resources.

Provide clear validation errors.

Example configuration:

experiment:
  name: qwen_sft_a100
  seed: 42

hardware:
  profile: a100_80gb
  precision: bf16

model:
  name_or_path: Qwen/Qwen3-8B
  revision: main
  trust_remote_code: false

dataset:
  train_path: data/train.jsonl
  validation_path: data/validation.jsonl
  format: chat
  max_seq_length: 4096

training:
  method: qlora
  epochs: 3
  learning_rate: 0.0002
  per_device_train_batch_size: 1
  gradient_accumulation_steps: 16
  gradient_checkpointing: true

lora:
  r: 16
  alpha: 32
  dropout: 0.05

quantization:
  enabled: true
  bits: 4
  quant_type: nf4
  double_quant: true

tracking:
  backend: mlflow
  experiment_name: qwen_sft

output:
  directory: outputs/qwen_sft
  save_strategy: steps
  save_steps: 200

This is an example only. Validate actual model, GPU, sequence length, and training method compatibility.

## 16. CLI AND PYTHON SDK

Provide a professional CLI.

Commands:

finetune doctor

finetune inspect-model --model MODEL_ID

finetune validate-data --config CONFIG

finetune prepare-data --config CONFIG

finetune train --config CONFIG

finetune evaluate --run-id RUN_ID

finetune resume --run-id RUN_ID

finetune export --run-id RUN_ID --format adapter

finetune inspect-run --run-id RUN_ID

finetune list-runs

finetune benchmark --config CONFIG

CLI requirements:

- Clear progress output.
- Structured logging.
- Useful error messages.
- Correct exit codes.
- Config validation.
- Run ID reporting.
- No hidden configuration defaults.

Also expose a Python SDK for programmatic usage.

## 17. PROJECT DIRECTORY

Use this as the initial architecture:

universal-llm-finetune/
│
├── configs/
│   ├── hardware/
│   ├── models/
│   ├── datasets/
│   ├── training/
│   ├── evaluation/
│   └── experiments/
│
├── src/
│   └── finetune/
│       ├── cli/
│       ├── core/
│       ├── config/
│       ├── hardware/
│       ├── models/
│       │   ├── registry/
│       │   ├── adapters/
│       │   ├── loaders/
│       │   └── quantization/
│       ├── data/
│       │   ├── ingestion/
│       │   ├── validation/
│       │   ├── processing/
│       │   ├── tokenization/
│       │   └── storage/
│       ├── trainers/
│       │   ├── base/
│       │   ├── sft/
│       │   ├── full_finetuning/
│       │   ├── lora/
│       │   ├── qlora/
│       │   └── preference/
│       ├── distributed/
│       ├── evaluation/
│       ├── experiments/
│       ├── checkpoints/
│       ├── artifacts/
│       ├── monitoring/
│       ├── callbacks/
│       └── utils/
│
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── hardware/
│   └── fixtures/
│
├── examples/
│
├── scripts/
│
├── docs/
│   ├── architecture/
│   ├── installation/
│   ├── configuration/
│   ├── training/
│   └── troubleshooting/
│
├── docker/
│
├── pyproject.toml
├── Makefile
├── Dockerfile
├── .env.example
├── .gitignore
├── README.md
└── CHANGELOG.md

You may adjust this structure when justified by actual engineering requirements.

## 18. DEPENDENCY MANAGEMENT

Use a modern Python packaging approach.

Preferred stack:

Core:
- Python 3.11+
- PyTorch
- Transformers
- Tokenizers
- Pydantic
- PyYAML
- Typer
- Rich

Training:
- TRL
- PEFT
- Accelerate
- BitsAndBytes

Data:
- Datasets
- PyArrow
- Pandas

Tracking:
- MLflow

Storage:
- fsspec
- boto3
- s3fs
- Optional HDFS integration

Monitoring:
- psutil
- pynvml or an actively maintained NVIDIA monitoring interface

Development:
- Pytest
- Ruff
- MyPy

Optional:
- DeepSpeed
- FlashAttention
- vLLM
- FSDP integrations

Do not install every optional package by default.

Create optional dependency groups.

Pin a tested dependency set.

Maintain a compatibility matrix for:
- Python.
- PyTorch.
- CUDA.
- Transformers.
- TRL.
- PEFT.
- BitsAndBytes.
- Accelerate.

Do not blindly use the latest version of every dependency.

Validate APIs against the installed versions.

## 19. TESTING REQUIREMENTS

The framework must be testable without an NVIDIA GPU.

Unit tests:

- Config validation.
- Model registry.
- Storage interfaces.
- Dataset validation.
- Dataset transformations.
- Tokenization.
- Trainer interfaces.
- Experiment metadata.
- Artifact metadata.

Integration tests:

- Tiny local model.
- Tiny synthetic dataset.
- One training step.
- Checkpoint saving.
- Resume.
- Evaluation.
- Export.

Hardware tests:

- CUDA detection.
- BF16 capability.
- Quantization compatibility.
- GPU memory reporting.
- Single-GPU smoke test.

Never require downloading a multi-billion parameter model to run the standard test suite.

Separate CPU tests from GPU integration tests.

## 20. DEVELOPMENT ROADMAP

Implement in strict stages.

### Phase 0: Environment and Architecture

- Inspect existing repository.
- Inspect operating system.
- Inspect Python.
- Inspect CUDA.
- Inspect GPU.
- Inspect available storage.
- Design architecture.
- Define interfaces.
- Create dependency compatibility matrix.
- Identify risks.

Deliverable: Architecture design document.

### Phase 1: Core Framework

- Package structure.
- Configuration system.
- CLI.
- Logging.
- Error handling.
- Hardware detection.
- Preflight validation.

Deliverable: Working framework skeleton.

### Phase 2: Data Engine

- Storage abstraction.
- JSONL reader.
- Parquet reader.
- Dataset validation.
- Dataset processing.
- Tokenization.
- Dataset reports.

Deliverable: Complete data preparation pipeline.

### Phase 3: Model Engine

- Model registry.
- Model adapters.
- Model loading.
- Tokenizer loading.
- Quantization.
- Model capability validation.

Deliverable: Model-agnostic loading subsystem.

### Phase 4: Training Engine

- SFT.
- LoRA.
- QLoRA.
- Full fine-tuning.
- Checkpointing.
- Resume.
- GPU monitoring.

Deliverable: Working training engine.

### Phase 5: Experiment and Artifact Management

- MLflow integration.
- Run metadata.
- Checkpoint retention.
- Adapter export.
- Model merging.
- Artifact versioning.

Deliverable: Reproducible experiment lifecycle.

### Phase 6: Evaluation

- Evaluation loss.
- Perplexity.
- Generation evaluation.
- Benchmarking.
- Before/after comparison.

Deliverable: Evaluation subsystem.

### Phase 7: Advanced Training

- DPO.
- ORPO.
- KTO.
- Continued Pretraining.
- Optional distributed backends.

Deliverable: Extensible post-training engine.

### Phase 8: Production Hardening

- Performance profiling.
- Memory profiling.
- Failure recovery.
- Comprehensive tests.
- Docker environment.
- Documentation.
- Example configurations.

Deliverable: Version 1.0.

## 21. STRICT DEVELOPMENT RULES

1. Do not generate the entire codebase in one response.
2. Start by inspecting the repository.
3. Do not overwrite existing files without inspection.
4. Do not make assumptions about the actual server environment.
5. Separate core code from optional integrations.
6. Keep modules small and focused.
7. Use type hints.
8. Use structured logging.
9. Handle exceptions explicitly.
10. Do not silently discard data.
11. Do not hide GPU errors.
12. Avoid unnecessary abstraction.
13. Do not create microservices.
14. Do not implement a frontend.
15. Do not introduce unnecessary dependencies.
16. Write tests alongside implementation.
17. Keep documentation updated.
18. Never claim a test passed without actually executing it.
19. Never claim a model is supported without compatibility validation.
20. Maintain backward compatibility for configuration schemas where practical.

## 22. FIRST TASK

Start with Phase 0 only.

Do not immediately write the training engine.

First:

1. Inspect the current repository and runtime environment.
2. Identify hardware and software constraints.
3. Propose the complete architecture.
4. Explain each module's responsibility.
5. Define interfaces between subsystems.
6. Propose the dependency matrix.
7. Identify risks and technical limitations.
8. Propose the implementation roadmap.
9. Define measurable acceptance criteria for each phase.

Produce:

- docs/architecture/SYSTEM_DESIGN.md
- docs/architecture/DEPENDENCY_MATRIX.md
- docs/architecture/IMPLEMENTATION_ROADMAP.md
- docs/architecture/TECHNICAL_DECISIONS.md

Wait for architecture approval before implementing Phase 1.

The final goal is a professional, reusable, model-agnostic LLM Fine-tuning Framework that can run efficiently on NVIDIA A100 80GB while remaining extensible to other GPU hardware and LLM architectures.