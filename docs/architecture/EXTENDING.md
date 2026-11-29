# Extending ForgeLLM

## A new model family (usually no code)

Capabilities are data. For a decoder-only model that transformers supports, declare it:

```python
from forgellm.models import ModelAdapter, ModelCapabilities, default_registry

caps = ModelCapabilities(
    family="mymodel", display_name="MyModel", model_types=["mymodel"],        # HF config.model_type
    lora_target_modules=["q_proj", "v_proj"], recommended_attention="sdpa",
    remote_code="never",
)
default_registry().register(ModelAdapter(caps))
```

Ship it as a plugin: expose a callable returning a `ModelAdapter` (or a list) under the entry-point group
`forgellm.model_adapters` in your package's `pyproject.toml`. Subclass `ModelAdapter` only when behaviour differs
(`loading_kwargs`, `resolve_lora_targets`, `check_compatibility`, `tokenizer_warnings`).

**Validate before you trust it:** `finetune inspect-model --model <id> --validate` (structure, LoRA targets, memory estimates) and a
short `finetune train` smoke run. Add your family to `forgellm.testing.FAMILY_KWARGS` to get the tiny-config forward/backward/LoRA test.

## A new training objective

Implement `forgellm.trainers.base.Trainer` (`validate_config`, `prepare_model`, `prepare_dataset`, `train`, `evaluate`,
`save_checkpoint`, `export`; `resume` is inherited) - subclass `HFTrainerBase` to reuse arguments/callbacks/checkpointing - then
`register_trainer("myobjective", MyTrainer)`. The objective name must also be added to `config.training.Objective` and
`config.root.OBJECTIVE_FORMATS`.

## A new storage backend

Implement `forgellm.storage.base.StorageBackend` (`exists, list, open_read, write, copy, delete, get_metadata`) with *keys relative to the
backend root*; do not assume rename. Teach `storage.factory._remote_backend` the URI scheme. Directory publication
(`publish_directory`) then works unchanged. Never accept credentials as parameters; use the provider's environment/credential chain.

## A new experiment tracker

Implement `forgellm.experiments.trackers.base.Tracker` and add it to `build_tracker`. Trackers are mirrors of the local run store: a failing
mirror logs a warning and never aborts training.

## A new distributed backend

Implement `forgellm.distributed.DistributedBackend` (`validate`, `training_args`) and extend `build_backend` + the `distributed.backend`
literal. Keep rank-zero side effects behind `dist.is_main`; the engine already gates run-state writes, evaluation and export.
