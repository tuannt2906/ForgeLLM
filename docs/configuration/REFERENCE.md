# Configuration reference

*Generated from the Pydantic schema by `scripts/gen_config_reference.py` - do not edit by hand.*

Unknown keys are rejected. Cross-section rules (e.g. `qlora` requires `quantization.enabled`) are checked at load time,
before any GPU or model access. Print the fully resolved config with `finetune show-config -c FILE`.

## `experiment`

| key | type | default | description |
|---|---|---|---|
| `name` | `str` | **required** |  |
| `seed` | `int` | `42` |  |
| `description` | `str \| None` | `None` |  |
| `tags` | `dict[str, str]` | `{}` |  |

## `hardware`

| key | type | default | description |
|---|---|---|---|
| `profile` | `str` | `'auto'` | auto \| a100_80gb \| generic_cuda \| cpu_test \| custom name |
| `profile_path` | `str \| None` | `None` | YAML file defining/overriding a profile |
| `precision` | `auto \| bf16 \| fp16 \| fp32` | `'auto'` |  |
| `attention` | `auto \| flash_attention_2 \| sdpa \| eager` | `'auto'` |  |
| `device` | `auto \| cuda \| cpu` | `'auto'` |  |
| `gpu_ids` | `list[int] \| None` | `None` |  |
| `memory_check` | `enforce \| warn \| off` | `'enforce'` | enforce: fail when the estimate exceeds free VRAM |
| `min_free_disk_gb` | `float` | `2.0` |  |

## `model`

| key | type | default | description |
|---|---|---|---|
| `name_or_path` | `str` | **required** | HF model id or local directory |
| `revision` | `str \| None` | `None` | Branch, tag or commit hash (pin for reproducibility) |
| `trust_remote_code` | `bool` | `False` |  |
| `local_files_only` | `bool` | `False` | Offline loading (never touch the network) |
| `cache_dir` | `str \| None` | `None` |  |
| `load_dtype` | `auto \| fp32 \| bf16 \| fp16` | `'auto'` | Stored weight dtype. auto: bf16/fp16 for frozen bases, fp32 master weights for fp16 full FT |
| `adapter` | `str \| None` | `None` | Force a registered model adapter family |
| `device_map` | `single \| auto` | `'single'` | single: one device per process; auto: shard layers over GPUs |

## `tokenizer`

| key | type | default | description |
|---|---|---|---|
| `name_or_path` | `str \| None` | `None` | Defaults to model.name_or_path |
| `revision` | `str \| None` | `None` |  |
| `trust_remote_code` | `bool` | `False` |  |
| `chat_template` | `str \| None` | `None` | Inline Jinja template or builtin alias ('chatml'); None = use the tokenizer's own |
| `chat_template_file` | `str \| None` | `None` |  |
| `padding_side` | `left \| right` | `'right'` |  |
| `pad_token` | `str \| None` | `None` |  |
| `pad_token_fallback` | `eos \| unk \| error` | `'eos'` |  |
| `add_eos` | `bool` | `True` | Append EOS in plain-text (non-chat) encoding |
| `add_bos` | `auto \| always \| never` | `'auto'` |  |
| `assistant_mask` | `auto \| template_diff \| content_anchor \| generation_markers` | `'auto'` | auto: generation markers if the template has them, else template_diff, else content_anchor fallback |

## `dataset`

| key | type | default | description |
|---|---|---|---|
| `format` | `chat \| instruction \| prompt_completion \| preference \| kto \| text` | **required** |  |
| `train_path` | `str` | **required** | Path or URI: local, s3://, hdfs://, hf://org/name[:split] |
| `validation_path` | `str \| None` | `None` |  |
| `test_path` | `str \| None` | `None` |  |
| `file_format` | `auto \| json \| jsonl \| csv \| parquet` | `'auto'` |  |
| `column_mapping` | `dict[str, str]` | `{}` | source column -> canonical field |
| `max_seq_length` | `int` | `2048` |  |
| `truncation` | `right \| left \| drop \| error` | `'right'` |  |
| `loss_masking` | `assistant_only \| all_tokens` | `'assistant_only'` |  |
| `packing` | `bool` | `False` |  |
| `prompt_mode` | `chat_template \| plain` | `'chat_template'` | How instruction / prompt_completion records are rendered |
| `plain_template_with_input` | `str` | `'### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n'` |  |
| `plain_template_no_input` | `str` | `'### Instruction:\n{instruction}\n\n### Response:\n'` |  |
| `validation_split` | `float` | `0.0` |  |
| `test_split` | `float` | `0.0` |  |
| `split_seed` | `int \| None` | `None` | Defaults to experiment.seed |
| `streaming` | `bool` | `False` |  |
| `chunk_size` | `int` | `5000` |  |
| `max_samples` | `int \| None` | `None` | Debug cap per split |
| `cache_dir` | `str` | `'.forgellm_cache/data'` |  |
| `version` | `str \| None` | `None` | User-supplied dataset version label |
| `hf_revision` | `str \| None` | `None` |  |
| `hf_config_name` | `str \| None` | `None` |  |
| `quality` | section | *(see below)* | |

### `dataset.quality`

| key | type | default | description |
|---|---|---|---|
| `strip_whitespace` | `bool` | `True` |  |
| `unicode_normalization` | `none \| NFC \| NFKC` | `'NFC'` |  |
| `normalize_newlines` | `bool` | `True` |  |
| `min_chars` | `int` | `1` | Minimum chars of each required text field |
| `max_chars` | `int \| None` | `None` |  |
| `dedup` | `none \| exact \| normalized` | `'exact'` |  |
| `max_invalid_fraction` | `float` | `0.05` |  |
| `min_valid_records` | `int` | `1` |  |
| `allowed_roles` | `list[str]` | `['system', 'user', 'assistant', 'tool']` |  |
| `require_assistant_reply` | `bool` | `True` |  |
| `min_tokens` | `int \| None` | `None` |  |
| `on_fully_masked` | `drop \| keep \| error` | `'drop'` |  |
| `leakage_policy` | `error \| warn \| remove_from_train` | `'error'` |  |

## `training`

| key | type | default | description |
|---|---|---|---|
| `objective` | `sft \| cpt \| dpo \| orpo \| kto` | `'sft'` |  |
| `method` | `full \| lora \| qlora` | **required** |  |
| `epochs` | `float` | `3.0` |  |
| `max_steps` | `int \| None` | `None` | Overrides epochs when set |
| `learning_rate` | `float` | **required** |  |
| `per_device_train_batch_size` | `int` | `1` |  |
| `per_device_eval_batch_size` | `int \| None` | `None` |  |
| `gradient_accumulation_steps` | `int` | `1` |  |
| `gradient_checkpointing` | `bool` | `False` |  |
| `warmup_ratio` | `float` | `0.03` |  |
| `warmup_steps` | `int \| None` | `None` | Overrides warmup_ratio when set |
| `weight_decay` | `float` | `0.0` |  |
| `lr_scheduler` | `linear \| cosine \| cosine_with_restarts \| polynomial \| constant \| constant_with_warmup \| inverse_sqrt` | `'cosine'` |  |
| `optimizer` | `str` | `'adamw_torch'` |  |
| `max_grad_norm` | `float` | `1.0` |  |
| `eval_strategy` | `no \| steps \| epoch` | `'no'` |  |
| `eval_steps` | `int \| None` | `None` |  |
| `logging_steps` | `int` | `10` |  |
| `early_stopping` | section | *(see below)* | |
| `preference` | section | *(see below)* | |
| `dataloader_num_workers` | `int` | `0` |  |
| `stop_on_nonfinite` | `bool` | `True` |  |
| `deterministic` | `bool` | `False` |  |
| `group_by_length` | `bool` | `False` |  |

### `training.early_stopping`

| key | type | default | description |
|---|---|---|---|
| `enabled` | `bool` | `False` |  |
| `patience` | `int` | `3` |  |
| `threshold` | `float` | `0.0` |  |
| `metric` | `str` | `'eval_loss'` |  |
| `greater_is_better` | `bool` | `False` |  |

### `training.preference`

| key | type | default | description |
|---|---|---|---|
| `beta` | `float` | `0.1` |  |
| `loss_type` | `str \| None` | `None` | TRL loss variant (DPO/KTO); None = TRL default |
| `max_prompt_length` | `int \| None` | `None` |  |
| `label_smoothing` | `float` | `0.0` |  |
| `desirable_weight` | `float` | `1.0` |  |
| `undesirable_weight` | `float` | `1.0` |  |
| `precompute_ref_log_probs` | `bool` | `False` |  |

## `lora`

| key | type | default | description |
|---|---|---|---|
| `r` | `int` | `16` |  |
| `alpha` | `int` | `32` |  |
| `dropout` | `float` | `0.05` |  |
| `target_modules` | `list[str] \| auto` | `'auto'` |  |
| `bias` | `none \| all \| lora_only` | `'none'` |  |
| `use_rslora` | `bool` | `False` |  |
| `use_dora` | `bool` | `False` |  |
| `modules_to_save` | `list[str] \| None` | `None` |  |

## `quantization`

| key | type | default | description |
|---|---|---|---|
| `enabled` | `bool` | `False` |  |
| `bits` | `4 \| 8` | `4` |  |
| `quant_type` | `nf4 \| fp4` | `'nf4'` |  |
| `double_quant` | `bool` | `True` |  |
| `compute_dtype` | `auto \| bf16 \| fp16 \| fp32` | `'auto'` |  |
| `skip_modules` | `list[str]` | `[]` | Module names kept unquantized |

## `distributed`

| key | type | default | description |
|---|---|---|---|
| `backend` | `none \| accelerate \| deepspeed \| fsdp` | `'none'` |  |
| `ddp_find_unused_parameters` | `bool` | `False` |  |
| `ddp_timeout_s` | `int` | `1800` |  |

## `evaluation`

| key | type | default | description |
|---|---|---|---|
| `enabled` | `bool` | `True` |  |
| `use_splits` | `list[validation \| test]` | `['validation', 'test']` |  |
| `datasets` | `list[EvalDatasetConfig]` | `[]` |  |
| `generation` | section | *(see below)* | |
| `num_samples` | `int` | `5` | Qualitative samples per evaluation set |
| `generation_prompts` | `list[str]` | `[]` |  |
| `compare_with_base` | `bool` | `True` |  |
| `batch_size` | `int` | `4` |  |
| `max_eval_samples` | `int \| None` | `None` |  |

### `evaluation.generation`

| key | type | default | description |
|---|---|---|---|
| `max_new_tokens` | `int` | `128` |  |
| `do_sample` | `bool` | `False` |  |
| `temperature` | `float` | `1.0` |  |
| `top_p` | `float` | `1.0` |  |
| `top_k` | `int` | `50` |  |
| `num_beams` | `int` | `1` |  |
| `repetition_penalty` | `float` | `1.0` |  |
| `seed` | `int` | `0` |  |

## `storage`

| key | type | default | description |
|---|---|---|---|
| `artifact_uri` | `str \| None` | `None` | e.g. s3://bucket/prefix, hdfs://nn/path, file:///x |
| `endpoint_url` | `str \| None` | `None` | S3-compatible endpoint (MinIO) |
| `region` | `str \| None` | `None` |  |
| `profile` | `str \| None` | `None` | AWS shared-credentials profile name (not a secret) |
| `addressing_style` | `auto \| path \| virtual` | `'auto'` |  |
| `verify_ssl` | `bool` | `True` |  |
| `upload_checkpoints` | `bool` | `False` |  |
| `upload_artifacts` | `bool` | `True` |  |

## `tracking`

| key | type | default | description |
|---|---|---|---|
| `backend` | `none \| mlflow` | `'none'` |  |
| `experiment_name` | `str \| None` | `None` |  |
| `tracking_uri` | `str \| None` | `None` | MLflow URI; falls back to $MLFLOW_TRACKING_URI, then <output.directory>/mlruns |
| `log_artifacts` | `bool` | `False` |  |

## `output`

| key | type | default | description |
|---|---|---|---|
| `directory` | `str` | **required** |  |
| `save_strategy` | `steps \| epoch \| no` | `'steps'` |  |
| `save_steps` | `int \| None` | `None` |  |
| `retention` | section | *(see below)* | |
| `save_optimizer_state` | `bool` | `True` |  |
| `export_on_finish` | `list[adapter \| merged \| full]` | `[]` |  |

### `output.retention`

| key | type | default | description |
|---|---|---|---|
| `keep_last` | `int \| None` | `None` | None = keep every checkpoint (never delete implicitly) |
| `keep_best` | `bool` | `True` |  |

