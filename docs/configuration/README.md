# Configuration guide

Complete key reference (generated from the schema): [`REFERENCE.md`](REFERENCE.md).

## Principles

- **YAML + Pydantic, strict.** Unknown keys are errors with the exact path (`training.epohcs: unknown key`). All problems are
  reported together, before any GPU or model access.
- **No hidden defaults.** `finetune show-config -c FILE` prints the fully resolved configuration and its hash; the same
  resolved config is stored in every run (`config.resolved.yaml`, `run.json`).
- **Credentials never live in YAML.** Keys that look like secrets (`*secret*`, `*password*`, `*token*`, `*access_key*`,
  `*api_key*`) and `user:password@` URLs are rejected. Use `HF_TOKEN`, `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY` (or a
  profile/role), `MLFLOW_TRACKING_USERNAME/PASSWORD`.

## Composition

```yaml
extends:                      # deep-merged in order; later files and the file itself override earlier ones
  - ../hardware/a100_80gb.yaml
  - ../models/qwen3_8b.yaml
  - ../training/qlora_sft.yaml
experiment: { name: my_run }
output: { directory: outputs/my_run }
```

- `${VAR}` / `${VAR:-default}` are interpolated from the environment (`$${VAR}` escapes).
- Command-line overrides: `--set training.learning_rate=1e-4 --set lora.target_modules=[q_proj,v_proj]`
  (values are parsed as JSON, then YAML).

## Sections

`experiment`, `hardware`, `model`, `tokenizer`, `dataset`, `training`, `lora`, `quantization`, `distributed`, `evaluation`,
`storage`, `tracking`, `output` (the original requirement lists eleven config classes; `tracking` and `output` appear in its
own example, so they are first-class sections here).

## Cross-section rules (checked at load time)

| Rule | Message |
|---|---|
| `training.method: qlora` needs `quantization.enabled: true` | and vice versa for `lora` / `full` |
| `training.objective` <-> `dataset.format` | `sft`: chat/instruction/prompt_completion; `cpt`: text; `dpo`/`orpo`: preference; `kto`: kto |
| `dataset.streaming: true` needs `training.max_steps` | stream length is unknown |
| `training.eval_strategy != no` needs validation data | `validation_path` or `validation_split` |
| early stopping needs aligned eval/save strategy | and `save_steps` a multiple of `eval_steps` |
| `distributed.backend: deepspeed|fsdp` | reserved, rejected with an explicit message |

## Dataset formats

| `dataset.format` | record |
|---|---|
| `chat` | `{"messages": [{"role": "system|user|assistant|tool", "content": "..."}]}` |
| `instruction` | `{"instruction": "...", "input": "...", "output": "..."}` (`input` optional) |
| `prompt_completion` | `{"prompt": "...", "completion": "..."}` |
| `preference` | `{"prompt": "...", "chosen": "...", "rejected": "..."}` |
| `kto` | `{"prompt": "...", "completion": "...", "label": true|false}` |
| `text` | `{"text": "..."}` (continued pretraining; long documents are chunked) |

`dataset.column_mapping` renames source columns (`{question: prompt}`). `train_path` etc. accept local paths, `s3://`,
`hdfs://` and `hf://org/name[:split]`; JSONL/CSV/Parquet/JSON are detected from the extension.

### Data quality (`dataset.quality`)

Every rejected record is written to `rejected.jsonl` with a reason code and counted in `quality_report.json`:
`parse_error`, `wrong_type`, `missing_field`, `null_value`, `empty_field`, `empty_record`, `too_short`, `too_long_chars`,
`invalid_role`, `no_assistant_message`, `invalid_label`, `duplicate`, `leakage`, `over_length`, `under_min_tokens`,
`fully_masked_after_truncation`, `template_error`. `max_invalid_fraction` aborts the run early (the report is written first).
`dedup: exact|normalized|none`; `leakage_policy: error|warn|remove_from_train` governs identical records appearing in both
training and validation/test data (`normalized` = case/whitespace-insensitive).

Splits: `validation_split` / `test_split` use a **deterministic content hash** (`split_seed`, default `experiment.seed`),
so identical records can never straddle splits and the result does not depend on record order.

### Loss masking and templates

- `loss_masking: assistant_only` (default) trains only on assistant turns (chat) or the completion (prompt formats);
  `all_tokens` trains on everything.
- `tokenizer.chat_template`: `null` uses the tokenizer's own template; `chatml` is a builtin alias; a string containing
  `{% ... %}` is an inline Jinja template; `chat_template_file` loads a file.
- Assistant spans (`tokenizer.assistant_mask`, default `auto`): templates with `{% generation %}` markers use Hugging Face's
  native mask; otherwise spans come from incremental renders and are **verified** (prefix property, `template_diff`); if a
  template re-renders earlier turns differently (Qwen3 drops past `<think>` blocks) `auto` falls back to `content_anchor`
  (spans derived from the template scaffold found with placeholder contents; role headers are not trained, the end-of-turn
  token is) and the data report says how many records used it. Templates whose output depends on the message content
  (strip/parse/rewrite it) or that drop/reorder messages fail loudly - use `loss_masking: all_tokens` or another template.
  `template_diff` / `content_anchor` can be forced for strictness. Labels are masked by *position*, so a pad token aliased
  to EOS never hides real EOS tokens.
- `prompt_mode: plain` renders instruction/prompt_completion records with `plain_template_*` instead of the chat template.
- `truncation: right|left|drop|error`; examples whose labels are all masked after truncation are rejected with a report
  (they would produce a NaN mean loss), controlled by `quality.on_fully_masked`.
- `packing: true` concatenates whole examples to `max_seq_length` with per-example `position_ids`. Without FlashAttention-2
  the attention mask is not block-diagonal; preflight warns.

## Hardware

`hardware.profile: auto` selects a profile from the detected GPU (`a100_80gb` for an 80GB A100, else `generic_cuda`, else
`cpu_test`). Custom profiles: `hardware: {profile: l40s_48gb, profile_path: configs/hardware/profiles/l40s_48gb.yaml}`.
`precision`/`attention` set to `auto` are resolved from the profile and the hardware; explicit values that cannot be honoured
**fail** instead of silently downgrading. `memory_check: enforce|warn|off` controls whether an "exceeds" estimate aborts.

## Precision and weight dtype

`hardware.precision` is the compute precision. `model.load_dtype: auto` stores frozen LoRA bases in the compute dtype; full
fine-tuning under `bf16` is *pure-bf16* training (flagged), under `fp16` it keeps fp32 master weights. Set
`model.load_dtype: fp32` to force fp32 weights.

## Output, retention, storage

```yaml
output:
  directory: outputs/run
  save_strategy: steps         # steps | epoch | no
  save_steps: 200
  save_optimizer_state: true   # needed for exact resume
  retention: { keep_last: 3, keep_best: true }   # default keep_last: null = never delete anything
  export_on_finish: [adapter]  # adapter | merged | full
storage:
  artifact_uri: s3://bucket/prefix        # or hdfs://..., file:///...
  endpoint_url: http://minio:9000         # MinIO; credentials come from the environment
  upload_checkpoints: true
```

Uploads write all files first and `_COMPLETE.json` (sizes + sha256) last; readers ignore prefixes without the marker.
