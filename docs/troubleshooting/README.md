# Troubleshooting

Start with `finetune doctor`, then `finetune train --config C --dry-run` (prints every preflight check with a remedy).

| Symptom | Cause / fix |
|---|---|
| exit **2** `invalid configuration` | Read the listed `section.key: reason` lines; `finetune show-config -c C` shows the resolved values. |
| exit **3** `preflight failed` | Each failed check has a remedy. Common: no CUDA (`profile` mismatch), `bf16` on a GPU without bf16 (use `precision: auto`), `flash_attention_2` without flash-attn, estimate EXCEEDS memory, disk space, `WORLD_SIZE>1` without `distributed.backend: accelerate`. |
| `GPU(s) detected but PyTorch has no CUDA support` | You installed the CPU wheel. Install a CUDA build of torch matching the driver (`docs/installation`). |
| memory estimate EXCEEDS budget | Lower `per_device_train_batch_size`/`max_seq_length`, enable `gradient_checkpointing`, use `qlora`, `paged_adamw_8bit`. `memory_check: warn` downgrades to a warning (you accept OOM risk). |
| **CUDA OOM** at runtime | `outputs/.../oom_report.json` has the memory summary and ranked suggestions; the original error is in the exception chain. Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; check other GPU processes. `finetune resume` continues from the last checkpoint after you change the config knobs that do not affect the data. |
| `non-finite loss at step N` (exit 6) | LR too high, fp16 overflow (try bf16), bad data. The last good checkpoint is intact: lower the LR and `resume`. |
| exit **4** `invalid records` / `leakage` | `quality_report.json` and `rejected.jsonl` were written first. Raise `quality.max_invalid_fraction` deliberately, fix the data, or set `leakage_policy`. |
| `chat template check failed` / `depends on the message content` / `drops, duplicates or reorders` | The template cannot support assistant-only masking even with the `content_anchor` fallback (it strips/parses/rewrites message content or reorders messages). Use `tokenizer.chat_template: chatml`, a custom content-independent template, a template with `{% generation %}` markers, or `dataset.loss_masking: all_tokens`. (`template_diff` forced + a template that re-renders history, e.g. Qwen3, also fails: leave `assistant_mask: auto`.) |
| `non-finite grad_norm tolerated (fp16 loss-scale search ...)` warnings at the start of an fp16 run | Normal for fp16 dynamic loss scaling (the optimizer step is skipped). Only persistent overflow (>30 consecutive) or a non-finite loss aborts. |
| `tokenizer has no chat template` | Set `tokenizer.chat_template` (alias `chatml`, inline Jinja, or `chat_template_file`) or use `prompt_mode: plain` for instruction/prompt_completion data. |
| `fully_masked_after_truncation` rejections | Prompts are longer than `max_seq_length` so no answer tokens remain; raise `max_seq_length` or shorten prompts (`truncation: left` keeps the end). |
| `model ... requires custom code ... trust_remote_code` | Opt in explicitly (`model.trust_remote_code: true`) and pin `model.revision` to a reviewed commit. It is never enabled implicitly. |
| `unknown architecture` / `generic_unvalidated` | The family is not registered. A `*ForCausalLM` model runs on the generic adapter *unvalidated*: run `finetune inspect-model --model M --validate` and a short smoke run. Register your own adapter through the `forgellm.model_adapters` entry-point group. |
| MLflow: "filesystem tracking backend is in maintenance mode" | MLflow >= 3 deprecates the file store. Install full `mlflow` (SQLite default) or set `tracking.tracking_uri`/`$MLFLOW_TRACKING_URI` to a server. |
| `run 'X' not found in run registry ...` (exit 8) | The registry is `--runs-dir` > `$FORGELLM_RUNS_DIR` > `./runs`, printed by each command. Use the same one that trained the run, or pass the run directory path as `--run-id`. |
| dataset changed since the original run | `resume`/`evaluate` verify the dataset fingerprint. Restore the data or start a new run. |
| Windows: `PermissionError` renaming a directory | Antivirus/indexer briefly locking files; the framework retries automatically. |
| Windows: multi-process training fails with libuv / gloo errors | PyTorch's Windows build lacks the pieces; use Linux for multi-GPU. |
| `forgellm.data ... circular import` after editing | `forgellm.data` and `forgellm.evaluation` resolve names lazily on purpose; import submodules directly. |

## Reading a run

`finetune inspect-run --run-id R` (or `--json`) shows config hash, hardware, dataset fingerprint/version, metrics, checkpoints
(`resumable=True/False`, incomplete ones), artifacts and failure details. Files in the run directory:
`run.json`, `config.resolved.yaml`, `environment.json`, `preflight.json`, `metrics.jsonl`, `run.log.jsonl`,
`data/quality_report.json`, `checkpoints/`, `artifacts/`, `evaluation_report.json`, `failure.json`/`oom_report.json`.

## Logs

`--log-format json` emits one JSON object per line (`ts, level, logger, msg` + structured fields). Each run also writes `run.log.jsonl`.
