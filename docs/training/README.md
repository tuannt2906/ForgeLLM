# Training guide

## Objective x method

`training.objective` decides the loss and dataset schema; `training.method` decides which parameters train. They are independent:

| | `full` | `lora` | `qlora` |
|---|---|---|---|
| `sft` (chat / instruction / prompt_completion) | yes | yes | yes |
| `cpt` (`text`) | yes | yes (weak for new knowledge) | yes |
| `dpo`, `orpo` (`preference`) | yes (reference-model copy for DPO) | yes (adapter-disabled reference) | yes |
| `kto` (`kto`) | yes | yes | yes |

SFT/CPT use Hugging Face `Trainer` with our tokenized shards and collator; DPO/ORPO/KTO use TRL (which owns their tokenization and losses).
LoRA/QLoRA hyper-parameters: `lora.r`, `alpha`, `dropout`, `target_modules` (`auto` = the family's declared targets that exist in
the model), `use_rslora`, `use_dora`; QLoRA: `quantization.{bits, quant_type: nf4|fp4, double_quant, compute_dtype}`.

## Lifecycle

```
finetune train -c cfg.yaml
 1 run record + registry pointer        (Run ID printed)
 2 preflight: hardware, precision/attention resolution, library ranges, model compatibility, memory estimate, disk, hyper-parameter sanity
 3 tokenizer + template self-test
 4 data: validate -> dedup -> split -> encode -> report -> cache (fingerprinted)
 5 seed, model load (explicit trust_remote_code, attention backend, quantization), PEFT
 6 train: callbacks (progress, NaN guard, checkpoint registration, graceful stop, tracking)
 7 evaluation of the best/last checkpoint (reloaded from disk, so the checkpoint itself is validated)
 8 export (output.export_on_finish), optional upload, run finalized
```

Everything up to step 4 happens before the first GPU allocation; any failure there exits with code 2/3/4/5 and trains nothing.
`finetune train --dry-run` stops after step 2 and prints the memory estimate.

## Memory estimates and the A100

The estimator (`hardware/memory.py`) reports weights, gradients, optimizer states, activations, logits, reference model and overhead
with *low confidence*; verdicts: `fits` (<=85% of budget), `tight`, `exceeds`. It is a guide, not a guarantee - compare it with reality
using `finetune benchmark`, which prints measured peak memory next to the estimate. Typical levers: `gradient_checkpointing`,
`per_device_train_batch_size` + `gradient_accumulation_steps`, `dataset.max_seq_length` (logits scale with batch x seq x vocab),
QLoRA, 8-bit optimizers (`paged_adamw_8bit`), `hardware.attention: sdpa|flash_attention_2`.

On A100 80GB the `a100_80gb` profile prefers `bf16` and `flash_attention_2` -> `sdpa`. An 8B model: QLoRA and LoRA fit comfortably;
full fine-tuning needs an 8-bit optimizer, checkpointing and a small micro-batch (see `configs/training/full_sft.yaml`). These
numbers are estimates until measured on the target hardware.

## Checkpoints, interruption, resume

- A checkpoint is trusted only once `forgellm_checkpoint.json` exists (written last). Crashed mid-save directories are ignored and listed
  by `inspect-run`. A checkpoint is *resumable* only if it contains `trainer_state.json` (model-only "final" checkpoints from
  `save_strategy: no` are exportable but not resumable).
- Ctrl-C / SIGTERM: the first signal saves a checkpoint at the end of the current step and ends the run as `interrupted`
  (exit code 130); a second signal aborts immediately. `finetune resume --run-id R` continues from the last resumable checkpoint with
  optimizer, scheduler, RNG and data order restored - the resumed weights are identical to an uninterrupted run (tested).
  Resuming refuses to continue on changed data (dataset fingerprint check).
- Retention: nothing is ever deleted unless `output.retention.keep_last` is set; the last (and, by default, the best) checkpoint are protected.
- Failures (`failed`): `failure.json` with traceback; `oom_report.json` for CUDA OOM (the original error is preserved and quoted, plus
  memory summary and ranked suggestions). A non-finite *loss* raises immediately and the corrupted state is never checkpointed; a
  non-finite `grad_norm` also raises immediately for bf16/fp32, but under **fp16** up to 30 consecutive overflows are tolerated (and
  logged) because the dynamic loss scaler skips those optimizer steps while it searches for a scale - this happens at the start of healthy fp16 runs.

## Evaluation

`evaluation.*`: loss and perplexity (summed NLL / summed target tokens), deterministic generation (`generation.*`, fixed seed, greedy by
default), text metrics (`exact_match`, `contains`, `token_f1`) for external benchmark sets (`evaluation.datasets`), qualitative samples,
and a base-vs-tuned comparison (LoRA: adapter disabled; full FT: base reloaded). Evaluation sets are fingerprinted and checked for overlap
with the training data (`quality.leakage_policy`). The JSON report always carries caveats: reduced training loss does not prove improvement;
perplexity is only comparable between models with the same tokenizer; no significance testing is done.

## Exports

`finetune export --run-id R --format adapter|merged|full` writes `artifacts/<kind>/v<N>/` with weights, tokenizer files,
`training_config.yaml`, `model_metadata.json` (base model + revision, dataset fingerprint/version, config hash, software versions) and
`manifest.json` (sha256 per file; verified by `ArtifactManager.verify`). Export fails rather than produce a model without its tokenizer.
`merged` merges the adapter into an **unquantized** base (also for QLoRA runs) and refuses to export if the merged model's logits differ
from the adapter model beyond a tolerance.

## Multi-GPU

```bash
accelerate launch --num_processes 8 -m forgellm.cli.main train --config cfg.yaml --run-id my-run-001
# config: distributed: { backend: accelerate }
```

A shared `--run-id` is mandatory (all ranks use one run directory); rank 0 prepares data/writes run state/evaluates/exports. DeepSpeed ZeRO and FSDP are
reserved and rejected with an explicit message. The 2-process CPU path (gloo) is exercised by `tests/integration/test_distributed_cpu.py`, which passes on Linux CI;
**real multi-GPU (NCCL) training has not been run**, and the test cannot run on Windows hosts where gloo is unusable.
