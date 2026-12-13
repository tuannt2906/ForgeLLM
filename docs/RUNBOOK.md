# Runbook: from a model + your data to a fine-tuned model

Every step is a command you can copy. Replace the placeholders (`MODEL`, `data/...`). Nothing here assumes an A100:
the commands adapt to the hardware that `finetune doctor` finds. Evidence of what has / has not been executed:
[`reports/VERIFICATION_REPORT.md`](reports/VERIFICATION_REPORT.md).

## 0. Install (once)

```bash
git clone https://github.com/tuannt2906/ForgeLLM.git && cd ForgeLLM
python3.11 -m venv .venv && . .venv/bin/activate                    # Windows: .venv\Scripts\activate
# GPU machines: install the CUDA build of PyTorch FIRST (match your driver), e.g.
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
pip install -c constraints/target-a100-linux-cuda.txt -e ".[train,data,quant,nvml,tracking,dev]"
# CPU-only machine: pip install -e ".[train,data,tracking,dev]"
finetune doctor                                                      # what can run here?
```

## 1. Put the model in

`MODEL` is either a Hugging Face id or a local directory.

| Case | What to do |
|---|---|
| Public Hub model | nothing: it is downloaded on first use into `~/.cache/huggingface` |
| Gated model (Llama, Gemma...) | accept the license on the Hub, then `export HF_TOKEN=hf_...` (never put tokens in YAML) |
| Local directory (already downloaded / your own) | pass the path; set `--offline` to forbid any network access |
| Pre-download to control disk | `huggingface-cli download MODEL --revision <commit> --local-dir models/my-model` |

Check that the framework understands the model *before* spending GPU time:

```bash
finetune inspect-model --model MODEL          # family, parameters, LoRA targets, chat template, memory estimates
finetune list-models                          # families that are registered
```

`support: declared` = known family; `generic_unvalidated` = unknown `*ForCausalLM` architecture (run a short smoke train first);
`unsupported` = encoder-decoder / multimodal (no trainer yet).

## 2. Put the data in

JSONL (also JSON/CSV/Parquet/`s3://`/`hf://`), one record per line. Pick the format that matches your objective:

```jsonl
{"messages":[{"role":"system","content":"..."},{"role":"user","content":"..."},{"role":"assistant","content":"..."}]}   # --format chat
{"instruction":"...","input":"...","output":"..."}                                                                  # --format instruction
{"prompt":"...","completion":"..."}                                                                                 # --format prompt_completion
{"prompt":"...","chosen":"...","rejected":"..."}                                                                    # --format preference (dpo, orpo)
{"prompt":"...","completion":"...","label":true}                                                                    # --format kto
{"text":"..."}                                                                                                      # --format text (cpt)
```

Keep a separate validation file (and ideally a test file). Identical records in train and validation/test are detected and rejected.

## 3. Generate the config

```bash
finetune init --model MODEL --train data/train.jsonl --validation data/validation.jsonl --format chat --out finetune.yaml
```

`init` inspects the model, detects your hardware, picks the cheapest method that fits (LoRA, else QLoRA; full fine-tuning only with
`--method full`), the largest micro-batch that fits, learning rate, optimizer and eval/save cadence, pins the model revision to a commit
hash, and writes every decision into the YAML header. Open the file and review it. Other objectives:
`--objective dpo --format preference`, `--objective cpt --format text`. Fine-tune an existing config instead? See `configs/experiments/`.

Override anything without editing the file: `--set training.learning_rate=1e-4 --set lora.r=32`.

## 4. Check everything before training (no GPU memory is allocated)

```bash
finetune train -c finetune.yaml --dry-run          # hardware, precision/attention resolution, library versions, memory estimate, disk
finetune validate-data -c finetune.yaml            # schema/duplicates/leakage + token statistics (exit 4 if training would be refused)
finetune prepare-data  -c finetune.yaml            # optional: tokenize + cache now (train does this automatically)
```

Fix every `FAIL` (each has a remedy). Read the warnings: they are real risks (unpinned revision, tight memory, high learning rate...).

## 5. Train

```bash
finetune train -c finetune.yaml                    # prints the Run ID; logs go to the console and runs/<id>/run.log.jsonl
```

- **Interrupt safely:** `Ctrl-C` once -> a checkpoint is saved at the end of the step, the run is `interrupted` (exit 130).
- **Continue:** `finetune resume --run-id <RUN_ID>` (works after a crash too; refuses if the dataset changed).
- **Watch:** `finetune inspect-run --run-id <RUN_ID>`, `finetune list-runs`; metrics are in `<output.directory>/<RUN_ID>/metrics.jsonl`;
  `tracking.backend: mlflow` mirrors them to MLflow (`docker compose -f docker/compose.yaml up -d` starts a local server + MinIO).
- **Failures:** `failure.json` (and `oom_report.json` for CUDA OOM with ranked fixes). See `docs/troubleshooting/README.md`.
- **Throughput/memory first:** `finetune benchmark -c finetune.yaml --steps 20` (`--profile` adds a profiler trace and the heaviest operators; the report always has a memory timeline).
- **Did it reproduce?** `finetune reproduce --run-id <RUN_ID>` re-runs the recorded config and compares inputs and final losses (GPU kernels may need `--tolerance 1e-2`).
- **Which GPUs:** `hardware.gpu_ids: [1]`, or `hardware.num_gpus: 2` with `hardware.gpu_selection: most_free`; GPUs busy with other processes are reported by preflight.
- **Huge corpora:** `dataset.quality.dedup_backend: disk` keeps the duplicate index in SQLite (constant RAM).
- **Encoder-decoder models (T5/BART):** `dataset.format: instruction` or `prompt_completion`, `training.method: full|lora`, `hardware.attention: eager` (T5). No chat/preference/QLoRA/packing.

## 6. Evaluate

```bash
finetune evaluate --run-id <RUN_ID>                              # loss, perplexity, generations, base-vs-tuned (JSON report in the run dir)
finetune evaluate --run-id <RUN_ID> --eval-data mybench=data/bench.jsonl   # extra benchmark set (leakage-checked)
```

Multiple-choice benchmarks (MMLU/ARC style): rows `{question, choices, answer}` (answer = index, letter, or the choice text):

```bash
finetune evaluate --run-id <RUN_ID> --eval-data mmlu=data/mmlu.jsonl --eval-format multiple_choice   # accuracy, accuracy_norm
```

A lower loss than the base model on held-out data is evidence of fit to *that* distribution, not proof of a better model: look at the
generated samples and your own task metrics.

## 7. Try it

```bash
finetune generate --run-id <RUN_ID> -p "Your question" --compare-base
finetune generate --artifact outputs/.../artifacts/merged/v1 -p "Your question" --system "You are concise."
```

## 8. Export and use outside the framework

```bash
finetune export --run-id <RUN_ID> --format adapter     # LoRA adapter (small); --format merged for a standalone model; full for full fine-tuning
```

Artifacts live in `<output.directory>/<RUN_ID>/artifacts/<kind>/v<N>/` with the tokenizer, `training_config.yaml`, `model_metadata.json`
and a `manifest.json` (sha256 per file).

```python
# merged / full artifact: a normal Hugging Face model directory
from transformers import AutoModelForCausalLM, AutoTokenizer
path = "outputs/.../artifacts/merged/v1"
tok, model = AutoTokenizer.from_pretrained(path), AutoModelForCausalLM.from_pretrained(path, dtype="auto", device_map="auto")

# adapter artifact: base model + adapter
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained("MODEL", dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(base, "outputs/.../artifacts/adapter/v1")
```

Set `storage.artifact_uri: s3://bucket/prefix` (+ `upload_artifacts`) to publish artifacts to S3/MinIO; credentials come from the
environment (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` or a profile).

## 9. Multi-GPU (Linux)

```yaml
distributed: { backend: accelerate }
```
```bash
accelerate launch --num_processes 8 -m forgellm.cli.main train --config finetune.yaml --run-id my-run-001
```

A shared `--run-id` is required. This path is exercised by CI on Linux (2 CPU processes) but has not been run on real GPUs.

## 10. Same thing from Python

```python
from forgellm import sdk
res = sdk.init_config(model="MODEL", train="data/train.jsonl", validation="data/validation.jsonl", write_to="finetune.yaml")
sdk.preflight("finetune.yaml").report.raise_if_failed()
rec = sdk.train("finetune.yaml")
sdk.evaluate(rec.run_id); sdk.export(rec.run_id, "merged")
print(sdk.generate(["Your question"], run_id=rec.run_id)[0]["generation"])
```

## 11. Housekeeping (disk)

`runs/` (run registry pointers), `outputs/` (checkpoints, artifacts), `.forgellm_cache/` (prepared data) and the Hugging Face cache grow with use.
Limit checkpoints with `output.retention.keep_last`; delete finished runs' `checkpoints/` once exported. `docs/installation/README.md` lists the
footprint of the environment itself.
