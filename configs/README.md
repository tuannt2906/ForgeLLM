# configs/

Composable YAML fragments. A full experiment (`experiments/*.yaml`) `extends:` fragments from `hardware/`, `models/`, `datasets/`,
`training/` and `evaluation/`; later files override earlier ones, the experiment file overrides all. Resolve and inspect with
`finetune show-config -c configs/experiments/<file>.yaml`.

| Directory | Contents |
|---|---|
| `hardware/` | profile selection (`a100_80gb`, `generic_cuda`, `cpu_test`); `profiles/` = custom profile definitions (`hardware.profile_path`) |
| `models/` | model id + revision + remote-code policy per family |
| `datasets/` | dataset formats / paths (placeholders - point them at your data) |
| `training/` | method x objective recipes (QLoRA/LoRA/full SFT, DPO, ORPO, CPT) |
| `evaluation/` | evaluation defaults |
| `experiments/` | ready-to-run compositions (all are validated by `tests/unit/test_config.py`) |

**Status of the contents:** every file *validates* against the schema (tested). Only the Qwen3 model ids were ever resolved against the Hugging Face Hub
(config + tokenizer of `Qwen/Qwen3-8B`; weights of `Qwen/Qwen3-0.6B`). The other model ids, the `revision: main` placeholders and all hyper-parameters are
**starting points that have not been run on an A100** - run `finetune train --dry-run` first, pin `model.revision` to a commit hash, and review memory/learning-rate
settings for your data. Gated models (e.g. Llama) need `HF_TOKEN` in the environment.
