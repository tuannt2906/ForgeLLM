"""SFT and Continued-Pretraining trainers (Hugging Face ``Trainer`` + our tokenized shards/collator)."""

from __future__ import annotations

from typing import Any

from transformers import Trainer as HFTrainer

from forgellm.checks import CheckReport
from forgellm.errors import TrainingError
from forgellm.log import get_logger
from forgellm.tokenization.collator import DataCollatorForCausalLM
from forgellm.trainers.hf_base import HFTrainerBase
from forgellm.utils.imports import require

log = get_logger("trainers.sft")


def load_jsonl_dataset(path: Any, cache_dir: str, *, streaming: bool = False) -> Any:
    datasets = require("datasets", extra="train", purpose="loading prepared datasets")
    return datasets.load_dataset(
        "json", data_files=str(path), split="train", cache_dir=cache_dir, streaming=streaming
    )


class SFTTrainerImpl(HFTrainerBase):
    objective = "sft"

    def validate_config(self) -> CheckReport:
        rep = super().validate_config()
        if self.ctx.prepared.report.splits["train"].encoded == 0:
            rep.add("sft.data", "fail", "the prepared training set contains no encoded examples")
        if self.cfg.dataset.packing:
            rep.add("sft.packing", "info", "packing applies to the training split only; evaluation uses unpacked examples")
        return rep

    def prepare_dataset(self) -> tuple[Any, Any | None]:
        p = self.ctx.prepared
        cache = str(p.directory + "/hf_cache")
        train_path = p.training_path("train")
        if train_path is None:
            raise TrainingError("prepared dataset has no training split")
        streaming = self.cfg.dataset.streaming
        train = load_jsonl_dataset(train_path, cache, streaming=streaming)
        eval_ds = None
        # evaluation always uses the unpacked encoded split
        eval_path = p.training_path("validation")
        if eval_path is not None and self.cfg.training.eval_strategy != "no":
            eval_ds = load_jsonl_dataset(eval_path, cache)
        log.info("datasets ready", extra={"train": p.splits["train"].encoded_count, "eval": None if eval_ds is None else len(eval_ds)})
        return train, eval_ds

    def build_hf_trainer(self) -> Any:
        c = self.ctx
        args = self.build_training_args()
        tok = c.bundle.tokenizer
        assert self.loaded is not None and self.adaptation is not None
        attn = c.resolved.attention
        # packed rows get a block-diagonal attention mask (sdpa/eager); FlashAttention-2 uses position_ids instead
        collator = DataCollatorForCausalLM(
            tok.pad_token_id, padding_side=tok.padding_side,
            packed_attention=attn if (c.cfg.dataset.packing and attn in {"sdpa", "eager"}) else "none",
            mask_dtype=c.resolved.precision,
        )
        return HFTrainer(
            model=self.adaptation.model,
            args=args,
            train_dataset=self.train_ds,
            eval_dataset=self.eval_ds,
            data_collator=collator,
            processing_class=tok,
            callbacks=self.callbacks(),
        )


class CPTTrainerImpl(SFTTrainerImpl):
    """Continued pretraining: same machinery, loss on every token of ``text`` documents."""

    objective = "cpt"

    def validate_config(self) -> CheckReport:
        rep = super().validate_config()
        rep.add("cpt.loss", "info", "continued pretraining trains on all tokens; long documents are chunked to max_seq_length")
        if self.cfg.training.method != "full":
            rep.add("cpt.method", "warn", "continued pretraining with LoRA adds little capacity for new knowledge; full fine-tuning is usual")
        return rep
