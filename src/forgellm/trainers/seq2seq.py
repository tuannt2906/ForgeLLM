"""Tier-2 trainer: supervised fine-tuning of encoder-decoder models (T5, BART, ...) with source -> target pairs."""

from __future__ import annotations

from typing import Any

from transformers import Trainer as HFTrainer

from forgellm.checks import CheckReport
from forgellm.tokenization.seq2seq import Seq2SeqCollator
from forgellm.trainers.sft import SFTTrainerImpl


class Seq2SeqSFTTrainerImpl(SFTTrainerImpl):
    objective = "sft"

    def validate_config(self) -> CheckReport:
        rep = super().validate_config()
        if self.cfg.dataset.packing:
            rep.add("seq2seq.packing", "fail", "dataset.packing is not supported for encoder-decoder models", "Set dataset.packing: false")
        rep.add("seq2seq.data", "info", "source = prompt / rendered instruction, target = completion / output (EOS appended to both)")
        return rep

    def build_hf_trainer(self) -> Any:
        c = self.ctx
        assert self.loaded is not None and self.adaptation is not None
        return HFTrainer(
            model=self.adaptation.model,
            args=self.build_training_args(),
            train_dataset=self.train_ds,
            eval_dataset=self.eval_ds,
            data_collator=Seq2SeqCollator(c.bundle.tokenizer.pad_token_id),
            processing_class=c.bundle.tokenizer,
            callbacks=self.callbacks(),
        )
