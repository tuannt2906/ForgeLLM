"""Preference / post-training objectives via TRL: DPO, ORPO, KTO.

TRL owns tokenization and the losses for these objectives; the model is passed *unwrapped* together
with a PEFT config so TRL handles the reference model (adapter-disabled reference for LoRA).
"""

from __future__ import annotations

from typing import Any

from forgellm.checks import CheckReport
from forgellm.errors import TrainingError
from forgellm.log import get_logger
from forgellm.trainers.hf_base import HFTrainerBase, filter_kwargs
from forgellm.trainers.sft import load_jsonl_dataset
from forgellm.utils.imports import require

log = get_logger("trainers.preference")


class _TRLTrainerBase(HFTrainerBase):
    wrap_peft = False
    trainer_name = ""
    config_name = ""

    def _trl(self) -> tuple[Any, Any]:
        trl = require("trl", extra="train", purpose=f"{self.objective.upper()} training")
        return getattr(trl, self.trainer_name), getattr(trl, self.config_name)

    def validate_config(self) -> CheckReport:
        rep = super().validate_config()
        t = self.cfg.training
        if t.method == "full":
            rep.add("pref.ref_model", "warn", f"{self.objective.upper()} with full fine-tuning keeps a second (reference) copy of the model in memory")
        return rep

    def prepare_dataset(self) -> tuple[Any, Any | None]:
        p = self.ctx.prepared
        cache = p.directory + "/hf_cache"
        train_path, eval_path = p.canonical("train"), p.canonical("validation")
        if train_path is None:
            raise TrainingError("prepared dataset has no training split")
        train = load_jsonl_dataset(train_path, cache)
        eval_ds = load_jsonl_dataset(eval_path, cache) if eval_path is not None and self.cfg.training.eval_strategy != "no" else None
        return train, eval_ds

    def extra_config(self) -> dict[str, Any]:
        d, pf = self.cfg.dataset, self.cfg.training.preference
        out: dict[str, Any] = {
            "beta": pf.beta,
            "max_length": d.max_seq_length,
            "max_prompt_length": pf.max_prompt_length or max(8, d.max_seq_length // 2),
        }
        return out

    def build_hf_trainer(self) -> Any:
        trainer_cls, config_cls = self._trl()
        c = self.ctx
        args = self.build_training_args(config_cls, **self.extra_config())
        assert self.adaptation is not None
        kwargs: dict[str, Any] = {
            "model": self.adaptation.model,
            "args": args,
            "train_dataset": self.train_ds,
            "eval_dataset": self.eval_ds,
            "processing_class": c.bundle.tokenizer,
            "callbacks": self.callbacks(),
        }
        if self.adaptation.peft_config is not None:
            kwargs["peft_config"] = self.adaptation.peft_config
        return trainer_cls(**filter_kwargs(trainer_cls, kwargs))


class DPOTrainerImpl(_TRLTrainerBase):
    objective = "dpo"
    trainer_name, config_name = "DPOTrainer", "DPOConfig"

    def extra_config(self) -> dict[str, Any]:
        out = super().extra_config()
        pf = self.cfg.training.preference
        if pf.loss_type:
            out["loss_type"] = pf.loss_type
        out["label_smoothing"] = pf.label_smoothing
        out["precompute_ref_log_probs"] = pf.precompute_ref_log_probs
        return out


class ORPOTrainerImpl(_TRLTrainerBase):
    objective = "orpo"
    trainer_name, config_name = "ORPOTrainer", "ORPOConfig"


class KTOTrainerImpl(_TRLTrainerBase):
    objective = "kto"
    trainer_name, config_name = "KTOTrainer", "KTOConfig"

    def validate_config(self) -> CheckReport:
        rep = super().validate_config()
        t = self.cfg.training
        if t.per_device_train_batch_size * max(1, self.ctx.dist.world_size) < 2:
            rep.add(
                "kto.batch_size",
                "fail",
                "KTO estimates its KL baseline from mismatched pairs inside a batch and needs an effective per-step "
                "batch of at least 2 examples",
                "Set training.per_device_train_batch_size >= 2",
            )
        return rep

    def extra_config(self) -> dict[str, Any]:
        out = super().extra_config()
        pf = self.cfg.training.preference
        if pf.loss_type:
            out["loss_type"] = pf.loss_type
        out["desirable_weight"] = pf.desirable_weight
        out["undesirable_weight"] = pf.undesirable_weight
        out["precompute_ref_log_probs"] = pf.precompute_ref_log_probs
        return out
