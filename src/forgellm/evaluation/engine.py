"""EvaluationEngine: loss/perplexity, deterministic generation, text metrics, base-vs-tuned comparison."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from forgellm import __version__
from forgellm.config.root import ForgeConfig
from forgellm.config.runtime import GenerationConfig
from forgellm.evaluation.metrics import TEXT_METRICS, perplexity, sequence_nll
from forgellm.evaluation.sets import EvalSet
from forgellm.experiments.records import now_iso
from forgellm.log import get_logger
from forgellm.tokenization.collator import DataCollatorForCausalLM
from forgellm.tokenization.encoder import SFTEncoder
from forgellm.tokenization.loader import TokenizerBundle
from forgellm.tokenization.seq2seq import Seq2SeqCollator, Seq2SeqEncoder
from forgellm.utils.imports import package_version, require

log = get_logger("evaluation")

CAVEATS = [
    "Training-loss reduction does NOT prove that the model improved; judge quality on held-out data and task metrics.",
    "Perplexity = exp(total target-token NLL / total target tokens) over the whole set, computed on assistant/completion "
    "tokens only (prompt tokens are masked). It is comparable only between models sharing this tokenizer.",
    "Loss/perplexity differences on a small evaluation set are noisy; no significance test is performed here.",
    "Qualitative samples are generated with the recorded deterministic settings and are not a quality benchmark.",
]


class SetResult(BaseModel):
    name: str
    role: str
    n_records: int
    n_evaluated: int = 0
    n_skipped: int = 0
    skip_reasons: dict[str, int] = Field(default_factory=dict)
    target_tokens: int = 0
    nll_sum: float | None = None
    loss: float | None = None
    perplexity: float | None = None
    text_metrics: dict[str, float] = Field(default_factory=dict)
    n_generated: int = 0
    preference_accuracy: float | None = None
    samples: list[dict[str, Any]] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class EvaluationReport(BaseModel):
    run_id: str | None = None
    created_at: str
    forgellm_version: str = __version__
    model: dict[str, Any] = Field(default_factory=dict)
    checkpoint: str | None = None
    training_method: str | None = None
    tokenizer_fingerprint: str | None = None
    train_dataset_fingerprint: str | None = None
    generation: dict[str, Any] = Field(default_factory=dict)
    eval_sets: list[dict[str, Any]] = Field(default_factory=list)
    tuned: dict[str, SetResult] = Field(default_factory=dict)
    base: dict[str, SetResult] | None = None
    comparison: dict[str, dict[str, dict[str, float | None]]] = Field(default_factory=dict)
    software: dict[str, str | None] = Field(default_factory=dict)
    caveats: list[str] = Field(default_factory=lambda: list(CAVEATS))


def _delta(base: float | None, tuned: float | None) -> float | None:
    if base is None or tuned is None or not (math.isfinite(base) and math.isfinite(tuned)):
        return None
    return tuned - base


class EvaluationEngine:
    def __init__(self, cfg: ForgeConfig, bundle: TokenizerBundle, device: str, task: str = "causal_lm") -> None:
        self.cfg = cfg
        self.task = task
        self.seq2seq = task == "seq2seq"
        self.bundle = bundle
        self.tok = bundle.tokenizer
        self.device = device
        rules = cfg.dataset.quality.model_copy(update={"on_fully_masked": "drop"})
        self.encoder: Any = (Seq2SeqEncoder if self.seq2seq else SFTEncoder)(bundle, cfg.dataset, cfg.tokenizer, rules)
        self.gen: GenerationConfig = cfg.evaluation.generation

    # ------------------------------------------------------------------ encoding helpers
    def _encode_for_loss(self, rec: dict[str, Any], fmt: str) -> Any:
        if fmt in {"preference"}:
            return self.encoder.encode_plain(rec["prompt"], rec["chosen"])
        if fmt == "kto":
            return self.encoder.encode_plain(rec["prompt"], rec["completion"])
        return self.encoder.encode(rec, fmt)

    def _prompt_and_reference(self, rec: dict[str, Any], fmt: str) -> tuple[str, str] | None:
        tok, d = self.tok, self.cfg.dataset
        if self.seq2seq:
            src, tgt = self.encoder.source_text(rec, fmt), self.encoder.target_text(rec, fmt)
            return None if src is None or tgt is None else (src, tgt)
        if fmt == "chat":
            msgs = rec["messages"]
            idx = max((i for i, m in enumerate(msgs) if m["role"] == "assistant"), default=None)
            if idx is None or idx == 0:
                return None
            prompt = tok.apply_chat_template(msgs[:idx], tokenize=False, add_generation_prompt=True)
            return str(prompt), msgs[idx]["content"]
        if fmt == "instruction":
            instr, inp = rec["instruction"], rec.get("input", "")
            if d.prompt_mode == "chat_template":
                user = instr if not inp else f"{instr}\n\n{inp}"
                return str(tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)), rec["output"]
            tpl = d.plain_template_with_input if inp else d.plain_template_no_input
            return tpl.format(instruction=instr, input=inp), rec["output"]
        if fmt == "prompt_completion":
            if d.prompt_mode == "chat_template":
                return str(tok.apply_chat_template([{"role": "user", "content": rec["prompt"]}], tokenize=False, add_generation_prompt=True)), rec["completion"]
            return rec["prompt"], rec["completion"]
        if fmt == "preference":
            return rec["prompt"], rec["chosen"]
        return None

    # ------------------------------------------------------------------ loss / perplexity
    def _loss(self, model: Any, es: EvalSet, res: SetResult) -> None:
        torch = require("torch", extra="train", purpose="evaluation")
        examples: list[dict[str, list[int]]] = []
        reasons: dict[str, int] = {}
        for rec in es.records:
            out = self._encode_for_loss(rec, es.format)
            if out.rejection is not None or not out.examples:
                key = out.rejection.reason.value if out.rejection else "no_examples"
                reasons[key] = reasons.get(key, 0) + 1
                continue
            examples.extend(out.examples)
        res.n_skipped = sum(reasons.values())
        res.skip_reasons = reasons
        if not examples:
            res.notes.append("no example could be encoded for loss evaluation")
            return
        coll: Any = Seq2SeqCollator(self.tok.pad_token_id) if self.seq2seq else DataCollatorForCausalLM(self.tok.pad_token_id, padding_side="right")
        bs = self.cfg.evaluation.batch_size
        total_nll, total_tok = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(examples), bs):
                batch = {k: v.to(self.device) for k, v in coll(examples[i : i + bs]).items()}
                nll, cnt = sequence_nll(model, batch, seq2seq=self.seq2seq)
                total_nll += float(nll.sum())
                total_tok += int(cnt.sum())
        res.n_evaluated = len(examples)
        res.target_tokens = total_tok
        res.nll_sum = total_nll
        if total_tok:
            res.loss = total_nll / total_tok
            if es.format in {"chat", "instruction", "prompt_completion", "text"}:
                res.perplexity = perplexity(total_nll, total_tok)
            else:
                res.notes.append("perplexity not reported for preference/KTO data; 'loss' is the NLL of the chosen/desirable completion")
        # implicit preference accuracy: does the model assign higher likelihood to chosen than rejected?
        if es.format == "preference":
            wins = tot = 0
            with torch.no_grad():
                for rec in es.records:
                    pair = []
                    for key in ("chosen", "rejected"):
                        out = self.encoder.encode_plain(rec["prompt"], rec[key])
                        if out.rejection is not None or not out.examples:
                            break
                        batch = {k: v.to(self.device) for k, v in coll(out.examples).items()}
                        nll, _ = sequence_nll(model, batch)
                        pair.append(-float(nll.sum()))
                    if len(pair) == 2:
                        tot += 1
                        wins += int(pair[0] > pair[1])
            res.preference_accuracy = wins / tot if tot else None

    # ------------------------------------------------------------------ generation
    def generate(self, model: Any, prompt: str) -> str:
        torch = require("torch", extra="train", purpose="generation")
        g = self.gen
        torch.manual_seed(g.seed)
        full = self.tok(prompt, return_tensors="pt", add_special_tokens=self.seq2seq)  # T5/BART need their own EOS/BOS on the source
        # only what generate() needs: some tokenizers also return token_type_ids, which models reject
        enc = {k: full[k].to(self.device) for k in ("input_ids", "attention_mask")}
        kwargs: dict[str, Any] = {
            "max_new_tokens": g.max_new_tokens,
            "do_sample": g.do_sample,
            "num_beams": g.num_beams,
            "repetition_penalty": g.repetition_penalty,
            "pad_token_id": self.tok.pad_token_id,
            "eos_token_id": self.tok.eos_token_id,
            "use_cache": True,
        }
        if g.do_sample:
            kwargs.update({"temperature": g.temperature, "top_p": g.top_p, "top_k": g.top_k})
        with torch.no_grad():
            out = model.generate(**enc, **kwargs)
        start = 0 if self.seq2seq else enc["input_ids"].shape[1]  # the decoder output does not echo the source
        return str(self.tok.decode(out[0, start:], skip_special_tokens=True))

    def _generation_metrics(self, model: Any, es: EvalSet, res: SetResult, *, max_examples: int) -> None:
        wanted = [m for m in es.metrics if m in TEXT_METRICS]
        pairs = []
        for rec in es.records:
            pr = self._prompt_and_reference(rec, es.format)
            if pr is not None:
                pairs.append(pr)
        n_samples = self.cfg.evaluation.num_samples
        limit = max(n_samples, max_examples if wanted else 0)
        sums = {m: 0.0 for m in wanted}
        for i, (prompt, ref) in enumerate(pairs[:limit]):
            pred = self.generate(model, prompt)
            if i < n_samples:
                res.samples.append({"prompt": prompt, "reference": ref, "generation": pred})
            if wanted and i < max_examples:
                for m in wanted:
                    sums[m] += TEXT_METRICS[m](pred, ref)
                res.n_generated += 1
        if wanted and res.n_generated:
            res.text_metrics = {m: v / res.n_generated for m, v in sums.items()}

    # ------------------------------------------------------------------ multiple choice (MMLU / ARC style)
    def _multiple_choice(self, model: Any, es: EvalSet, res: SetResult) -> None:
        """Zero-shot log-likelihood scoring: the predicted answer is the choice the model finds most likely.

        ``accuracy`` ranks choices by total log-likelihood, ``accuracy_norm`` by log-likelihood per character of the
        choice (removes the bias towards short options). Prompt tokens are masked; no EOS is appended.
        """
        torch = require("torch", extra="train", purpose="evaluation")
        enc = SFTEncoder(self.bundle, self.cfg.dataset, self.cfg.tokenizer.model_copy(update={"add_eos": False}),
                         self.cfg.dataset.quality.model_copy(update={"on_fully_masked": "keep"}))
        coll = DataCollatorForCausalLM(self.tok.pad_token_id, padding_side="right")
        hits = hits_norm = used = 0
        limit = self.cfg.evaluation.max_eval_samples
        with torch.no_grad():
            for rec in es.records[:limit]:
                prompt = f"{rec['question']}\nAnswer:"
                examples = []
                for choice in rec["choices"]:
                    out = enc.encode_plain(prompt, " " + choice)
                    if out.rejection is not None or not out.examples:
                        break
                    examples.append(out.examples[0])
                if len(examples) != len(rec["choices"]):
                    res.skip_reasons["not_encodable"] = res.skip_reasons.get("not_encodable", 0) + 1
                    continue
                batch = {k: v.to(self.device) for k, v in coll(examples).items()}
                nll, _cnt = sequence_nll(model, batch)
                ll = [-float(x) for x in nll]
                norm = [v / max(1, len(c)) for v, c in zip(ll, rec["choices"], strict=True)]
                hits += int(max(range(len(ll)), key=ll.__getitem__) == rec["answer"])
                hits_norm += int(max(range(len(norm)), key=norm.__getitem__) == rec["answer"])
                used += 1
        res.n_skipped = sum(res.skip_reasons.values())
        res.n_evaluated = used
        if used:
            res.text_metrics = {"accuracy": hits / used, "accuracy_norm": hits_norm / used}
            res.notes.append(f"chance level for this set is about {1 / (sum(len(r['choices']) for r in es.records[:limit]) / max(1, len(es.records[:limit]))):.3f}")

    def evaluate_model(self, model: Any, sets: list[EvalSet]) -> dict[str, SetResult]:
        was_training = model.training
        model.eval()
        results: dict[str, SetResult] = {}
        try:
            for es in sets:
                res = SetResult(name=es.name, role=es.role, n_records=len(es.records))
                if es.format == "multiple_choice":
                    self._multiple_choice(model, es, res)
                    results[es.name] = res
                    log.info("evaluated", extra={"set": es.name, "accuracy": res.text_metrics.get("accuracy"), "n": res.n_evaluated})
                    continue
                if "loss" in es.metrics or "perplexity" in es.metrics:
                    self._loss(model, es, res)
                self._generation_metrics(model, es, res, max_examples=self.cfg.evaluation.max_eval_samples or 50)
                results[es.name] = res
                log.info("evaluated", extra={"set": es.name, "loss": res.loss, "ppl": res.perplexity, "n": res.n_evaluated})
        finally:
            if was_training:
                model.train()
        return results

    # ------------------------------------------------------------------ full run
    def run(
        self,
        model: Any,
        sets: list[EvalSet],
        *,
        base_provider: Callable[[], Any] | None = None,
        run_id: str | None = None,
        checkpoint: str | None = None,
        train_dataset_fingerprint: str | None = None,
    ) -> EvaluationReport:
        cfg = self.cfg
        report = EvaluationReport(
            run_id=run_id,
            created_at=now_iso(),
            model={"name_or_path": cfg.model.name_or_path, "revision": cfg.model.revision},
            checkpoint=checkpoint,
            training_method=cfg.training.method,
            tokenizer_fingerprint=self.bundle.fingerprint,
            train_dataset_fingerprint=train_dataset_fingerprint,
            generation=self.gen.model_dump(),
            eval_sets=[s.info() for s in sets],
            software={k: package_version(k) for k in ("torch", "transformers", "peft", "trl")},
        )
        report.tuned = self.evaluate_model(model, sets)
        if cfg.evaluation.compare_with_base:
            if hasattr(model, "disable_adapter"):
                with model.disable_adapter():
                    report.base = self.evaluate_model(model, sets)
            elif base_provider is not None:
                base = base_provider()
                try:
                    report.base = self.evaluate_model(base, sets)
                finally:
                    del base
            if report.base is not None:
                for name, t in report.tuned.items():
                    b = report.base.get(name)
                    if b is None:
                        continue
                    cmp: dict[str, dict[str, float | None]] = {}
                    for metric in ("loss", "perplexity"):
                        bv, tv = getattr(b, metric), getattr(t, metric)
                        cmp[metric] = {"base": bv, "tuned": tv, "delta": _delta(bv, tv)}
                    for m in sorted(set(t.text_metrics) | set(b.text_metrics)):
                        bv2, tv2 = b.text_metrics.get(m), t.text_metrics.get(m)
                        cmp[m] = {"base": bv2, "tuned": tv2, "delta": _delta(bv2, tv2)}
                    report.comparison[name] = cmp
        return report
