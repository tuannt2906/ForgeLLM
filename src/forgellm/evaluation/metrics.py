"""Evaluation metrics.

Perplexity = exp( sum(NLL over all target tokens) / (number of target tokens) ) over the *whole*
evaluation set - NOT the exponential of an example-weighted mean of per-batch losses.
It is only meaningful for causal-LM token losses on the same tokenizer; for preference data it is
reported as ``None`` (see ``chosen_*`` metrics instead).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

IGNORE_INDEX = -100
_MAX_EXP = 700.0  # exp(709) overflows float64


def perplexity(total_nll: float, total_tokens: int) -> float | None:
    if total_tokens <= 0:
        return None
    avg = total_nll / total_tokens
    return float("inf") if avg > _MAX_EXP else math.exp(avg)


def sequence_nll(model: Any, batch: dict[str, Any], *, seq2seq: bool = False) -> tuple[Any, Any]:
    """Return (per-example summed NLL, per-example target-token count) for a padded batch."""
    import torch
    import torch.nn.functional as F

    if seq2seq:  # the model builds the decoder inputs from the labels (shifted right): no extra shift here
        out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=batch["labels"])
        logits = out.logits.float()
        labels = batch["labels"]
    else:
        out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], **({"position_ids": batch["position_ids"]} if "position_ids" in batch else {}))
        logits = out.logits[:, :-1, :].float()
        labels = batch["labels"][:, 1:]
    nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=IGNORE_INDEX, reduction="none")
    nll = nll.view(labels.shape)
    mask = (labels != IGNORE_INDEX).to(nll.dtype)
    return (nll * mask).sum(dim=1), mask.sum(dim=1).to(torch.long)


# ----------------------------------------------------------------------------- text metrics
_WS = re.compile(r"\s+")


def _norm(s: str) -> str:
    return _WS.sub(" ", s.strip().lower())


def exact_match(pred: str, ref: str) -> float:
    return float(_norm(pred) == _norm(ref))


def contains(pred: str, ref: str) -> float:
    return float(_norm(ref) in _norm(pred)) if _norm(ref) else 0.0


def token_f1(pred: str, ref: str) -> float:
    p, r = _norm(pred).split(), _norm(ref).split()
    if not p or not r:
        return float(p == r)
    common = Counter(p) & Counter(r)
    n = sum(common.values())
    if n == 0:
        return 0.0
    prec, rec = n / len(p), n / len(r)
    return 2 * prec * rec / (prec + rec)


def rouge_l(pred: str, ref: str) -> float:
    """ROUGE-L F1 over whitespace tokens (longest common subsequence)."""
    p, r = _norm(pred).split(), _norm(ref).split()
    if not p or not r:
        return float(p == r)
    prev = [0] * (len(r) + 1)
    for tp in p:
        cur = [0]
        for j, tr in enumerate(r, start=1):
            cur.append(prev[j - 1] + 1 if tp == tr else max(prev[j], cur[-1]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    prec, rec = lcs / len(p), lcs / len(r)
    return 2 * prec * rec / (prec + rec)


TEXT_METRICS = {"exact_match": exact_match, "contains": contains, "token_f1": token_f1, "rouge_l": rouge_l}
