"""Sequence packing: concatenate whole examples into bins of at most ``max_len`` tokens.

* Examples are never split (truncation already happened upstream).
* ``position_ids`` restart at 0 for each packed example (required for FlashAttention-2 varlen).
* The first label of every example after the first is masked, otherwise it would be predicted from the
  last token of the *previous* example (cross-example contamination of the loss).
* Without FlashAttention-2 the attention mask is NOT block-diagonal: tokens may attend to earlier
  packed examples. Preflight warns about this.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

IGNORE_INDEX = -100


def pack_examples(examples: Iterable[dict[str, list[int]]], max_len: int) -> Iterator[dict[str, list[int]]]:
    ids: list[int] = []
    labels: list[int] = []
    pos: list[int] = []

    def flush() -> dict[str, list[int]]:
        return {"input_ids": ids.copy(), "labels": labels.copy(), "position_ids": pos.copy()}

    for ex in examples:
        n = len(ex["input_ids"])
        if n > max_len:
            raise ValueError(f"example of {n} tokens exceeds max_len {max_len}; truncate before packing")
        if ids and len(ids) + n > max_len:
            yield flush()
            ids.clear()
            labels.clear()
            pos.clear()
        lab = list(ex["labels"])
        if ids and lab:
            lab[0] = IGNORE_INDEX
        ids.extend(ex["input_ids"])
        labels.extend(lab)
        pos.extend(range(n))
    if ids:
        yield flush()
