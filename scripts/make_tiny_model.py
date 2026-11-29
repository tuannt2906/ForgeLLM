"""Create a tiny random local model + tokenizer (and optional demo datasets) for CPU demos and tests.

    python scripts/make_tiny_model.py --out models_local/tiny-llama --family llama --data-dir examples/tiny_cpu/data

The weights are random: this validates plumbing (train/checkpoint/resume/evaluate/export), not quality.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from forgellm.testing import (
    FAMILY_KWARGS,
    make_tiny_model,
    synthetic_chat_rows,
    synthetic_preference_rows,
    write_jsonl,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--family", default="llama", choices=sorted(FAMILY_KWARGS))
    ap.add_argument("--style", default="chatml", choices=["chatml", "llama"])
    ap.add_argument("--data-dir", type=Path, default=None, help="also write train/validation/test (chat) and pref_* JSONL files")
    ap.add_argument("--rows", type=int, default=200)
    args = ap.parse_args()

    model_dir = make_tiny_model(args.out, family=args.family, style=args.style)
    print(f"tiny {args.family} model written to {model_dir}")
    if args.data_dir:
        rows = synthetic_chat_rows(args.rows, seed=1)
        n = len(rows)
        write_jsonl(args.data_dir / "train.jsonl", rows[: int(n * 0.8)])
        write_jsonl(args.data_dir / "validation.jsonl", rows[int(n * 0.8) : int(n * 0.9)])
        write_jsonl(args.data_dir / "test.jsonl", rows[int(n * 0.9) :])
        prefs = synthetic_preference_rows(args.rows, seed=2)
        write_jsonl(args.data_dir / "pref_train.jsonl", prefs[: int(n * 0.9)])
        write_jsonl(args.data_dir / "pref_validation.jsonl", prefs[int(n * 0.9) :])
        print(f"demo datasets written to {args.data_dir}")


if __name__ == "__main__":
    main()
