"""Seeding and determinism controls."""

from __future__ import annotations

import os
import random


def seed_everything(seed: int, *, deterministic: bool = False, tf32: bool = False) -> dict[str, object]:
    """Seed python/numpy/torch (+CUDA). ``deterministic`` trades speed for reproducible kernels."""
    random.seed(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    applied: dict[str, object] = {"seed": seed, "deterministic": deterministic}
    try:
        import numpy as np

        np.random.seed(seed % (2**32))
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cuda.matmul.allow_tf32 = tf32
            torch.backends.cudnn.allow_tf32 = tf32
            applied["tf32"] = tf32
        if deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    try:
        from transformers import set_seed

        set_seed(seed)
    except ImportError:
        pass
    return applied
