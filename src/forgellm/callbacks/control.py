"""Control callbacks: graceful stop, NaN/Inf guard, guaranteed final checkpoint/eval."""

from __future__ import annotations

import math
from typing import Any

from transformers import TrainerCallback

from forgellm.core.stop import StopFlag
from forgellm.errors import NonFiniteLossError
from forgellm.log import get_logger

log = get_logger("callbacks.control")


class StopFlagCallback(TrainerCallback):
    """When the stop flag is set (signal/CLI), checkpoint at the end of the step and stop."""

    def __init__(self, flag: StopFlag) -> None:
        self.flag = flag

    def _check(self, control: Any) -> Any:
        if self.flag.is_set():
            control.should_save = True
            control.should_training_stop = True
        return control

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        return self._check(control)

    def on_epoch_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        return self._check(control)


class NaNGuardCallback(TrainerCallback):
    """Raise :class:`NonFiniteLossError` when training diverges.

    * non-finite ``loss`` / ``eval_loss``: always fatal, immediately.
    * non-finite ``grad_norm``: fatal immediately for bf16/fp32. Under **fp16 dynamic loss scaling** an inf
      grad-norm is *expected* while the scaler searches for a workable scale (the optimizer step is skipped), so up to
      ``tolerate_grad_overflows`` consecutive occurrences are tolerated and logged, then it becomes fatal.

    The offending (possibly corrupted) state is never checkpointed; the last good checkpoint stays resumable.
    """

    def __init__(self, tolerate_grad_overflows: int = 0) -> None:
        self.tolerate = tolerate_grad_overflows
        self.consecutive_grad_overflows = 0

    @staticmethod
    def _bad(v: Any) -> bool:
        return isinstance(v, int | float) and not isinstance(v, bool) and not math.isfinite(v)

    def _fail(self, key: str, v: Any, step: int) -> NonFiniteLossError:
        return NonFiniteLossError(
            f"non-finite {key}={v} at step {step}. Typical causes: learning rate too high, "
            "fp16 overflow (try bf16), bad data, or a corrupted checkpoint. Resume from the last good "
            "checkpoint after lowering the learning rate.",
            details={"key": key, "value": str(v), "step": step},
        )

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        logs = logs or {}
        for key in ("loss", "eval_loss"):
            if self._bad(logs.get(key)):
                raise self._fail(key, logs[key], state.global_step)
        if "grad_norm" in logs:
            if self._bad(logs["grad_norm"]):
                self.consecutive_grad_overflows += 1
                if self.consecutive_grad_overflows > self.tolerate:
                    raise self._fail("grad_norm", logs["grad_norm"], state.global_step)
                log.warning(
                    "non-finite grad_norm tolerated (fp16 loss-scale search; optimizer step skipped)",
                    extra={"step": state.global_step, "consecutive": self.consecutive_grad_overflows, "limit": self.tolerate},
                )
            else:
                self.consecutive_grad_overflows = 0
        return control


class FinalStepCallback(TrainerCallback):
    """Ensure the run ends with an evaluation and a complete, resumable checkpoint."""

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        if state.max_steps and state.global_step >= state.max_steps:
            if args.save_strategy != "no":
                control.should_save = True
            if getattr(args, "eval_strategy", "no") != "no":
                control.should_evaluate = True
        return control
