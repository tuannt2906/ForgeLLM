"""Graceful interruption: a stop flag plus optional SIGINT/SIGTERM handlers.

The first signal sets the flag (training saves a checkpoint at the next step boundary and the run
ends as ``interrupted``/resumable); a second signal restores the default behaviour and raises
``KeyboardInterrupt``. Tests exercise the flag directly instead of real signals (Windows-safe).
"""

from __future__ import annotations

import signal
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from types import FrameType

from forgellm.log import get_logger

log = get_logger("core.stop")


class StopFlag:
    def __init__(self) -> None:
        self._event = threading.Event()
        self.reason: str | None = None

    def request(self, reason: str = "requested") -> None:
        self.reason = self.reason or reason
        self._event.set()

    def is_set(self) -> bool:
        return self._event.is_set()

    def clear(self) -> None:
        self._event.clear()
        self.reason = None


@contextmanager
def graceful_signals(flag: StopFlag) -> Iterator[None]:
    """Install handlers while inside the block (main thread only); always restore afterwards."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    names = ["SIGINT", "SIGTERM"] + (["SIGBREAK"] if hasattr(signal, "SIGBREAK") else [])
    sigs = [getattr(signal, n) for n in names if hasattr(signal, n)]
    previous: dict[int, object] = {}

    def handler(signum: int, frame: FrameType | None) -> None:
        if flag.is_set():
            log.warning("second interrupt received: aborting immediately")
            signal.signal(signum, signal.SIG_DFL)
            raise KeyboardInterrupt
        name = signal.Signals(signum).name
        log.warning("interrupt received: saving a checkpoint at the next step, then stopping", extra={"signal": name})
        flag.request(name)

    for s in sigs:
        try:
            previous[s] = signal.getsignal(s)
            signal.signal(s, handler)
        except (ValueError, OSError):
            previous.pop(s, None)
    try:
        yield
    finally:
        for s, old in previous.items():
            try:
                signal.signal(s, old)  # type: ignore[arg-type]
            except (ValueError, OSError):
                pass
