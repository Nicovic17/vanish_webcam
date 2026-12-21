"""Run slow hand/face model checks off the video thread.

MediaPipe hand detection takes 15-60 ms per check on an M1. Run on the video
thread, every check freezes the preview for that long, which shows as stutter.
The worker runs one check at a time in the background: the video loop hands it
the newest frame when it is idle and picks up the answer on a later frame.
"""
from __future__ import annotations

import threading
from typing import Any, Callable


class GestureWorker:
    """One background check at a time; the newest finished result is kept.

    With ``threaded=False`` each check runs inline inside ``submit``, so
    ``take`` returns it on the same frame. Tests use that for determinism.
    """

    def __init__(self, threaded: bool = True) -> None:
        self._threaded = threaded
        self._cond = threading.Condition()
        self._job: tuple[Any, Callable, tuple] | None = None
        self._result: tuple[Any, Any] | None = None
        self._error: BaseException | None = None
        self._busy = False
        self._closed = False
        self._thread: threading.Thread | None = None
        if threaded:
            self._thread = threading.Thread(target=self._loop, name="gesture-worker", daemon=True)
            self._thread.start()

    @property
    def busy(self) -> bool:
        with self._cond:
            return self._busy

    def submit(self, tag: Any, fn: Callable, *args) -> bool:
        """Start ``fn(*args)``; return False if a check is still running.

        Every model object passed in must be used only through this worker,
        because MediaPipe tasks are not safe to call from two threads.
        """
        if not self._threaded:
            self._result = (tag, fn(*args))
            return True
        with self._cond:
            if self._busy or self._closed:
                return False
            self._busy = True
            self._job = (tag, fn, args)
            self._cond.notify()
        return True

    def take(self) -> tuple[Any, Any] | None:
        """Return ``(tag, value)`` of a finished check once, else None.

        An exception raised by the check is re-raised here, on the video thread.
        """
        with self._cond:
            if self._error is not None:
                error, self._error = self._error, None
                raise error
            result, self._result = self._result, None
            return result

    def close(self) -> None:
        """Stop the thread, waiting for a running check so models can be closed safely."""
        with self._cond:
            self._closed = True
            self._cond.notify()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def _loop(self) -> None:
        while True:
            with self._cond:
                while self._job is None and not self._closed:
                    self._cond.wait()
                if self._closed:
                    return
                tag, fn, args = self._job
                self._job = None
            try:
                value = fn(*args)
            except BaseException as error:  # surfaced to the video thread by take()
                with self._cond:
                    self._error = error
                    self._busy = False
                continue
            with self._cond:
                self._result = (tag, value)
                self._busy = False
