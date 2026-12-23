"""Run the gesture models beside the video, so that a frame never waits for them."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor


class RecognitionWorker:
    """One frame at a time; frames that arrive while the models are busy are skipped."""

    def __init__(self, recognize) -> None:
        self.recognize = recognize
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="gesture")
        self.pending = None

    @property
    def idle(self) -> bool:
        return self.pending is None

    def submit(self, context, *args) -> None:
        """Start ``recognize(*args)``; ``context`` comes back with its result."""
        self.pending = self.pool.submit(self.recognize, *args), context

    def poll(self):
        """Return ``(result, context)`` once, when ready. Errors are raised here."""
        if self.pending is None or not self.pending[0].done():
            return None
        future, context = self.pending
        self.pending = None
        return future.result(), context

    def close(self) -> None:
        self.pool.shutdown(wait=True)
