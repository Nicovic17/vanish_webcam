import threading
import time
import unittest

from local_app.gesture_worker import GestureWorker


def wait_for(worker, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = worker.take()
        if result is not None:
            return result
        time.sleep(0.002)
    raise AssertionError("worker produced no result")


class GestureWorkerTests(unittest.TestCase):
    def test_inline_mode_returns_result_on_the_same_call(self):
        worker = GestureWorker(threaded=False)
        self.assertTrue(worker.submit("tag", lambda a, b: a + b, 2, 3))
        self.assertEqual(worker.take(), ("tag", 5))
        self.assertIsNone(worker.take())
        worker.close()

    def test_check_runs_off_the_calling_thread(self):
        worker = GestureWorker()
        try:
            caller = threading.get_ident()
            worker.submit("t", threading.get_ident)
            tag, ident = wait_for(worker)
            self.assertEqual(tag, "t")
            self.assertNotEqual(ident, caller)
        finally:
            worker.close()

    def test_submit_does_not_block_and_skips_while_busy(self):
        release = threading.Event()
        worker = GestureWorker()
        try:
            started = time.monotonic()
            self.assertTrue(worker.submit(1, lambda: release.wait(2) and "slow"))
            self.assertLess(time.monotonic() - started, 0.05)  # video thread never waits
            self.assertTrue(worker.busy)
            self.assertFalse(worker.submit(2, lambda: "dropped"))
            self.assertIsNone(worker.take())
            release.set()
            self.assertEqual(wait_for(worker), (1, "slow"))
            self.assertFalse(worker.busy)
        finally:
            release.set()
            worker.close()

    def test_errors_are_raised_on_the_video_thread(self):
        worker = GestureWorker()
        try:
            def fail():
                raise RuntimeError("model failed")
            worker.submit(None, fail)
            deadline = time.monotonic() + 2
            with self.assertRaisesRegex(RuntimeError, "model failed"):
                while time.monotonic() < deadline:
                    worker.take()
                    time.sleep(0.002)
            self.assertFalse(worker.busy)
        finally:
            worker.close()

    def test_close_waits_for_a_running_check(self):
        finished = threading.Event()
        worker = GestureWorker()

        def slow():
            time.sleep(0.1)
            finished.set()

        worker.submit(None, slow)
        time.sleep(0.01)
        worker.close()
        self.assertTrue(finished.is_set())
        self.assertFalse(worker.submit(None, slow))


if __name__ == "__main__":
    unittest.main()
