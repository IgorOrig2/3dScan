import os
import sys
import threading
import time
import unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import senseforge_daemon as daemon

class SlowBackend(daemon.Backend):
    def __init__(self):
        super().__init__(1, 1, 30, False)
        self.entered = threading.Event()
        self.release = threading.Event()
        self.reading = False
        self.closed_while_reading = False
        self.closed = False
    def open(self): pass
    def read(self):
        self.reading = True
        self.entered.set()
        self.release.wait(2)
        self.reading = False
        return daemon.Frame([1.0], None, daemon.Intrinsics(1, 1, 0, 0))
    def close(self):
        self.closed_while_reading = self.reading
        self.closed = True

class CaptureLifecycleTests(unittest.TestCase):
    def test_stop_waits_for_frame_read_before_closing_and_drops_late_frame(self):
        backend = SlowBackend()
        capture = daemon.Capture()
        capture.start(backend)
        self.assertTrue(backend.entered.wait(1))
        done = threading.Event()
        def stop():
            capture.stop()
            done.set()
        t = threading.Thread(target=stop)
        t.start()
        time.sleep(.05)
        self.assertFalse(backend.closed)
        backend.release.set()
        self.assertTrue(done.wait(3))
        t.join()
        self.assertTrue(backend.closed)
        self.assertFalse(backend.closed_while_reading)
        self.assertEqual(capture.frames_total, 0)
        self.assertIsNone(capture.backend)

if __name__ == '__main__': unittest.main()
