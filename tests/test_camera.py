"""Camera source logic tested against a fake cv2.VideoCapture (no hardware, no driver needed).

What is checked: open once, reopen when device / size change, send exposure to the driver only when it changed,
reopen once when a read fails (unplugged / virtual camera restarted), clear errors, and release on close().
The real camera is exercised separately by `SeeLab.exe --selfcheck --hardware`.
Run: python -m unittest tests.test_camera -v
"""
import unittest
from unittest import mock

import cv2
import numpy as np

from seelab.core.nodes import source as src


class FakeCap:
    """Stands in for cv2.VideoCapture. Class-level lists record what the node did."""
    instances: list = []
    openable = True
    fail_reads_on_first = 0          # number of failed reads before frames come back (simulates a dropout)

    def __init__(self, device, backend=None):
        self.device, self.backend, self.sets, self.released, self.reads = device, backend, [], False, 0
        self._opened = FakeCap.openable
        self.size = (640, 480)
        FakeCap.instances.append(self)

    def isOpened(self):
        return self._opened

    def set(self, prop, value):
        self.sets.append((prop, value))
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            self.size = (int(value), self.size[1])
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            self.size = (self.size[0], int(value))
        return True

    def read(self):
        self.reads += 1
        if self.device == 0 and FakeCap.fail_reads_on_first and len(FakeCap.instances) == 1 and self.reads <= FakeCap.fail_reads_on_first:
            return False, None
        if not self._opened:
            return False, None
        return True, np.full((self.size[1], self.size[0], 3), self.reads % 255, np.uint8)

    def release(self):
        self.released = True


class CameraTest(unittest.TestCase):
    def setUp(self):
        FakeCap.instances, FakeCap.openable, FakeCap.fail_reads_on_first = [], True, 0
        p = mock.patch.object(src.cv2, "VideoCapture", FakeCap)
        p.start()
        self.addCleanup(p.stop)
        self.node = src.CameraSource("cam")
        self.addCleanup(self.node.close)

    def test_opens_once_and_reports_size(self):
        for _ in range(3):
            out = self.node.process([])
        self.assertEqual(len(FakeCap.instances), 1)
        self.assertEqual(out.shape, (480, 640, 3))
        self.assertEqual(self.node.info["text"], "640x480")

    def test_size_change_reopens_and_releases_old(self):
        self.node.process([])
        self.node.set_param("width", 320)
        self.node.set_param("height", 240)
        out = self.node.process([])
        self.assertEqual(len(FakeCap.instances), 2)
        self.assertTrue(FakeCap.instances[0].released)
        self.assertEqual(out.shape, (240, 320, 3))

    def test_device_change_reopens(self):
        self.node.process([])
        self.node.set_param("device", 1)
        self.node.process([])
        self.assertEqual([c.device for c in FakeCap.instances], [0, 1])

    def test_exposure_is_sent_only_when_changed(self):
        self.node.process([])
        cap = FakeCap.instances[0]
        n = len(cap.sets)
        self.node.process([])
        self.assertEqual(len(cap.sets), n)                              # nothing new on an unchanged frame
        self.node.set_param("auto_exposure", False)
        self.node.set_param("exposure", -7)
        self.node.process([])
        self.assertIn((cv2.CAP_PROP_EXPOSURE, -7), cap.sets)
        self.assertIn((cv2.CAP_PROP_AUTO_EXPOSURE, src._AUTO_EXPOSURE[1]), cap.sets)
        n = len(cap.sets)
        self.node.process([])
        self.assertEqual(len(cap.sets), n)

    def test_cannot_open_gives_clear_error_and_leaves_no_handle(self):
        FakeCap.openable = False
        with self.assertRaises(RuntimeError) as cm:
            self.node.process([])
        self.assertIn("0", str(cm.exception))
        self.assertTrue(FakeCap.instances[0].released)
        FakeCap.openable = True                                         # plugged in later: the next run works without restarting
        self.assertEqual(self.node.process([]).shape, (480, 640, 3))

    def test_read_dropout_reopens_once(self):
        FakeCap.fail_reads_on_first = 1
        out = self.node.process([])                                     # first read fails, the node reopens and succeeds
        self.assertEqual(out.shape, (480, 640, 3))
        self.assertEqual(len(FakeCap.instances), 2)
        self.assertTrue(FakeCap.instances[0].released)

    def test_persistent_read_failure_raises(self):
        FakeCap.fail_reads_on_first = 0
        self.node.process([])
        for c in FakeCap.instances:
            c._opened = False
        FakeCap.openable = False
        with self.assertRaises(RuntimeError):
            self.node.process([])

    def test_close_releases(self):
        self.node.process([])
        self.node.close()
        self.assertTrue(FakeCap.instances[0].released)
        self.node.close()                                               # closing twice is harmless


if __name__ == "__main__":
    unittest.main()
