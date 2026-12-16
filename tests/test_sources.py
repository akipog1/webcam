"""Camera open/release/reconnect behaviour, with a fake VideoCapture."""

import numpy as np
import pytest

from dart_scorer import sources
from dart_scorer.config import AppConfig

FRAME = np.full((720, 1280, 3), 100, np.uint8)


class FakeCapture:
    """Scripted cv2.VideoCapture stand-in.

    ``frames`` is a queue of read() results; each new capture created by the
    factory pops the next script from ``scripts``.
    """

    scripts: list[list] = []
    created: list["FakeCapture"] = []

    def __init__(self, index):
        self.index = index
        self.frames = list(self.scripts.pop(0)) if self.scripts else []
        self.opened = True
        self.released = False
        self.created.append(self)

    def set(self, *args):
        return True

    def get(self, prop):
        return 30.0

    def isOpened(self):
        return self.opened and not self.released

    def read(self):
        if self.frames:
            return self.frames.pop(0)
        return False, None

    def release(self):
        self.released = True


@pytest.fixture
def fake_cv2(monkeypatch):
    FakeCapture.scripts = []
    FakeCapture.created = []
    monkeypatch.setattr(sources.cv2, "VideoCapture", FakeCapture)
    return FakeCapture


def cfg(**kw):
    return AppConfig(max_reconnect_attempts=3, reconnect_delay=0, **kw)


def test_open_returns_false_when_no_frame_delivered(fake_cv2):
    fake_cv2.scripts = [[(False, None)]]
    cam = sources.Camera(cfg())
    assert cam.is_open() is False
    assert cam.cap is None
    assert fake_cv2.created[0].released


def test_open_prefetches_first_frame(fake_cv2):
    fake_cv2.scripts = [[(True, FRAME)]]
    cam = sources.Camera(cfg())
    assert cam.is_open()
    assert cam.read() is not None  # prefetched frame, no second read needed


def test_release_clears_cap_and_is_idempotent(fake_cv2):
    fake_cv2.scripts = [[(True, FRAME)]]
    cam = sources.Camera(cfg())
    cam.release()
    assert cam.cap is None and cam.is_open() is False
    cam.release()  # second release must not raise
    assert cam.read() is None  # a released camera stays released


def test_read_reconnects_after_frame_failure(fake_cv2):
    # Opens with a frame, then fails; the reconnect open delivers a frame.
    fake_cv2.scripts = [[(True, FRAME), (False, None)], [(True, FRAME)]]
    cam = sources.Camera(cfg())
    assert cam.read() is not None  # prefetched
    assert cam.read() is not None  # failed read -> reconnect -> prefetched frame
    assert len(fake_cv2.created) == 2


def test_read_returns_none_after_reconnect_attempts_exhausted(fake_cv2):
    fake_cv2.scripts = [[(True, FRAME)]] + [[(False, None)]] * 5
    cam = sources.Camera(cfg())
    assert cam.read() is not None
    assert cam.read() is None
    assert cam.is_open() is False
