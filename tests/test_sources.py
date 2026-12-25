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

    def set(self, prop, value):
        self.props = getattr(self, "props", {})
        self.props[prop] = value
        return True

    def get(self, prop):
        props = getattr(self, "props", {})
        if prop in props:
            return props[prop]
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


def test_lock_exposure_sets_manual_mode_and_value(fake_cv2):
    fake_cv2.scripts = [[(True, FRAME)]]
    cam = sources.Camera(cfg(lock_exposure=True, exposure=12.0, gain=3.0))
    props = fake_cv2.created[0].props
    assert props[sources.cv2.CAP_PROP_AUTO_EXPOSURE] == 0.25
    assert props[sources.cv2.CAP_PROP_EXPOSURE] == 12.0
    assert props[sources.cv2.CAP_PROP_GAIN] == 3.0
    assert cam.is_open()


def test_lock_exposure_falls_back_when_manual_mode_is_rejected(fake_cv2, monkeypatch):
    def set_prop(self, prop, value):
        self.props = getattr(self, "props", {})
        if prop == sources.cv2.CAP_PROP_AUTO_EXPOSURE and value == 0.25:
            return False
        self.props[prop] = value
        return True

    monkeypatch.setattr(fake_cv2, "set", set_prop)
    fake_cv2.scripts = [[(True, FRAME)]]
    sources.Camera(cfg(lock_exposure=True))
    assert fake_cv2.created[0].props[sources.cv2.CAP_PROP_AUTO_EXPOSURE] == 0


def test_reconnect_reapplies_exposure_lock(fake_cv2):
    fake_cv2.scripts = [[(True, FRAME), (False, None)], [(True, FRAME)]]
    cam = sources.Camera(cfg(lock_exposure=True, exposure=8.0, gain=2.0))
    assert cam.read() is not None
    assert cam.read() is not None
    assert len(fake_cv2.created) == 2
    props = fake_cv2.created[1].props
    assert props[sources.cv2.CAP_PROP_AUTO_EXPOSURE] == 0.25
    assert props[sources.cv2.CAP_PROP_EXPOSURE] == 8.0
    assert props[sources.cv2.CAP_PROP_GAIN] == 2.0


def test_gain_alone_does_not_force_manual_exposure(fake_cv2):
    fake_cv2.scripts = [[(True, FRAME)]]
    sources.Camera(cfg(gain=4.0))
    props = fake_cv2.created[0].props
    assert sources.cv2.CAP_PROP_AUTO_EXPOSURE not in props
    assert props[sources.cv2.CAP_PROP_GAIN] == 4.0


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
