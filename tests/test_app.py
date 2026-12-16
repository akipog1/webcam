"""Drive the real App loop headlessly: video in, scripted key presses, GUI calls stubbed."""

import cv2
import pytest

from dart_scorer import app as app_mod
from dart_scorer.config import AppConfig, DetectorConfig
from dart_scorer.game import GameState
from dart_scorer.scorer import parse_score
from dart_scorer.sources import Recorder, VideoFile
from synth import AIMS, H, W, add_dart, calibrated, ground_truth, render_board, to_cam


@pytest.fixture
def clip(tmp_path):
    _, h = ground_truth()
    cal, _ = calibrated(h)
    cal.path = tmp_path / "cal.json"
    cal.frame_size = (W, H)
    cal.save()
    empty = render_board(h)
    path = str(tmp_path / "clip.avi")
    rec = Recorder(path, 30, (W, H))
    for _ in range(6):
        rec.write(empty)
    cur = empty.copy()
    for _, aim in AIMS:
        add_dart(cur, to_cam(h, aim))
        for _ in range(15):
            rec.write(cur)
    rec.release()
    return path, str(cal.path)


def test_app_releases_camera_when_video_cannot_open(tmp_path, monkeypatch):
    """Fix 1: an early return (camera/video will not open) must still
    release the source and close windows instead of leaking them."""
    destroyed = []
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: destroyed.append(True))
    cfg = AppConfig(
        video=str(tmp_path / "missing.mp4"),
        calibration_file=str(tmp_path / "missing.json"),
        log_file=str(tmp_path / "t.csv"),
        players=["A"],
    )
    a = app_mod.App(cfg)
    a.run()  # must return cleanly, not raise
    assert destroyed == [True]


def test_app_replays_clip_and_scores(clip, tmp_path, monkeypatch):
    path, calfile = clip
    calls = {"n": 0}

    def wait_key(_ms):
        calls["n"] += 1
        return ord("b") if calls["n"] == 4 else 255  # baseline while the board is empty

    for name in ("namedWindow", "setMouseCallback", "imshow", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, lambda *a, **k: None)
    monkeypatch.setattr(cv2, "waitKey", wait_key)

    cfg = AppConfig(
        video=path,
        calibration_file=calfile,
        log_file=str(tmp_path / "t.csv"),
        record=str(tmp_path / "rec.avi"),
        players=["A"],
        detector=DetectorConfig(settle_frames=5),
    )
    a = app_mod.App(cfg)
    a.run()

    assert [s.label for s in a.game.turn_darts] == ["T20", "D16", "S5"]
    assert a.game.player.remaining == 501 - 97
    lines = open(cfg.log_file).read().splitlines()
    assert len(lines) == 4  # header + 3 throws
    rec = VideoFile(cfg.record)  # session was recorded for replay
    assert rec.is_open() and rec.size == (W, H)


class _FlakyCam:
    """Live camera that drops out once, then delivers frames again."""

    is_live = True
    size = (1280, 720)

    def __init__(self, frames):
        self.frames = list(frames)

    def read(self):
        return self.frames.pop(0) if self.frames else None

    def is_open(self):
        return True


def _bare_app():
    a = object.__new__(app_mod.App)
    a.game = GameState.new(["A", "B"], 501)
    a.game.add_dart(parse_score("T20"))
    return a


def test_camera_lost_prompt_retry_preserves_game(monkeypatch):
    import numpy as np

    a = _bare_app()
    shown = []
    keys = iter([255, ord("R")])  # ignore other keys, uppercase R retries
    monkeypatch.setattr(cv2, "imshow", lambda win, img: shown.append((win, img.shape)))
    monkeypatch.setattr(cv2, "waitKey", lambda ms: next(keys))
    frame = np.zeros((720, 1280, 3), np.uint8)
    cam = _FlakyCam([None, frame])  # lost once (reconnect exhausted), then back
    assert a._read_frame(cam, "Camera", "Dart Scorer") is frame
    assert shown and shown[0][0] == "Dart Scorer"
    # Game state survived the dropout untouched.
    assert a.game.player.remaining == 441
    assert [s.label for s in a.game.turn_darts] == ["T20"]


def test_camera_lost_prompt_quit_returns_none(monkeypatch):
    a = _bare_app()
    monkeypatch.setattr(cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(cv2, "waitKey", lambda ms: ord("Q"))
    assert a._read_frame(_FlakyCam([None]), "Camera", "Dart Scorer") is None
    assert a.game.player.remaining == 441
