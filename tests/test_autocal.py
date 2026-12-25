"""Unit tests for automatic board detection sanity gates."""

import cv2
import numpy as np
import pytest

from dart_scorer import autocal, board
from dart_scorer.calibration import AUTO_MIN_CONFIDENCE, Calibrator
from synth import ground_truth, render_board


@pytest.fixture(scope="module")
def synth_frame():
    _, h2c = ground_truth()
    return render_board(h2c)


def test_detect_board_passes_on_synthetic_board(synth_frame):
    res = autocal.detect_board(synth_frame)
    assert res is not None
    assert res.confidence >= AUTO_MIN_CONFIDENCE
    assert autocal.sanity_check(
        synth_frame, res.H, bull_img=None, mean_edge_px=res.mean_edge_px
    ) is None


def test_outer_quad_rejects_bowtie():
    bowtie = np.array([[0.0, 0.0], [100.0, 100.0], [100.0, 0.0], [0.0, 100.0]], np.float64)
    assert not autocal._outer_quad_ok(bowtie)


def test_sanity_check_rejects_bad_outer_quad(synth_frame, monkeypatch):
    res = autocal.detect_board(synth_frame)
    assert res is not None
    monkeypatch.setattr(autocal, "_outer_quad_ok", lambda _anchors: False)
    reason = autocal.sanity_check(synth_frame, res.H, mean_edge_px=res.mean_edge_px)
    assert reason is not None
    assert "quad" in reason


def test_sanity_rejects_bull_drift(synth_frame):
    res = autocal.detect_board(synth_frame)
    assert res is not None
    bull_cam = cv2.perspectiveTransform(
        np.array([[board.CENTER]], np.float32), np.linalg.inv(res.H)
    )[0, 0]
    shifted = (bull_cam[0] + 80.0, bull_cam[1] + 80.0)
    reason = autocal.sanity_check(
        synth_frame, res.H, bull_img=shifted, mean_edge_px=res.mean_edge_px
    )
    assert reason is not None
    assert "bull" in reason


def test_sanity_rejects_high_anchor_edge_distance(synth_frame, monkeypatch):
    res = autocal.detect_board(synth_frame)
    assert res is not None

    def huge(_ch, _h, _pts, _trunc):
        return 999.0

    monkeypatch.setattr(autocal, "_chamfer_mean_at_canvas", huge)
    reason = autocal.sanity_check(
        synth_frame, res.H, bull_img=None, mean_edge_px=res.mean_edge_px
    )
    assert reason is not None
    assert "wire anchors" in reason


def test_detect_board_none_when_sanity_fails(synth_frame, monkeypatch):
    monkeypatch.setattr(autocal, "sanity_check", lambda *a, **k: "injected failure")
    assert autocal.detect_board(synth_frame) is None


def test_auto_fit_unchanged_when_detect_returns_none(synth_frame, monkeypatch):
    monkeypatch.setattr(autocal, "detect_board", lambda frame, bull=None: None)
    cal = Calibrator()
    assert cal.auto_fit(synth_frame) is None
    assert cal.H is None


def test_replay_min_confidence_cli(tmp_path, synth_frame, monkeypatch):
    from dart_scorer.replay import main

    clip = tmp_path / "c.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    w = cv2.VideoWriter(str(clip), fourcc, 30.0, (synth_frame.shape[1], synth_frame.shape[0]))
    for _ in range(10):
        w.write(synth_frame)
    w.release()

    calls: list[float] = []

    def capture_auto_fit(self, frame, **kwargs):
        calls.append(kwargs["min_confidence"])
        self.set_matrix(np.eye(3))
        self.frame_size = (frame.shape[1], frame.shape[0])
        return 0.8

    monkeypatch.setattr(Calibrator, "auto_fit", capture_auto_fit)
    assert (
        main(
            [
                str(clip),
                "--auto-calibrate",
                "--auto-calibrate-min-confidence",
                "0.82",
                "--settle-frames",
                "3",
                "--min-area",
                "40",
            ]
        )
        == 0
    )
    assert calls == [0.82]