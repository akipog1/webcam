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
    assert (
        autocal.sanity_check(synth_frame, res.H, bull_img=None, mean_edge_px=res.mean_edge_px)
        is None
    )


def _board_with_colored_doubles():
    """Synthetic board whose doubles alternate red/green like a real board."""
    _, h2c = ground_truth()
    canvas = np.full((board.CANVAS_SIZE,) * 2 + (3,), 60, np.uint8)
    c = (int(board.CENTER[0]), int(board.CENTER[1]))
    cv2.circle(canvas, c, int(board.DOUBLE_OUTER_PX) + 40, (30, 30, 30), -1)
    for i in range(20):
        a0, a1 = i * 18 - 9 - 90, i * 18 + 9 - 90
        bed = (200, 200, 200) if i % 2 else (40, 40, 40)
        cv2.ellipse(canvas, c, (int(board.DOUBLE_OUTER_PX),) * 2, 0, a0, a1, bed, -1)
        ring = (0, 0, 220) if i % 2 == 0 else (0, 180, 0)
        cv2.ellipse(
            canvas,
            c,
            (int(board.DOUBLE_OUTER_PX),) * 2,
            0,
            a0,
            a1,
            ring,
            int(board.DOUBLE_OUTER_PX - board.DOUBLE_INNER_PX),
        )
    for r in board.RING_RADII_PX:
        cv2.circle(canvas, c, int(round(r)), (0, 0, 200), 2)
    return cv2.warpPerspective(canvas, h2c, (synth_frame_size()[0], synth_frame_size()[1]))


def synth_frame_size():
    from synth import H, W

    return W, H


def test_detect_board_finds_a_rotated_board():
    frame = _board_with_colored_doubles()
    h, w = frame.shape[:2]
    # Wedge brightness and double-ring colour both repeat every 36 degrees, so
    # sector 20 is the peak nearest image-up. 14 degrees stays inside that basin
    # (half a sector is 18 degrees); a larger spin would name a different sector.
    angle = 14
    rot = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rotated = cv2.warpAffine(frame, rot, (w, h), borderValue=(70, 70, 70))
    res = autocal.detect_board(rotated)
    assert res is not None
    assert res.confidence >= AUTO_MIN_CONFIDENCE
    # Canvas 20-centre must land on the physical 20 after the image rotation.
    _, h2c = ground_truth()
    twenty = board.polar_to_canvas(300.0, 0.0)
    cam = cv2.perspectiveTransform(np.array([[twenty]], np.float32), h2c)[0, 0]
    rotated_twenty = cv2.transform(np.array([[cam]], np.float32), rot)[0, 0]
    mapped = cv2.perspectiveTransform(np.array([[rotated_twenty]], np.float32), res.H)[0, 0]
    assert abs(mapped[0] - twenty[0]) < 25
    assert abs(mapped[1] - twenty[1]) < 25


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
    reason = autocal.sanity_check(synth_frame, res.H, bull_img=None, mean_edge_px=res.mean_edge_px)
    assert reason is not None
    assert "wire anchors" in reason


def test_detect_board_none_when_sanity_fails(synth_frame, monkeypatch):
    monkeypatch.setattr(autocal, "sanity_check", lambda *a, **k: "injected failure")
    assert autocal.detect_board(synth_frame) is None


def test_auto_fit_unchanged_when_detect_returns_none(synth_frame, monkeypatch):
    monkeypatch.setattr(autocal, "detect_board", lambda frame, bull=None, twenty=None: None)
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


def _mapped_twenty_error(frame, H, rot) -> float:
    _, h2c = ground_truth()
    twenty = board.polar_to_canvas(board.DOUBLE_OUTER_PX, 0.0)
    cam = cv2.perspectiveTransform(np.array([[twenty]], np.float32), h2c)[0, 0]
    rotated_twenty = cv2.transform(np.array([[cam]], np.float32), rot)[0, 0]
    mapped = cv2.perspectiveTransform(np.array([[rotated_twenty]], np.float32), H)[0, 0]
    return float(np.hypot(mapped[0] - twenty[0], mapped[1] - twenty[1]))


def test_rotated_board_without_hint_mislabels_twenty():
    frame = _board_with_colored_doubles()
    h, w = frame.shape[:2]
    rot = cv2.getRotationMatrix2D((w / 2, h / 2), 90, 1.0)
    rotated = cv2.warpAffine(frame, rot, (w, h), borderValue=(70, 70, 70))
    res = autocal.detect_board(rotated)
    assert res is not None
    assert _mapped_twenty_error(rotated, res.H, rot) > 80


def test_twenty_hint_labels_a_board_rotated_ninety_degrees():
    frame = _board_with_colored_doubles()
    h, w = frame.shape[:2]
    rot = cv2.getRotationMatrix2D((w / 2, h / 2), 90, 1.0)
    rotated = cv2.warpAffine(frame, rot, (w, h), borderValue=(70, 70, 70))
    _, h2c = ground_truth()
    bull = cv2.perspectiveTransform(np.array([[board.CENTER]], np.float32), h2c)[0, 0]
    twenty = board.polar_to_canvas(board.DOUBLE_OUTER_PX, 0.0)
    twenty_cam = cv2.perspectiveTransform(np.array([[twenty]], np.float32), h2c)[0, 0]
    bull_r = cv2.transform(np.array([[bull]], np.float32), rot)[0, 0]
    twenty_r = cv2.transform(np.array([[twenty_cam]], np.float32), rot)[0, 0]
    res = autocal.detect_board(
        rotated,
        bull=(float(bull_r[0]), float(bull_r[1])),
        twenty=(float(twenty_r[0]), float(twenty_r[1])),
    )
    assert res is not None
    assert res.confidence >= AUTO_MIN_CONFIDENCE
    assert _mapped_twenty_error(rotated, res.H, rot) < 25
    assert autocal._twenty_hint_ok(res.H, (float(twenty_r[0]), float(twenty_r[1])))


def test_auto_fit_forwards_twenty_hint(synth_frame, monkeypatch):
    seen = {}

    def capture(frame, bull=None, twenty=None):
        seen["bull"] = bull
        seen["twenty"] = twenty
        return None

    monkeypatch.setattr(autocal, "detect_board", capture)
    cal = Calibrator()
    assert cal.auto_fit(synth_frame, bull=(10.0, 20.0), twenty=(30.0, 40.0)) is None
    assert seen == {"bull": (10.0, 20.0), "twenty": (30.0, 40.0)}


def test_twenty_hint_ok_rejects_wrong_sector():
    H = np.eye(3, dtype=np.float64)
    twenty = board.polar_to_canvas(board.DOUBLE_OUTER_PX, 0.0)
    six = board.polar_to_canvas(board.DOUBLE_OUTER_PX, 90.0)
    assert autocal._twenty_hint_ok(H, twenty)
    assert not autocal._twenty_hint_ok(H, six)
    assert not autocal._twenty_hint_ok(H, board.CENTER)
