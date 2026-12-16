"""--proof-sheet: replay writes a visual proof sheet of the same run."""

from pathlib import Path

import cv2
import pytest

from dart_scorer.proof_sheet import write_proof_sheet
from dart_scorer.replay import ReplayResult, Row, main, parse_expected, replay
from dart_scorer.sources import Recorder
from synth import AIMS, H, W, add_dart, calibrated, cfg, ground_truth, render_board, to_cam

ROOT = Path(__file__).resolve().parents[1]
CLIP_DIR = ROOT / "dart_test_clip"


def _scene():
    _, h = ground_truth()
    cal, _ = calibrated(h)
    empty = render_board(h)
    frames = [empty.copy() for _ in range(8)]
    cur = empty.copy()
    for _, aim in AIMS:
        add_dart(cur, to_cam(h, aim))
        frames += [cur.copy() for _ in range(15)]
    return cal, frames


def test_capture_frames_is_opt_in():
    cal, frames = _scene()
    res = replay(frames, cal, cfg(), parse_expected("T20 D16 S5"))
    assert res.passed
    assert all(r.image is None and r.tip is None for r in res.rows)
    assert res.sample_image is None

    res = replay(frames, cal, cfg(), parse_expected("T20 D16 S5"), capture_frames=True)
    assert res.passed
    assert all(r.image is not None and r.tip is not None for r in res.rows)
    assert res.sample_image is not None and res.sample_frame == 5


def test_write_proof_sheet_no_detections(tmp_path):
    res = ReplayResult([Row(1, parse_expected("T20")[0], None, None, None)], frames=10)
    out = write_proof_sheet(res, tmp_path / "nested" / "sheet.png", title="empty - proof sheet")
    img = cv2.imread(str(out))
    assert img is not None and img.shape[1] == 1560


def test_cli_proof_sheet_is_optional(tmp_path, capsys):
    cal, frames = _scene()
    clip = str(tmp_path / "clip.avi")
    rec = Recorder(clip, 30, (W, H))
    for f in frames:
        rec.write(f)
    rec.release()
    cal.path = tmp_path / "cal.json"
    cal.frame_size = (W, H)
    cal.save()
    common = [clip, "--calibration", str(cal.path), "--settle-frames", "5", "--min-area", "40"]

    # Default off: unchanged behaviour, no sheet mentioned or written.
    assert main(common) == 0
    assert "proof sheet" not in capsys.readouterr().out
    assert list(tmp_path.glob("*.png")) == []

    # Detected-only run (no --expect) still writes a sheet, exit 0.
    sheet = tmp_path / "out" / "sheet.png"
    assert main(common + ["--proof-sheet", str(sheet)]) == 0
    assert f"proof sheet: {sheet}" in capsys.readouterr().out
    img = cv2.imread(str(sheet))
    assert img is not None and img.shape[1] == 1560


def test_cli_proof_sheet_real_clip_6_of_6(tmp_path, capsys):
    clip = CLIP_DIR / "test_clip.mp4"
    cal_file = CLIP_DIR / "calibration.json"
    exp_file = CLIP_DIR / "expected.txt"
    if not clip.exists() or not cal_file.exists() or not exp_file.exists():
        pytest.skip("real test clip not present in this checkout")
    sheet = tmp_path / "proof" / "test_clip-proof-sheet.png"
    rc = main(
        [
            str(clip),
            "--expect",
            str(exp_file),
            "--calibration",
            str(cal_file),
            "--proof-sheet",
            str(sheet),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "6/6 correct (100%), 430 frames" in out
    assert f"proof sheet: {sheet}" in out
    assert sheet.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    img = cv2.imread(str(sheet))
    assert img is not None and img.shape[1] == 1560 and img.shape[0] > 0
