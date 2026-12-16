"""Real-clip regression test: the recorded clip in dart_test_clip/ must
score 6/6, as HOW_TO_USE.txt promises. This is the Batch 1 verification —
unlike the synthetic tests, it loads a real video and its real calibration."""

from pathlib import Path

import pytest

from dart_scorer.calibration import Calibrator
from dart_scorer.config import DetectorConfig
from dart_scorer.replay import format_table, parse_expected, replay
from dart_scorer.sources import VideoFile

ROOT = Path(__file__).resolve().parents[1]
CLIP_DIR = ROOT / "dart_test_clip"


def _frames(vf):
    while (f := vf.read()) is not None:
        yield f


def test_real_clip_replay_scores_6_of_6():
    clip = CLIP_DIR / "test_clip.mp4"
    cal_file = CLIP_DIR / "calibration.json"
    exp_file = CLIP_DIR / "expected.txt"
    if not clip.exists() or not cal_file.exists() or not exp_file.exists():
        pytest.skip("real test clip not present in this checkout")
    vf = VideoFile(str(clip))
    assert vf.is_open()
    cal = Calibrator(str(cal_file))
    assert cal.load(vf.size), "dart_test_clip calibration must load for the clip size"
    expected = parse_expected(exp_file.read_text())
    assert [s.label for s in expected] == ["T20", "D16", "S5", "Bullseye", "T19", "D6"]
    try:
        res = replay(_frames(vf), cal, DetectorConfig(), expected)
    finally:
        vf.release()
    assert res.passed and res.accuracy == 1.0, format_table(res)
    assert res.frames == 430
