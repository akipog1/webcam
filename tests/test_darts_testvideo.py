"""Real-footage regression: Darts_Testvideo_9_1 must score 3/3 at 1280x720.

The clip is 1920x1080, so frames are resized before detection. The saved
calibration and expected scores live in darts_testvideo_9_1/.
"""

from pathlib import Path

import cv2
import pytest

from dart_scorer.calibration import Calibrator
from dart_scorer.config import DetectorConfig
from dart_scorer.replay import format_table, parse_expected, replay
from dart_scorer.sources import VideoFile

ROOT = Path(__file__).resolve().parents[1]
CLIP = ROOT / "Darts_Testvideo_9_1.mp4"
FIXTURE = ROOT / "darts_testvideo_9_1"
PROCESS_SIZE = (1280, 720)


def _resized_frames(vf):
    while (frame := vf.read()) is not None:
        yield cv2.resize(frame, PROCESS_SIZE, interpolation=cv2.INTER_AREA)


def test_darts_testvideo_replay_scores_3_of_3():
    cal_file = FIXTURE / "calibration.json"
    exp_file = FIXTURE / "expected.txt"
    if not CLIP.exists() or not cal_file.exists() or not exp_file.exists():
        pytest.skip("Darts_Testvideo_9_1 fixture not present in this checkout")
    vf = VideoFile(str(CLIP))
    assert vf.is_open()
    assert vf.size == (1920, 1080)
    cal = Calibrator(str(cal_file))
    assert cal.load(PROCESS_SIZE), "calibration must load for 1280x720 resized frames"
    expected = parse_expected(exp_file.read_text())
    assert [s.label for s in expected] == ["S15", "S1", "D16"]
    try:
        res = replay(
            _resized_frames(vf),
            cal,
            DetectorConfig(camera_side="right"),
            expected,
        )
    finally:
        vf.release()
    assert res.passed and res.accuracy == 1.0, format_table(res)
    assert [row.got.label for row in res.rows if row.got] == ["S15", "S1", "D16"]
    assert res.frames == 246
