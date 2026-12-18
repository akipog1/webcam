import cv2
import numpy as np
import pytest

from dart_scorer import board
from dart_scorer.config import DetectorConfig
from dart_scorer.replay import format_table, main, parse_expected, replay
from dart_scorer.sources import Recorder, VideoFile
from synth import AIMS, H, W, add_dart, calibrated, cfg, ground_truth, render_board, to_cam


@pytest.fixture(scope="module")
def scene():
    _, h = ground_truth()
    cal, _ = calibrated(h)
    empty = render_board(h)
    frames = [empty.copy() for _ in range(8)]  # empty board; baseline at frame 5
    cur = empty.copy()
    for _, aim in AIMS:
        add_dart(cur, to_cam(h, aim))
        frames += [cur.copy() for _ in range(15)]
    frames += [empty.copy() for _ in range(12)]  # darts pulled
    cur = empty.copy()
    add_dart(cur, to_cam(h, board.polar_to_canvas(30 * board.PX_PER_MM, 200)))
    frames += [cur.copy() for _ in range(15)]  # first dart of next turn
    return cal, frames


def test_parse_expected():
    got = parse_expected("T20, D16 S5  # comment\n50\n5\n")
    assert [s.label for s in got] == ["T20", "D16", "S5", "Bullseye", "S5"]
    with pytest.raises(ValueError):
        parse_expected("T99")


def test_replay_matches_expected(scene):
    cal, frames = scene
    res = replay(frames, cal, cfg(), parse_expected("T20 D16 S5 S19"), baseline_frame=5)
    assert res.passed and res.accuracy == 1.0 and len(res.rows) == 4
    assert res.rows[0].frame > 5 and res.frames == len(frames)
    assert "4/4 correct" in format_table(res)


def test_replay_rejects_bad_baseline(scene):
    cal, frames = scene
    with pytest.raises(ValueError, match="baseline-frame"):
        replay(frames, cal, cfg(), baseline_frame=0)
    with pytest.raises(ValueError, match="past the end"):
        replay(frames, cal, cfg(), baseline_frame=len(frames) + 1)


def test_replay_flags_wrong_miss_and_extra(scene):
    cal, frames = scene
    res = replay(frames, cal, cfg(), parse_expected("T20 D1 S5"), baseline_frame=5)
    verdicts = [(r.expected.label if r.expected else None, r.ok) for r in res.rows]
    assert verdicts == [("T20", True), ("D1", False), ("S5", True), (None, False)]
    table = format_table(res)
    assert "WRONG" in table and "EXTRA" in table and not res.passed
    assert res.accuracy == pytest.approx(2 / 3)

    res = replay(frames[:30], cal, cfg(), parse_expected("T20 D16 S5"), baseline_frame=5)
    assert [r.ok for r in res.rows][-1] is False and "MISS" in format_table(res)


def test_recorder_and_videofile_roundtrip(tmp_path, scene):
    _, frames = scene
    for name in ("clip.avi", "clip.mp4"):
        path = str(tmp_path / name)
        rec = Recorder(path, 30, (W, H))
        for f in frames[:10]:
            rec.write(f)
        rec.write(cv2.resize(frames[0], (320, 240)))  # wrong size is resized, not dropped
        rec.release()
        vf = VideoFile(path)
        assert vf.is_open() and vf.size == (W, H) and not vf.is_live
        n = 0
        while vf.read() is not None:
            n += 1
        assert n == 11
        vf.rewind()
        assert vf.read() is not None
        vf.release()


def test_recorder_bad_path(tmp_path):
    with pytest.raises(OSError):
        Recorder(str(tmp_path / "nope" / "x.mp4"), 30, (W, H))


def test_cli_end_to_end(tmp_path, scene, capsys):
    cal, frames = scene
    clip = str(tmp_path / "clip.avi")
    rec = Recorder(clip, 30, (W, H))
    for f in frames:
        rec.write(f)
    rec.release()
    cal.path = tmp_path / "cal.json"
    cal.frame_size = (W, H)
    cal.save()
    exp = tmp_path / "exp.txt"
    exp.write_text("T20 D16 S5 S19\n")
    common = [clip, "--calibration", str(cal.path), "--settle-frames", "5", "--min-area", "40"]
    assert main(common + ["--expect", str(exp)]) == 0
    assert "4/4 correct" in capsys.readouterr().out
    exp.write_text("T20 D16 S5 T1\n")
    assert main(common + ["--expect", str(exp)]) == 1
    assert main(common + ["--expect", str(exp), "--min-accuracy", "0.75"]) == 0
    assert main(common) == 0  # no --expect: just list detections
    assert main([clip, "--calibration", str(tmp_path / "missing.json")]) == 2
    assert main([str(tmp_path / "none.avi"), "--calibration", str(cal.path)]) == 2
    cal.frame_size = (640, 480)
    cal.save()  # wrong size calibration
    assert main(common) == 2
    cal.frame_size = (W, H)
    cal.save()
    assert main(common + ["--baseline-frame", "0"]) == 2


def test_parse_resize():
    from dart_scorer.replay import parse_resize

    assert parse_resize("1280x720") == (1280, 720)
    assert parse_resize("640X480") == (640, 480)
    for bad in ("1280", "1280x", "x720", "0x720", "1280x-1", "wide", "1x2x3"):
        with pytest.raises(ValueError, match="--resize"):
            parse_resize(bad)


def _write_clip(tmp_path, frames, size=(W, H), name="clip.avi"):
    clip = str(tmp_path / name)
    rec = Recorder(clip, 30, size)
    for f in frames:
        rec.write(cv2.resize(f, size) if (f.shape[1], f.shape[0]) != size else f)
    rec.release()
    return clip


def test_cli_resize_restores_detection_on_upscaled_clip(tmp_path, scene, capsys):
    cal, frames = scene
    clip = _write_clip(tmp_path, frames, size=(1920, 1080))
    cal.path = tmp_path / "cal.json"
    cal.frame_size = (W, H)  # calibration made at the processed (720p) size
    cal.save()
    exp = tmp_path / "exp.txt"
    exp.write_text("T20 D16 S5 S19\n")
    common = [clip, "--calibration", str(cal.path), "--settle-frames", "5", "--min-area", "40"]
    # Without --resize the 720p calibration does not fit the 1080p clip.
    assert main(common + ["--expect", str(exp)]) == 2
    sheet = tmp_path / "sheet.png"
    assert (
        main(common + ["--expect", str(exp), "--resize", "1280x720", "--proof-sheet", str(sheet)])
        == 0
    )
    assert "4/4 correct" in capsys.readouterr().out
    assert sheet.exists() and sheet.stat().st_size > 0
    with pytest.raises(SystemExit) as exc:
        main(common + ["--resize", "huge"])
    assert exc.value.code == 2


def test_cli_auto_calibrate(tmp_path, scene, capsys, monkeypatch):
    cal, frames = scene
    clip = _write_clip(tmp_path, frames)
    exp = tmp_path / "exp.txt"
    exp.write_text("T20 D16 S5 S19\n")
    common = [clip, "--settle-frames", "5", "--min-area", "40", "--expect", str(exp)]

    def fake_auto_fit(self, frame, **kwargs):
        self.set_matrix(cal.H)
        self.frame_size = (frame.shape[1], frame.shape[0])
        return 0.9

    monkeypatch.setattr("dart_scorer.replay.Calibrator.auto_fit", fake_auto_fit)
    assert main(common + ["--auto-calibrate"]) == 0
    out = capsys.readouterr().out
    assert "auto-calibration: confidence 0.90" in out and "4/4 correct" in out

    # --auto-calibrate and an explicit --calibration conflict.
    with pytest.raises(SystemExit) as exc:
        main(common + ["--auto-calibrate", "--calibration", "cal.json"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        main(common + ["--auto-calibrate2"])
    assert exc.value.code == 2

    # No confident fit: clean exit 2, no scores claimed.
    monkeypatch.setattr("dart_scorer.replay.Calibrator.auto_fit", lambda self, frame, **kw: None)
    assert main(common + ["--auto-calibrate"]) == 2
    assert "no confident board fit" in capsys.readouterr().err
