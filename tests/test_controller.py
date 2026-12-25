import csv

import numpy as np
import pytest

from dart_scorer import board
from dart_scorer.calibration import Calibrator
from dart_scorer.config import DetectorConfig, parse_args, parse_bool
from dart_scorer.controller import Action, Controller, ThrowLogger, effective_throws
from dart_scorer.detector import DartDetector, State
from dart_scorer.game import GameState

FRAME = np.full((60, 80), 100, np.uint8)


def flat(sector_mid_angle, r_mm):
    return board.polar_to_canvas(r_mm * board.PX_PER_MM, sector_mid_angle)


@pytest.fixture
def ctl(tmp_path):
    cal = Calibrator(str(tmp_path / "c.json"))
    det = DartDetector(DetectorConfig(shadow_v_only=False))
    det.capture_baseline(FRAME)
    log = ThrowLogger(str(tmp_path / "throws.csv"))
    c = Controller(GameState.new(["A", "B"], 501), det, cal, log)
    c.csv = tmp_path / "throws.csv"
    return c


def rows(c):
    with c.csv.open() as f:
        return list(csv.DictReader(f))


def key(c, text):
    for ch in text:
        c.handle_key(ord(ch), FRAME)


def test_score_updates_game_marks_and_csv(ctl):
    s = ctl.score((10, 20), flat(0, 103))
    assert s.label == "T20" and ctl.game.player.remaining == 441
    assert len(ctl.marks) == 1
    r = rows(ctl)
    assert (
        len(r) == 1
        and r[0]["label"] == "T20"
        and r[0]["source"] == "auto"
        and r[0]["raw_x"] == "10.0"
    )


def test_score_advances_turn_after_detector_rearms_on_removal(ctl):
    """Fix 5: after 3 darts are pulled, the detector re-arms and the next
    dart starts a new turn instead of being silently dropped."""
    for _ in range(3):
        ctl.score((0, 0), flat(0, 103))
    assert ctl.game.player.name == "A"
    ctl.det.rearmed_after_removal = True
    s = ctl.score((0, 0), flat(0, 103))
    assert s is not None and s.label == "T20"
    assert ctl.game.player.name == "B" and len(ctl.game.turn_darts) == 1
    assert len(ctl.marks) == 1 and len(rows(ctl)) == 4


def test_throw_logger_failures_do_not_crash_game(tmp_path, ctl):
    """Fix 6: a log path in a missing directory must not end the game."""
    bad = ThrowLogger(str(tmp_path / "missing-dir" / "throws.csv"))
    ctl.logger = bad
    s = ctl.score((0, 0), flat(0, 103))
    assert s is not None and s.label == "T20"
    assert ctl.game.player.remaining == 441
    # A log that becomes unwritable mid-game is skipped, not fatal.
    ctl.logger = ThrowLogger(str(tmp_path / "throws.csv"))
    ctl.logger._broken = True
    assert ctl.score((0, 0), flat(0, 103)) is not None


def test_rejected_darts_not_logged_or_marked(ctl):
    """Regression: darts after the turn is full used to be logged and marked."""
    for _ in range(3):
        ctl.score((0, 0), flat(0, 103))
    assert ctl.score((0, 0), flat(0, 103)) is None
    assert len(rows(ctl)) == 3 and len(ctl.marks) == 3
    assert "Turn over" in ctl.message


def test_darts_after_bust_not_logged(ctl):
    ctl.game.players[0].remaining = ctl.game.turn_start_remaining = 20
    ctl.score((0, 0), flat(0, 103))  # T20 -> bust
    assert ctl.game.busted
    assert ctl.score((0, 0), flat(0, 103)) is None
    assert len(rows(ctl)) == 1


def test_undo_pops_mark_logs_void_and_rearms(ctl):
    for _ in range(3):
        ctl.score((0, 0), flat(0, 103))
    ctl.det.state = State.WAIT_REMOVAL
    ctl.det.darts_this_turn = 3
    ctl.handle_key(ord("u"), FRAME)
    assert len(ctl.marks) == 2 and ctl.game.player.remaining == 501 - 120
    assert ctl.det.state == State.WAIT_THROW and ctl.det.darts_this_turn == 2
    assert rows(ctl)[-1]["source"] == "undo"
    assert ctl.handle_key(ord("u"), FRAME) is Action.CONTINUE


def test_undo_with_nothing_to_undo(ctl):
    assert ctl.undo(FRAME) is False


def test_board_click_overrides_last_dart(ctl):
    ctl.board_click(*flat(0, 103))  # nothing thrown: ignored
    assert rows(ctl) == []
    ctl.score((0, 0), flat(0, 103))
    ctl.board_click(*flat(342, 135))  # S5
    assert ctl.game.turn_darts[-1].label == "S5" and ctl.game.player.remaining == 496
    assert ctl.marks[-1][1].label == "S5" and len(ctl.marks) == 1
    assert rows(ctl)[-1]["source"] == "click_override"


def test_typed_override_replaces_last_dart(ctl):
    ctl.score((0, 0), flat(0, 103))
    key(ctl, "e")
    assert ctl.edit_buffer == ""
    key(ctl, "d16")
    assert ctl.edit_buffer == "D16"
    ctl.handle_key(13, FRAME)
    assert ctl.edit_buffer is None and ctl.game.turn_darts[-1].label == "D16"
    assert rows(ctl)[-1]["source"] == "key_override"


def test_typed_score_with_no_dart_adds_one_with_mark(ctl):
    key(ctl, "eb")  # B = bull
    ctl.handle_key(13, FRAME)
    assert ctl.game.player.remaining == 451 and len(ctl.marks) == 1 and ctl.marks[0][0] is None
    ctl.undo(FRAME)
    assert ctl.marks == [] and ctl.game.player.remaining == 501


def test_typed_invalid_cancel_backspace(ctl):
    key(ctl, "et")
    ctl.handle_key(13, FRAME)
    # A typo keeps the buffer so it can be corrected, not retyped from scratch.
    assert "Invalid entry" in ctl.message and ctl.edit_buffer == "T" and rows(ctl) == []
    key(ctl, "20")
    ctl.handle_key(13, FRAME)
    assert ctl.edit_buffer is None and ctl.game.turn_darts[-1].label == "T20"
    ctl.undo(FRAME)
    key(ctl, "es5")
    ctl.handle_key(8, FRAME)
    assert ctl.edit_buffer == "S"
    ctl.handle_key(27, FRAME)
    assert ctl.edit_buffer is None
    key(ctl, "e")
    ctl.handle_key(ord("z"), FRAME)  # not an allowed character
    ctl.handle_key(255, FRAME)
    assert ctl.edit_buffer == ""


def test_typed_score_ignored_after_game_won(ctl):
    ctl.game.winner = "A"  # finished game, new empty turn
    key(ctl, "e20")
    ctl.handle_key(13, FRAME)
    assert ctl.marks == [] and rows(ctl) == [] and "Ignored" in ctl.message


def test_next_turn_baseline_quit_recalibrate(ctl):
    ctl.score((0, 0), flat(0, 103))
    ctl.handle_key(ord("n"), FRAME)
    assert ctl.game.player.name == "B" and ctl.marks == [] and "B to throw" in ctl.message
    ctl.det.state = State.WAIT_BASELINE
    ctl.handle_key(ord("b"), FRAME)
    assert ctl.det.state == State.WAIT_THROW
    assert ctl.handle_key(ord("c"), FRAME) is Action.RECALIBRATE
    ctl.after_recalibrate()
    assert ctl.det.state == State.WAIT_BASELINE
    assert ctl.handle_key(ord("q"), FRAME) is Action.QUIT


def test_throw_logger_does_not_rewrite_header(tmp_path):
    p = str(tmp_path / "t.csv")
    ThrowLogger(p)
    ThrowLogger(p)
    assert len(open(p).read().splitlines()) == 1


def test_parse_args_rejects_invalid_tip_method_and_camera_side():
    with pytest.raises(SystemExit):
        parse_args(["--tip-method", "sideways"])
    with pytest.raises(SystemExit):
        parse_args(["--camera-side", "diagonal"])
    with pytest.raises(ValueError, match="invalid tip_method"):
        DetectorConfig(tip_method="sideways")
    with pytest.raises(ValueError, match="invalid camera_side"):
        DetectorConfig(camera_side="diagonal")


def test_parse_args_defaults_and_overrides():
    cfg = parse_args([])
    assert cfg.game == 501 and cfg.double_out and cfg.video == "" and cfg.record == ""
    cfg = parse_args(
        [
            "--game",
            "301",
            "--no-double-out",
            "--players",
            "X",
            "Y",
            "Z",
            "--diff-threshold",
            "40",
            "--shadow-v-only",
            "false",
            "--tip-method",
            "lowest",
            "--camera-side",
            "left",
            "--video",
            "a.mp4",
            "--record",
            "b.avi",
        ]
    )
    assert (cfg.game, cfg.double_out, cfg.players) == (301, False, ["X", "Y", "Z"])
    assert parse_args(["--game", "cricket"]).game == "cricket"
    assert cfg.detector.diff_threshold == 40 and cfg.detector.shadow_v_only is False
    assert cfg.detector.tip_method == "lowest" and cfg.detector.camera_side == "left"
    assert cfg.video == "a.mp4" and cfg.record == "b.avi"
    locked = parse_args(["--lock-exposure", "--exposure", "12.5", "--gain", "3"])
    assert locked.lock_exposure and locked.exposure == 12.5 and locked.gain == 3.0
    implied = parse_args(["--exposure", "9"])
    assert implied.lock_exposure and implied.exposure == 9.0 and implied.gain is None
    defaults = parse_args([])
    assert defaults.lock_exposure is False and defaults.exposure is None and defaults.gain is None


def test_parse_bool_explicit_values():
    assert parse_bool("false") is False
    assert parse_bool("0") is False
    assert parse_bool("true") is True
    assert parse_bool("yes") is True
    with pytest.raises(Exception):
        parse_bool("maybe")


def test_uppercase_command_keys_work_like_lowercase(ctl):
    ctl.score((0, 0), flat(0, 103))
    assert ctl.handle_key(ord("U"), FRAME) is Action.CONTINUE
    assert ctl.game.turn_darts == []
    ctl.handle_key(ord("B"), FRAME)
    assert ctl.det.state == State.WAIT_THROW
    ctl.handle_key(ord("N"), FRAME)
    assert ctl.game.player.name == "B"
    assert ctl.handle_key(ord("C"), FRAME) is Action.RECALIBRATE
    ctl.handle_key(ord("E"), FRAME)
    assert ctl.edit_buffer == ""
    ctl.handle_key(27, FRAME)
    assert ctl.handle_key(ord("Q"), FRAME) is Action.QUIT


def test_typed_miss_and_del_backspace(ctl):
    key(ctl, "em")  # M = miss, as parse_score accepts
    assert ctl.edit_buffer == "M"
    ctl.handle_key(127, FRAME)  # DEL, the other common backspace code
    assert ctl.edit_buffer == ""
    key(ctl, "m")
    ctl.handle_key(13, FRAME)
    assert ctl.game.turn_darts[-1].label == "Miss"
    assert ctl.game.player.remaining == 501


def test_manual_dart_counts_in_detector_and_undo_reverses_it(ctl):
    key(ctl, "eb")
    ctl.handle_key(13, FRAME)
    assert ctl.det.darts_this_turn == 1 and ctl.det.state == State.WAIT_THROW
    ctl.undo(FRAME)
    assert ctl.det.darts_this_turn == 0 and ctl.marks == []


def test_effective_throws_undo_then_rethrow_matches_final_score(ctl):
    ctl.score((0, 0), flat(0, 103))  # T20
    ctl.undo(FRAME)
    ctl.score((0, 0), flat(342, 135))  # S5 re-throw
    eff = effective_throws(rows(ctl))
    assert [r["label"] for r in eff] == ["S5"]
    assert sum(int(r["points"]) for r in eff) == 501 - ctl.game.player.remaining


def test_effective_throws_override_then_undo_then_rethrow(ctl):
    ctl.score((0, 0), flat(0, 103))  # T20 auto
    key(ctl, "ed16")
    ctl.handle_key(13, FRAME)  # corrected to D16
    eff = effective_throws(rows(ctl))
    assert [r["label"] for r in eff] == ["D16"]
    assert sum(int(r["points"]) for r in eff) == 501 - ctl.game.player.remaining
    ctl.undo(FRAME)
    assert effective_throws(rows(ctl)) == []
    ctl.score((0, 0), flat(342, 135))  # S5
    eff = effective_throws(rows(ctl))
    assert [r["label"] for r in eff] == ["S5"]
    assert sum(int(r["points"]) for r in eff) == 501 - ctl.game.player.remaining
