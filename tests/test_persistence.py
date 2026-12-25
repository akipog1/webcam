"""Round-trip and edge-case tests for JSON game-state persistence."""

import numpy as np
import pytest

from dart_scorer.calibration import Calibrator
from dart_scorer.config import DetectorConfig, parse_args
from dart_scorer.controller import Controller, ThrowLogger
from dart_scorer.detector import DartDetector
from dart_scorer.game import GameState
from dart_scorer.persistence import (
    game_state_from_dict,
    game_state_to_dict,
    load_game_state,
    save_game_state,
)
from dart_scorer.scorer import parse_score as p

FRAME = np.full((60, 80), 100, np.uint8)


@pytest.fixture
def ctl(tmp_path):
    cal = Calibrator(str(tmp_path / "c.json"))
    det = DartDetector(DetectorConfig(shadow_v_only=False))
    det.capture_baseline(FRAME)
    log = ThrowLogger(str(tmp_path / "throws.csv"))
    c = Controller(GameState.new(["A", "B"], 501), det, cal, log)
    c.csv = tmp_path / "throws.csv"
    return c


def flat(sector_mid_angle, r_mm):
    from dart_scorer import board

    return board.polar_to_canvas(r_mm * board.PX_PER_MM, sector_mid_angle)


def test_round_trip_dict():
    g = GameState.new(["Alice", "Bob"], 501)
    for label in ("T20", "T19", "T18"):
        g.add_dart(p(label))
    g.next_turn()
    g.add_dart(p("D16"))
    restored = game_state_from_dict(game_state_to_dict(g))
    assert restored.start == g.start
    assert restored.current == g.current
    assert restored.turn_start_remaining == g.turn_start_remaining
    assert [pl.name for pl in restored.players] == ["Alice", "Bob"]
    assert restored.players[0].remaining == g.players[0].remaining
    assert restored.players[0].darts_thrown == g.players[0].darts_thrown
    assert restored.players[0].points_scored == g.players[0].points_scored
    assert [s.label for s in restored.turn_darts] == [s.label for s in g.turn_darts]
    assert restored.player.remaining == g.player.remaining


def test_bust_and_winner_preserved(tmp_path):
    path = tmp_path / "game.json"

    busted = GameState.new(["A"], 301)
    busted.players[0].remaining = busted.turn_start_remaining = 40
    busted.add_dart(p("T20"))
    assert busted.busted
    save_game_state(str(path), busted)
    loaded = load_game_state(str(path))
    assert loaded is not None
    assert loaded.busted and loaded.player.remaining == 40
    assert [s.label for s in loaded.turn_darts] == ["T20"]

    won = GameState.new(["Champ"], 301)
    won.players[0].remaining = won.turn_start_remaining = 50
    won.add_dart(p("50"))
    assert won.winner == "Champ"
    save_game_state(str(path), won)
    loaded_win = load_game_state(str(path))
    assert loaded_win is not None
    assert loaded_win.winner == "Champ" and loaded_win.player.remaining == 0


def test_controller_persists_on_score_undo_and_next_turn(ctl, tmp_path):
    path = tmp_path / "state.json"
    ctl.game_state_file = str(path)

    ctl.score((0, 0), flat(0, 103))
    assert path.exists()
    on_disk = load_game_state(str(path))
    assert on_disk is not None and on_disk.player.remaining == 441

    ctl.undo(FRAME)
    assert load_game_state(str(path)).player.remaining == 501

    ctl.score((0, 0), flat(0, 103))
    ctl.handle_key(ord("n"), FRAME)
    assert load_game_state(str(path)).player.name == "B"


def test_parse_args_game_state_and_resume():
    cfg = parse_args(["--game-state-file", "saved.json", "--resume"])
    assert cfg.game_state_file == "saved.json" and cfg.resume is True
    cfg2 = parse_args([])
    assert cfg2.game_state_file == "" and cfg2.resume is False
