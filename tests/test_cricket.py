"""American cricket rules: marks, scoring, closure, win."""

import pytest

from dart_scorer.config import parse_game
from dart_scorer.game import (
    ALL_CRICKET_KEYS,
    CricketGameState,
    cricket_marks_for,
    cricket_target,
    new_game,
)
from dart_scorer.scorer import parse_score as p


def test_parse_game_cricket():
    assert parse_game("cricket") == "cricket"
    assert parse_game("Cricket") == "cricket"
    assert parse_game("501") == 501
    with pytest.raises(Exception):
        parse_game("999")


def test_cricket_target_and_marks():
    assert cricket_target(p("T20")) == 20
    assert cricket_marks_for(p("T20")) == 3
    assert cricket_target(p("S5")) is None
    assert cricket_target(p("25")) == "bull"
    assert cricket_marks_for(p("25")) == 1
    assert cricket_marks_for(p("50")) == 2


def test_close_segment_with_singles():
    g = CricketGameState.new(["A", "B"])
    g.add_dart(p("S20"))
    g.add_dart(p("S20"))
    assert g.player.marks[20] == 2
    g.add_dart(p("S20"))
    assert g.player.marks[20] == 3


def test_double_and_triple_marks():
    g = CricketGameState.new(["A"])
    g.add_dart(p("D20"))
    assert g.player.marks[20] == 2
    g.add_dart(p("T19"))
    assert g.player.marks[19] == 3


def test_score_on_open_opponent_segment():
    g = CricketGameState.new(["A", "B"])
    g.add_dart(p("S20"))
    g.add_dart(p("D20"))
    assert g.player.marks[20] == 3
    assert g.player.points == 0
    g.add_dart(p("T20"))
    assert g.player.points == 60
    g.next_turn()
    g.add_dart(p("S19"))
    g.next_turn()
    g.add_dart(p("S20"))
    assert g.player.points == 80


def test_no_points_when_opponent_closed():
    g = CricketGameState.new(["A", "B"])
    for _ in range(3):
        g.add_dart(p("S20"))
    g.next_turn()
    for _ in range(3):
        g.add_dart(p("S20"))
    g.next_turn()
    g.add_dart(p("T20"))
    assert g.player.points == 0


def test_partial_close_then_score():
    g = CricketGameState.new(["A", "B"])
    g.add_dart(p("S20"))
    g.add_dart(p("S20"))
    g.add_dart(p("T20"))
    assert g.player.marks[20] == 3
    assert g.player.points == 40


def test_win_requires_all_closed_and_leading_points():
    g = CricketGameState.new(["A", "B"])
    for key in ALL_CRICKET_KEYS:
        g.players[0].marks[key] = 3
    g.players[0].points = 15
    g.players[1].points = 10
    assert g._check_win(g.players[0])
    g.players[1].points = 15
    assert not g._check_win(g.players[0])


def test_win_via_add_dart():
    g = CricketGameState.new(["A", "B"])
    for key in ALL_CRICKET_KEYS:
        g.players[0].marks[key] = 3
    g.players[0].points = 25
    g.players[1].points = 0
    g._snapshot_turn_start()
    r = g.add_dart(p("S20"))
    assert r.status == "win" and g.winner == "A"


def test_new_game_factory():
    assert isinstance(new_game(["A"], "cricket"), CricketGameState)
    from dart_scorer.game import GameState

    assert isinstance(new_game(["A"], 501), GameState)


def test_undo_cricket():
    g = CricketGameState.new(["A", "B"])
    g.add_dart(p("S20"))
    g.add_dart(p("D20"))
    g.add_dart(p("T20"))
    assert g.player.marks[20] == 3 and g.player.points == 60
    g.undo()
    assert g.player.marks[20] == 3 and g.player.points == 0


def test_turn_full():
    g = CricketGameState.new(["A"])
    for _ in range(3):
        g.add_dart(p("S20"))
    assert g.add_dart(p("S19")).status == "turn_full"
