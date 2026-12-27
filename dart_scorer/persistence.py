"""JSON save/load for in-progress X01 and cricket games."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional, Union

from .game import ALL_CRICKET_KEYS, CricketGameState, CricketPlayer, GameState, Player
from .scorer import Score

log = logging.getLogger("dart_scorer")

_FORMAT_VERSION = 1

SavedGame = Union[GameState, CricketGameState]


def _score_to_dict(s: Score) -> dict[str, Any]:
    return {
        "label": s.label,
        "points": s.points,
        "ring": s.ring,
        "sector": s.sector,
        "multiplier": s.multiplier,
    }


def _score_from_dict(d: dict[str, Any]) -> Score:
    return Score(
        label=str(d["label"]),
        points=int(d["points"]),
        ring=str(d["ring"]),
        sector=None if d.get("sector") is None else int(d["sector"]),
        multiplier=int(d["multiplier"]),
    )


def _marks_to_dict(marks: dict[Union[int, str], int]) -> dict[str, int]:
    return {str(k): int(marks[k]) for k in ALL_CRICKET_KEYS}


def _marks_from_dict(raw: Any) -> dict[Union[int, str], int]:
    if not isinstance(raw, dict):
        raise ValueError("cricket marks must be an object")
    marks: dict[Union[int, str], int] = {}
    for key in ALL_CRICKET_KEYS:
        if str(key) not in raw and key not in raw:
            raise ValueError(f"cricket marks missing {key}")
        value = raw[str(key)] if str(key) in raw else raw[key]
        marks[key] = int(value)
        if marks[key] < 0:
            raise ValueError(f"cricket marks for {key} must be >= 0")
    return marks


def game_state_to_dict(g: SavedGame) -> dict[str, Any]:
    if isinstance(g, CricketGameState):
        return _cricket_to_dict(g)
    return _x01_to_dict(g)


def _x01_to_dict(g: GameState) -> dict[str, Any]:
    return {
        "version": _FORMAT_VERSION,
        "mode": "x01",
        "start": g.start,
        "double_out": g.double_out,
        "current": g.current,
        "turn_start_remaining": g.turn_start_remaining,
        "busted": g.busted,
        "winner": g.winner,
        "players": [
            {
                "name": p.name,
                "remaining": p.remaining,
                "darts_thrown": p.darts_thrown,
                "points_scored": p.points_scored,
            }
            for p in g.players
        ],
        "turn_darts": [_score_to_dict(s) for s in g.turn_darts],
    }


def _cricket_to_dict(g: CricketGameState) -> dict[str, Any]:
    return {
        "version": _FORMAT_VERSION,
        "mode": "cricket",
        "current": g.current,
        "winner": g.winner,
        "players": [
            {
                "name": p.name,
                "marks": _marks_to_dict(p.marks),
                "points": p.points,
                "darts_thrown": p.darts_thrown,
                "points_scored": p.points_scored,
            }
            for p in g.players
        ],
        "turn_darts": [_score_to_dict(s) for s in g.turn_darts],
        "turn_start": [
            {"marks": _marks_to_dict(marks), "points": int(points)}
            for marks, points in g.turn_start
        ],
    }


def game_state_from_dict(data: dict[str, Any]) -> SavedGame:
    if data.get("version") != _FORMAT_VERSION:
        raise ValueError(f"unsupported game state version: {data.get('version')!r}")
    mode = data.get("mode", "x01")
    if mode == "cricket":
        return _cricket_from_dict(data)
    if mode == "x01":
        return _x01_from_dict(data)
    raise ValueError(f"unsupported game state mode: {mode!r}")


def _x01_from_dict(data: dict[str, Any]) -> GameState:
    players = [
        Player(
            name=str(p["name"]),
            remaining=int(p["remaining"]),
            darts_thrown=int(p.get("darts_thrown", 0)),
            points_scored=int(p.get("points_scored", 0)),
        )
        for p in data["players"]
    ]
    if not players:
        raise ValueError("x01 game state needs at least one player")
    current = int(data["current"])
    if current < 0 or current >= len(players):
        raise ValueError(f"x01 current player {current} is out of range")
    g = GameState(
        start=int(data["start"]),
        double_out=bool(data["double_out"]),
        players=players,
        current=current,
        turn_darts=[_score_from_dict(s) for s in data["turn_darts"]],
        turn_start_remaining=int(data["turn_start_remaining"]),
        busted=bool(data["busted"]),
        winner=data.get("winner"),
    )
    if g.winner is not None:
        g.winner = str(g.winner)
    return g


def _cricket_from_dict(data: dict[str, Any]) -> CricketGameState:
    players = [
        CricketPlayer(
            name=str(p["name"]),
            marks=_marks_from_dict(p["marks"]),
            points=int(p["points"]),
            darts_thrown=int(p.get("darts_thrown", 0)),
            points_scored=int(p.get("points_scored", 0)),
        )
        for p in data["players"]
    ]
    if not players:
        raise ValueError("cricket game state needs at least one player")
    current = int(data["current"])
    if current < 0 or current >= len(players):
        raise ValueError(f"cricket current player {current} is out of range")
    turn_start_raw = data["turn_start"]
    if not isinstance(turn_start_raw, list) or len(turn_start_raw) != len(players):
        raise ValueError("cricket turn_start must have one entry per player")
    turn_start = [(_marks_from_dict(item["marks"]), int(item["points"])) for item in turn_start_raw]
    winner = data.get("winner")
    return CricketGameState(
        players=players,
        current=current,
        turn_darts=[_score_from_dict(s) for s in data["turn_darts"]],
        turn_start=turn_start,
        winner=None if winner is None else str(winner),
    )


def save_game_state(path: str, game: SavedGame) -> None:
    """Write game state to JSON. Failures are logged, not raised."""
    if not path:
        return
    p = Path(path)
    tmp = p.with_name(p.name + ".tmp")
    try:
        tmp.write_text(json.dumps(game_state_to_dict(game), indent=2))
        tmp.replace(p)
        log.debug("game state saved to %s", p)
    except OSError as e:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        log.warning("cannot save game state %s: %s", p, e)


def load_game_state(path: str) -> Optional[SavedGame]:
    """Load game state from JSON, or None if missing/invalid."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        raw = p.read_text()
    except OSError as e:
        log.warning("cannot read game state %s: %s", p, e)
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        log.warning("bad game state file %s: %s", p, e)
        return None
    if not isinstance(data, dict):
        log.warning("bad game state file %s: expected object", p)
        return None
    try:
        return game_state_from_dict(data)
    except (KeyError, TypeError, ValueError) as e:
        log.warning("invalid game state in %s: %s", p, e)
        return None
