"""JSON save/load for in-progress X01 games."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

from .game import GameState, Player
from .scorer import Score

log = logging.getLogger("dart_scorer")

_FORMAT_VERSION = 1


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


def game_state_to_dict(g: GameState) -> dict[str, Any]:
    return {
        "version": _FORMAT_VERSION,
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


def game_state_from_dict(data: dict[str, Any]) -> GameState:
    if data.get("version") != _FORMAT_VERSION:
        raise ValueError(f"unsupported game state version: {data.get('version')!r}")
    players = [
        Player(
            name=str(p["name"]),
            remaining=int(p["remaining"]),
            darts_thrown=int(p.get("darts_thrown", 0)),
            points_scored=int(p.get("points_scored", 0)),
        )
        for p in data["players"]
    ]
    g = GameState(
        start=int(data["start"]),
        double_out=bool(data["double_out"]),
        players=players,
        current=int(data["current"]),
        turn_darts=[_score_from_dict(s) for s in data["turn_darts"]],
        turn_start_remaining=int(data["turn_start_remaining"]),
        busted=bool(data["busted"]),
        winner=data.get("winner"),
    )
    if g.winner is not None:
        g.winner = str(g.winner)
    return g


def save_game_state(path: str, game: GameState) -> None:
    """Write game state to JSON. Failures are logged, not raised."""
    if not path:
        return
    p = Path(path)
    try:
        p.write_text(json.dumps(game_state_to_dict(game), indent=2))
        log.debug("game state saved to %s", p)
    except OSError as e:
        log.warning("cannot save game state %s: %s", p, e)


def load_game_state(path: str) -> Optional[GameState]:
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
