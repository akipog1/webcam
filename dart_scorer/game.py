"""X01 (301/501/701) and American Cricket game logic."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Literal, Union

from .scorer import Score

CRICKET_TARGETS: tuple[int, ...] = (20, 19, 18, 17, 16, 15)
BULL_TARGET = "bull"
ALL_CRICKET_KEYS: tuple[Union[int, str], ...] = (*CRICKET_TARGETS, BULL_TARGET)
GameMode = Union[int, Literal["cricket"]]


@dataclass
class Player:
    name: str
    remaining: int
    darts_thrown: int = 0
    points_scored: int = 0

    @property
    def three_dart_average(self) -> float:
        return 3.0 * self.points_scored / self.darts_thrown if self.darts_thrown else 0.0


@dataclass
class TurnResult:
    status: str  # ok | bust | win | turn_full
    message: str


@dataclass
class GameState:
    """Tracks scores. Busted turns revert to the turn-start score."""

    start: int = 501
    double_out: bool = True
    players: list[Player] = field(default_factory=list)
    current: int = 0
    turn_darts: list[Score] = field(default_factory=list)
    turn_start_remaining: int = 0
    busted: bool = False
    winner: str | None = None

    @classmethod
    def new(cls, names: list[str], start: int = 501, double_out: bool = True) -> "GameState":
        g = cls(start=start, double_out=double_out, players=[Player(n, start) for n in names])
        g.turn_start_remaining = start
        return g

    @property
    def player(self) -> Player:
        return self.players[self.current]

    @property
    def turn_total(self) -> int:
        return 0 if self.busted else sum(s.points for s in self.turn_darts)

    def _recompute(self) -> TurnResult:
        p = self.player
        rem = self.turn_start_remaining
        self.busted = False
        self.winner = None
        result = TurnResult("ok", "")
        for s in self.turn_darts:
            new = rem - s.points
            if (
                new < 0
                or (self.double_out and new == 1)
                or (new == 0 and self.double_out and not s.is_double)
            ):
                self.busted = True
                rem = self.turn_start_remaining
                result = TurnResult("bust", f"BUST - {p.name} stays on {rem}")
                break
            rem = new
            if rem == 0:
                self.winner = p.name
                result = TurnResult("win", f"{p.name} wins!")
                break
        p.remaining = rem
        return result

    def add_dart(self, score: Score) -> TurnResult:
        if self.winner:
            return TurnResult("win", f"{self.winner} already won")
        if len(self.turn_darts) >= 3 or self.busted:
            return TurnResult("turn_full", "Turn over - press n")
        self.turn_darts.append(score)
        return self._recompute()

    def undo(self) -> bool:
        if not self.turn_darts:
            return False
        self.turn_darts.pop()
        self._recompute()
        return True

    def override_last(self, score: Score) -> TurnResult:
        if not self.turn_darts:
            return TurnResult("ok", "nothing to override")
        self.turn_darts[-1] = score
        return self._recompute()

    @property
    def turn_over(self) -> bool:
        return self.busted or len(self.turn_darts) >= 3 or self.winner is not None

    def next_turn(self) -> None:
        """Commit stats and advance to the next player."""
        p = self.player
        p.darts_thrown += len(self.turn_darts)
        p.points_scored += self.turn_total
        self.turn_darts = []
        self.busted = False
        if self.winner is None:
            self.current = (self.current + 1) % len(self.players)
        self.turn_start_remaining = self.player.remaining


def new_game(
    names: list[str], game: GameMode, double_out: bool = True
) -> "GameState | CricketGameState":
    """Construct the right game state for ``--game``."""
    if game == "cricket":
        return CricketGameState.new(names)
    return GameState.new(names, int(game), double_out)


def cricket_target(score: Score) -> int | str | None:
    """Cricket segment for this dart, or None if it does not count."""
    if score.ring in ("inner_bull", "outer_bull"):
        return BULL_TARGET
    if score.sector in CRICKET_TARGETS:
        return score.sector
    return None


def cricket_marks_for(score: Score) -> int:
    if cricket_target(score) is None:
        return 0
    if score.ring == "inner_bull":
        return 2
    if score.ring == "outer_bull":
        return 1
    return score.multiplier


def cricket_points_per_mark(score: Score) -> int:
    """Point value of one scoring mark from this dart type."""
    marks = cricket_marks_for(score)
    if marks <= 0:
        return 0
    if score.ring == "inner_bull":
        return 25
    if score.ring == "outer_bull":
        return 25
    return score.points // marks


def _all_closed(marks: dict[Union[int, str], int]) -> bool:
    return all(marks[k] >= 3 for k in ALL_CRICKET_KEYS)


@dataclass
class CricketPlayer:
    name: str
    marks: dict[Union[int, str], int] = field(default_factory=dict)
    points: int = 0
    darts_thrown: int = 0
    points_scored: int = 0

    def __post_init__(self) -> None:
        for k in ALL_CRICKET_KEYS:
            self.marks.setdefault(k, 0)

    @property
    def remaining(self) -> int:
        """Alias so live HUD can show cricket points like X01 ``remaining``."""
        return self.points

    @property
    def three_dart_average(self) -> float:
        return 3.0 * self.points_scored / self.darts_thrown if self.darts_thrown else 0.0


@dataclass
class CricketGameState:
    """American cricket: close 20–15 and bull, score on open opponent segments."""

    players: list[CricketPlayer] = field(default_factory=list)
    current: int = 0
    turn_darts: list[Score] = field(default_factory=list)
    #: per-player (marks snapshot, points) at the start of the current turn
    turn_start: list[tuple[dict[Union[int, str], int], int]] = field(default_factory=list)
    winner: str | None = None

    @classmethod
    def new(cls, names: list[str]) -> "CricketGameState":
        g = cls(players=[CricketPlayer(n) for n in names])
        g._snapshot_turn_start()
        return g

    @property
    def mode(self) -> Literal["cricket"]:
        return "cricket"

    @property
    def player(self) -> CricketPlayer:
        return self.players[self.current]

    @property
    def turn_total(self) -> int:
        if not self.turn_darts:
            return 0
        start_pts = self.turn_start[self.current][1]
        return self.player.points - start_pts

    @property
    def turn_over(self) -> bool:
        return len(self.turn_darts) >= 3 or self.winner is not None

    def _snapshot_turn_start(self) -> None:
        self.turn_start = [
            (copy.deepcopy(p.marks), p.points) for p in self.players
        ]

    def _opponents(self, player: CricketPlayer) -> list[CricketPlayer]:
        return [p for p in self.players if p is not player]

    def _apply_one(self, player: CricketPlayer, score: Score) -> tuple[int, str]:
        """Apply one dart; returns (points gained, short status fragment)."""
        target = cricket_target(score)
        if target is None:
            return 0, "not in cricket"
        marks = cricket_marks_for(score)
        ppm = cricket_points_per_mark(score)
        my = player.marks[target]
        gained = 0
        for _ in range(marks):
            if my < 3:
                my += 1
            else:
                if any(o.marks[target] < 3 for o in self._opponents(player)):
                    gained += ppm
            player.marks[target] = my
        player.points += gained
        if gained:
            return gained, f"+{gained} on {target}"
        if my >= 3 and marks:
            return 0, f"closed {target}"
        if marks:
            return 0, f"mark {target} ({my})"
        return 0, ""

    def _check_win(self, player: CricketPlayer) -> bool:
        if not _all_closed(player.marks):
            return False
        return all(player.points > o.points for o in self._opponents(player))

    def _recompute(self) -> TurnResult:
        for i, p in enumerate(self.players):
            p.marks, p.points = copy.deepcopy(self.turn_start[i][0]), self.turn_start[i][1]
        self.winner = None
        p = self.player
        last_msg = ""
        for s in self.turn_darts:
            _, frag = self._apply_one(p, s)
            if frag:
                last_msg = frag
            if self._check_win(p):
                self.winner = p.name
                return TurnResult("win", f"{p.name} wins!")
        return TurnResult("ok", last_msg)

    def add_dart(self, score: Score) -> TurnResult:
        if self.winner:
            return TurnResult("win", f"{self.winner} already won")
        if len(self.turn_darts) >= 3:
            return TurnResult("turn_full", "Turn over - press n")
        self.turn_darts.append(score)
        return self._recompute()

    def undo(self) -> bool:
        if not self.turn_darts:
            return False
        self.turn_darts.pop()
        self._recompute()
        return True

    def override_last(self, score: Score) -> TurnResult:
        if not self.turn_darts:
            return TurnResult("ok", "nothing to override")
        self.turn_darts[-1] = score
        return self._recompute()

    def next_turn(self) -> None:
        p = self.player
        p.darts_thrown += len(self.turn_darts)
        p.points_scored += self.turn_total
        self.turn_darts = []
        if self.winner is None:
            self.current = (self.current + 1) % len(self.players)
        self._snapshot_turn_start()
