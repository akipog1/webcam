"""GUI-free game/detector glue: scoring, undo, overrides and key handling.

Everything the app does in response to a detection, key or click lives here so
it can be unit-tested without OpenCV windows or a camera.
"""

from __future__ import annotations

import csv
import logging
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional

import numpy as np

from .calibration import Calibrator
from .detector import DartDetector, Detection, State
from .game import CricketGameState, GameState
from .persistence import save_game_state
from .scorer import Score, parse_score, score_point

log = logging.getLogger("dart_scorer")

EDIT_CHARS = "0123456789TDSBM"  # M = miss, as parse_score accepts
# Backspace as reported by cv2.waitKey & 0xFF: 8 on Windows, 127 (DEL)
# on Linux/macOS terminals and many OpenCV builds.
BACKSPACE_KEYS = (8, 127)


class Action(Enum):
    CONTINUE = "continue"
    QUIT = "quit"
    RECALIBRATE = "recalibrate"


def effective_throws(rows: list[dict]) -> list[dict]:
    """Replay throw-log rows into the throws that actually count.

    The CSV is append-only, so corrections are new rows rather than edits:
    a ``*_override`` row supersedes that player's previous effective row,
    and an ``undo`` row voids it. Every other row is a new throw. Summing
    the points of the effective rows therefore matches the final game
    score, which is the single source of truth the log mirrors.
    """
    effective: list[dict] = []
    for row in rows:
        source = row.get("source", "")
        if source == "undo" or source.endswith("_override"):
            for i in range(len(effective) - 1, -1, -1):
                if effective[i].get("player") == row.get("player"):
                    if source == "undo":
                        del effective[i]
                    else:
                        effective[i] = row
                    break
            else:
                if source != "undo":
                    effective.append(row)
        else:
            effective.append(row)
    return effective


class ThrowLogger:
    """Append each throw to CSV.

    Corrections never rewrite history: an override appends a
    ``*_override`` row superseding the player's previous throw, and undo
    appends an ``undo`` row voiding it. Use :func:`effective_throws` to
    replay the log into the throws that count.
    """

    FIELDS = [
        "timestamp",
        "player",
        "raw_x",
        "raw_y",
        "flat_x",
        "flat_y",
        "ring",
        "sector",
        "points",
        "label",
        "source",
    ]

    def __init__(self, path: str) -> None:
        self.path = Path(path)
        #: True once opening/writing the log has failed; logging is then
        #: skipped (with a warning) instead of crashing the game.
        self._broken = False
        if not self.path.exists():
            try:
                with self.path.open("w", newline="") as f:
                    csv.writer(f).writerow(self.FIELDS)
            except OSError as e:
                self._broken = True
                log.warning("cannot open throw log %s: %s; throws will not be logged", path, e)

    def log(self, player: str, raw, flat, s: Score, source: str = "auto") -> None:
        if self._broken:
            return

        def fmt(p, i):
            return "" if p is None else f"{p[i]:.1f}"

        try:
            with self.path.open("a", newline="") as f:
                csv.writer(f).writerow(
                    [
                        datetime.now().isoformat(timespec="milliseconds"),
                        player,
                        fmt(raw, 0),
                        fmt(raw, 1),
                        fmt(flat, 0),
                        fmt(flat, 1),
                        s.ring,
                        s.sector or "",
                        s.points,
                        s.label,
                        source,
                    ]
                )
        except OSError as e:
            self._broken = True
            log.warning("cannot write throw log %s: %s; throws will not be logged", self.path, e)


class Controller:
    def __init__(
        self,
        game: GameState | CricketGameState,
        det: DartDetector,
        cal: Calibrator,
        logger: ThrowLogger,
        game_state_file: str = "",
    ) -> None:
        self.game, self.det, self.cal, self.logger = game, det, cal, logger
        self.game_state_file = game_state_file
        #: second detector in two-camera mode; kept in step with ``det`` on b/n/undo
        self.det2: Optional[DartDetector] = None
        self.message = "Press 'b' with an EMPTY board"
        self.edit_buffer: Optional[str] = None
        #: one entry per accepted dart this turn; position is None for typed scores
        self.marks: list[tuple[Optional[tuple[float, float]], Score]] = []

    def _persist_game(self) -> None:
        if isinstance(self.game, GameState):
            save_game_state(self.game_state_file, self.game)

    # ---------- scoring ----------
    def _accept(self, s: Score) -> bool:
        """Add a dart to the game. Returns False (and sets the message) if the game refused it."""
        before = len(self.game.turn_darts)
        r = self.game.add_dart(s)
        if len(self.game.turn_darts) == before:
            self.message = f"Ignored {s.label}: {r.message}"
            return False
        if isinstance(self.game, CricketGameState):
            self.message = f"{s.label}  {r.message}" if r.message else f"{s.label}"
        else:
            self.message = f"{s.label} ({s.points})  {r.message}"
        self._persist_game()
        return True

    def on_detection(self, d: Detection) -> Optional[Score]:
        return self.score(d.tip, self.cal.to_board(d.tip))

    def on_fused(self, tip) -> Optional[Score]:
        """Score a two-camera fused tip (``fusion.FusedTip``)."""
        return self.score(tip.raw, tip.flat, source=f"auto-{tip.method}")

    def score(self, raw, flat, source: str = "auto") -> Optional[Score]:
        # The detector re-arms itself once the darts of a full turn are
        # pulled (WAIT_REMOVAL -> WAIT_THROW); that is the signal the turn
        # is over, so advance the game instead of silently dropping the
        # next dart as "turn_full". A manual baseline ('b') does not set
        # the flag, so a 4th dart without a removal is still rejected.
        rearmed = self.det.rearmed_after_removal and (
            self.det2 is None or self.det2.rearmed_after_removal
        )
        if rearmed:
            self.det.rearmed_after_removal = False
            if self.det2 is not None:
                self.det2.rearmed_after_removal = False
            if self.game.winner is None and self.game.turn_over:
                self.game.next_turn()
                self.marks.clear()
                self.message = f"{self.game.player.name} to throw"
                self._persist_game()
        s = score_point(*flat)
        if not self._accept(s):
            return None
        self.marks.append((flat, s))
        self.logger.log(self.game.player.name, raw, flat, s, source)
        log.info("%s: %s", self.game.player.name, s.label)
        return s

    def board_click(self, x: float, y: float) -> None:
        """Re-score the last dart at a clicked point in the flat board view."""
        if not self.game.turn_darts:
            return
        s = score_point(x, y)
        self.game.override_last(s)
        self.marks[-1:] = [((x, y), s)]
        self.det.last_detection = None
        if self.det2 is not None:
            self.det2.last_detection = None
        self.logger.log(self.game.player.name, None, (x, y), s, "click_override")
        self.message = f"Corrected to {s.label}"
        self._persist_game()

    def undo(self, frame: np.ndarray, frame2: Optional[np.ndarray] = None) -> bool:
        if not self.game.turn_darts:
            return False
        gone = self.game.turn_darts[-1]
        self.game.undo()
        if self.marks:
            self.marks.pop()
        self.det.undo_dart(frame)
        if self.det2 is not None and frame2 is not None:
            self.det2.undo_dart(frame2)
        self.logger.log(self.game.player.name, None, None, gone, "undo")
        self.message = "Undid last dart"
        self._persist_game()
        return True

    # ---------- keys ----------
    def handle_key(self, k: int, frame: np.ndarray, frame2: Optional[np.ndarray] = None) -> Action:
        if self.edit_buffer is not None:
            self._edit_key(k, frame, frame2)
            return Action.CONTINUE
        if 65 <= k <= 90:  # command keys are case-insensitive (Caps Lock / Shift)
            k += 32
        if k == ord("q"):
            return Action.QUIT
        if k == ord("b"):
            self.det.capture_baseline(frame)
            if self.det2 is not None and frame2 is not None:
                self.det2.capture_baseline(frame2)
            self.message = "Ready - throw!"
        elif k == ord("n"):
            self.game.next_turn()
            self.det.next_turn(frame)
            if self.det2 is not None and frame2 is not None:
                self.det2.next_turn(frame2)
            self.marks.clear()
            self.message = f"{self.game.player.name} to throw"
            self._persist_game()
        elif k == ord("u"):
            self.undo(frame, frame2)
        elif k == ord("e"):
            self.edit_buffer = ""
        elif k == ord("c"):
            return Action.RECALIBRATE
        return Action.CONTINUE

    def after_recalibrate(self) -> None:
        self.det.state = State.WAIT_BASELINE
        if self.det2 is not None:
            self.det2.state = State.WAIT_BASELINE
        self.message = "Recalibrated - press 'b'"

    def _edit_key(
        self, k: int, frame: Optional[np.ndarray] = None, frame2: Optional[np.ndarray] = None
    ) -> None:
        if k in (13, 10):
            try:
                s = parse_score(self.edit_buffer)
            except ValueError:
                # Keep the buffer so a typo can be corrected with backspace
                # instead of retyping the whole entry; Esc still cancels.
                self.message = "Invalid entry - correct it or Esc to cancel"
                return
            else:
                if self.game.turn_darts:
                    self.game.override_last(s)
                    self.marks[-1:] = [(self.marks[-1][0] if self.marks else None, s)]
                    self.det.last_detection = None
                    if self.det2 is not None:
                        self.det2.last_detection = None
                    ok = True
                else:
                    ok = self._accept(s)
                    if ok:
                        self.marks.append((None, s))
                        # Count the typed dart in the detector too, so its
                        # turn count/state cannot drift from the game and
                        # the physical dart is not detected again.
                        if frame is not None:
                            self.det.register_manual_dart(frame)
                        if self.det2 is not None and frame2 is not None:
                            self.det2.register_manual_dart(frame2)
                if ok:
                    self.logger.log(self.game.player.name, None, None, s, "key_override")
                    self.message = f"Set to {s.label}"
                    self._persist_game()
            self.edit_buffer = None
        elif k == 27:
            self.edit_buffer = None
        elif k in BACKSPACE_KEYS:
            self.edit_buffer = self.edit_buffer[:-1]
        elif 0 <= k < 128 and chr(k).upper() in EDIT_CHARS:
            self.edit_buffer += chr(k).upper()
