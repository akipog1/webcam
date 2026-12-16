"""Visual proof sheet for a replay run.

Renders the rows of a :class:`~dart_scorer.replay.ReplayResult` — the same
rows ``format_table`` prints — as a single PNG: a dark header (title, result,
frames, points, date) above a grid of the frame captured at each detection,
labelled ``N SCORE pts`` + frame number. The calibration rings and the
estimated dart tip are drawn on each tile, so a calibration that does not fit
the footage is visible rather than hidden.

Used by ``python -m dart_scorer.replay --proof-sheet out.png``; the replay
must have run with ``capture_frames=True`` for the tiles to show the actual
detection frames. Without expected scores the sheet is labelled "detected
only, unverified" and claims no accuracy.
"""

from __future__ import annotations

import datetime
import math
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Optional, Sequence

import cv2
import numpy as np

if TYPE_CHECKING:  # avoid a runtime import cycle: replay imports this module
    from .calibration import Calibrator
    from .replay import ReplayResult, Row

SHEET_W = 1560
HEADER_H = 132
LABEL_H = 46
FOOTER_LINE_H = 30
BG = (64, 64, 64)  # BGR
HEADER_BG = (18, 28, 18)
LABEL_BG = (24, 20, 20)
WHITE = (255, 255, 255)
MUTED = (175, 215, 175)
AMBER = (60, 180, 255)


def _wrap(text: str, width_chars: int = 118) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        if cur and len(cur) + 1 + len(word) > width_chars:
            lines.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    if cur:
        lines.append(cur)
    return lines


def _tile(row: "Row", calibrator: Optional["Calibrator"]) -> np.ndarray:
    """Detection frame with calibration rings and tip marker drawn on."""
    if row.image is None:
        return np.zeros((360, 640, 3), np.uint8)
    tile = row.image.copy()
    if calibrator is not None:
        calibrator.draw_overlay(tile, color=(0, 255, 255))
    if row.tip is not None:
        tip_xy = (int(round(row.tip[0])), int(round(row.tip[1])))
        cv2.circle(tile, tip_xy, 9, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(tile, tip_xy, 5, (0, 0, 255), -1, cv2.LINE_AA)
    return tile


def render_proof_sheet(
    result: "ReplayResult",
    *,
    title: str,
    calibrator: Optional["Calibrator"] = None,
    notes: Sequence[str] = (),
    date: Optional[str] = None,
) -> np.ndarray:
    """Render ``result`` as a proof-sheet image (BGR, ready for imwrite)."""
    date_str = date or datetime.date.today().strftime("%d %b %Y")
    detections = [r for r in result.rows if r.got is not None]
    expected = [r for r in result.rows if r.expected is not None]
    points = sum(r.got.points for r in detections if r.got is not None)
    if expected:
        hit = sum(r.ok for r in result.rows)
        headline = (
            f"{hit}/{len(expected)} correct - {result.frames} frames - "
            f"{points} points total - verified {date_str}"
        )
    elif detections:
        headline = (
            f"{len(detections)} detections (detected only, unverified) - "
            f"{result.frames} frames - {points} points detected - {date_str}"
        )
    else:
        headline = f"no detections - {result.frames} frames processed - {date_str}"

    footer = list(notes)
    if not expected and detections:
        footer.append("No expected scores supplied: scores are detected-only and unverified.")
    footer_lines: list[str] = []
    for note in footer:
        footer_lines += _wrap(note)
    footer_h = FOOTER_LINE_H * len(footer_lines) + 18 if footer_lines else 0

    tiles: list[tuple[np.ndarray, str, str, Optional[bool]]] = []
    for r in detections:
        assert r.got is not None  # for type checkers; filtered above
        left = f"{r.index} {r.got.label}  {r.got.points} pts"
        ok: Optional[bool] = r.ok if r.expected is not None else None
        if r.expected is not None and not r.ok:
            left += f"  (expected {r.expected.label})"
        tiles.append((_tile(r, calibrator), left, f"frame {r.frame}", ok))
    if not tiles:
        if result.sample_image is not None:
            tiles.append(
                (
                    result.sample_image,
                    "sample frame - no detection",
                    f"frame {result.sample_frame}",
                    None,
                )
            )
        else:
            tiles.append((np.zeros((360, 640, 3), np.uint8), "no frames read", "", None))

    cols = 3 if len(tiles) <= 12 else 4
    rows = math.ceil(len(tiles) / cols)
    tile_w = SHEET_W // cols
    first = tiles[0][0]
    tile_h = int(round(tile_w * first.shape[0] / max(1, first.shape[1])))
    sheet_h = HEADER_H + rows * (tile_h + LABEL_H) + footer_h
    sheet = np.full((sheet_h, SHEET_W, 3), BG, np.uint8)
    sheet[:HEADER_H] = HEADER_BG

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(sheet, title[:72], (24, 52), font, 1.05, WHITE, 2, cv2.LINE_AA)
    cv2.putText(sheet, headline, (24, 96), font, 0.72, MUTED, 2, cv2.LINE_AA)

    for i, (img, left, right, ok) in enumerate(tiles):
        r, c = divmod(i, cols)
        x, y = c * tile_w, HEADER_H + r * (tile_h + LABEL_H)
        sheet[y : y + tile_h, x : x + tile_w] = cv2.resize(img, (tile_w, tile_h))
        ly = y + tile_h
        sheet[ly : ly + LABEL_H, x : x + tile_w] = LABEL_BG
        colour = WHITE if ok is not False else AMBER
        cv2.putText(sheet, left, (x + 14, ly + 32), font, 0.78, colour, 2, cv2.LINE_AA)
        if right:
            (tw, _), _ = cv2.getTextSize(right, font, 0.62, 1)
            cv2.putText(
                sheet, right, (x + tile_w - tw - 14, ly + 32), font, 0.62, MUTED, 1, cv2.LINE_AA
            )

    fy = HEADER_H + rows * (tile_h + LABEL_H) + 34
    for line in footer_lines:
        cv2.putText(sheet, line, (24, fy), font, 0.58, (220, 220, 220), 1, cv2.LINE_AA)
        fy += FOOTER_LINE_H
    return sheet


def write_proof_sheet(
    result: "ReplayResult",
    path: str | Path,
    *,
    title: str,
    calibrator: Optional["Calibrator"] = None,
    notes: Iterable[str] = (),
    date: Optional[str] = None,
) -> Path:
    """Render and write the proof sheet PNG, creating parent directories.

    Raises ``OSError`` if the image cannot be written.
    """
    sheet = render_proof_sheet(
        result, title=title, calibrator=calibrator, notes=tuple(notes), date=date
    )
    out = Path(path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out), sheet):
        raise OSError(f"failed to write proof sheet to {out}")
    return out
