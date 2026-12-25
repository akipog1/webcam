"""Headless replay harness: run a recorded clip through detector + scorer and
compare against the scores you actually threw.

    python -m dart_scorer.replay clip.mp4 --expect expected.txt \\
        [--calibration calibration.json] [--baseline-frame 5] [--min-accuracy 0.9] \\
        [--proof-sheet proof.png] [--diff-threshold 25 --settle-frames 20 ...]

``--proof-sheet PATH`` also writes a visual proof sheet (PNG) of the same run:
the frame captured at each detection, labelled with its score. Without
``--expect`` the sheet is labelled detected-only/unverified.

``--resize WIDTHxHEIGHT`` processes every frame at that size before
detection (e.g. ``--resize 1280x720`` for 1080p footage, whose dart contours
exceed the 720p-tuned detector thresholds at native size); a calibration
file must then have been made at the resized size. ``--auto-calibrate``
detects the board on the baseline frame instead of loading
``--calibration`` (the two are mutually exclusive); ``--auto-calibrate2``
does the same for the second camera's clip. Auto-calibration is a proposal
with no ground truth behind it: it also runs post-fit sanity checks (bull
position, outer-double quad, wire anchors on edges) and may reject marginal
fits. Raise the bar with ``--auto-calibrate-min-confidence``; always check
the rings on a ``--proof-sheet``.

``expected.txt``: scores in throw order, whitespace or comma separated, ``#``
comments allowed (``T20 D16 S5 50 25 0``). Compare by parsed score, so ``5`` == ``S5``.
The clip must start with an empty board (the baseline is taken at
``--baseline-frame``); the detector re-arms itself when darts are pulled.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field, fields
from itertools import chain, islice, zip_longest
from pathlib import Path
from typing import Iterable, Iterator, Optional, Sequence

import cv2
import numpy as np

from .calibration import AUTO_MIN_CONFIDENCE, Calibrator
from .config import DetectorConfig, parse_bool
from .detector import DartDetector
from .fusion import DetectionPairer, fuse
from .proof_sheet import write_proof_sheet
from .scorer import Score, parse_score, score_point
from .sources import VideoFile


@dataclass
class Row:
    index: int
    expected: Optional[Score]
    got: Optional[Score]
    frame: Optional[int]
    flat: Optional[tuple[float, float]]
    # Only populated when replay runs with capture_frames=True (proof sheets):
    # the estimated tip in camera pixels and the frame at detection.
    tip: Optional[tuple[float, float]] = field(default=None, repr=False, compare=False)
    image: Optional[np.ndarray] = field(default=None, repr=False, compare=False)

    @property
    def ok(self) -> bool:
        return (
            self.expected is not None
            and self.got is not None
            and (self.expected.label, self.expected.points) == (self.got.label, self.got.points)
        )


@dataclass
class ReplayResult:
    rows: list[Row]
    frames: int
    # Baseline frame, only when capture_frames=True; lets a proof sheet show
    # the board even when nothing was detected.
    sample_image: Optional[np.ndarray] = field(default=None, repr=False, compare=False)
    sample_frame: Optional[int] = None

    @property
    def accuracy(self) -> float:
        exp = [r for r in self.rows if r.expected is not None]
        return sum(r.ok for r in exp) / len(exp) if exp else 1.0

    @property
    def passed(self) -> bool:
        return all(r.ok for r in self.rows)


def parse_expected(text: str) -> list[Score]:
    out: list[Score] = []
    for line in text.splitlines():
        line = line.split("#", 1)[0]
        out += [parse_score(tok) for tok in line.replace(",", " ").split()]
    return out


def parse_resize(text: str) -> tuple[int, int]:
    """Parse a ``--resize WIDTHxHEIGHT`` value; bad values fail fast."""
    parts = text.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"--resize must be WIDTHxHEIGHT (got {text!r})")
    try:
        width, height = (int(p) for p in parts)
    except ValueError:
        raise ValueError(f"--resize must be WIDTHxHEIGHT (got {text!r})") from None
    if width <= 0 or height <= 0:
        raise ValueError(f"--resize dimensions must be positive (got {text!r})")
    return width, height


def _resized_frames(
    frames: Iterable[np.ndarray], size: Optional[tuple[int, int]]
) -> Iterator[np.ndarray]:
    """Yield frames at ``size`` (native size when None), resizing before detection."""
    for frame in frames:
        if size is None or (frame.shape[1], frame.shape[0]) == size:
            yield frame
        else:
            shrinking = size[0] * size[1] < frame.shape[1] * frame.shape[0]
            yield cv2.resize(
                frame, size, interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
            )


def _auto_calibrate(
    frames: Iterable[np.ndarray],
    baseline_frame: int,
    label: str = "",
    min_confidence: float = AUTO_MIN_CONFIDENCE,
) -> tuple[Iterator[np.ndarray], Calibrator, float]:
    """Buffer up to the baseline frame, auto-fit the board on it, and return a
    frame iterator that replays the buffered frames first, so detection sees
    exactly the frames it would have without auto-calibration."""
    if baseline_frame < 1:
        raise ValueError(f"--baseline-frame must be >= 1 (got {baseline_frame})")
    buffered = list(islice(frames, baseline_frame))
    if len(buffered) < baseline_frame:
        raise ValueError(
            f"--baseline-frame {baseline_frame} is past the end of the clip "
            f"({len(buffered)} frames)"
        )
    cal = Calibrator()
    confidence = cal.auto_fit(buffered[-1], min_confidence=min_confidence)
    if confidence is None:
        raise ValueError(
            f"auto-calibration{label} found no confident board fit on the baseline "
            f"frame ({baseline_frame}); supply a calibration file instead"
        )
    return chain(buffered, frames), cal, confidence


def replay(
    frames: Iterable[np.ndarray],
    cal: Calibrator,
    cfg: DetectorConfig,
    expected: Sequence[Score] = (),
    baseline_frame: int = 5,
    capture_frames: bool = False,
) -> ReplayResult:
    """Run frames through the pipeline. Detections are matched to ``expected`` by order.

    With ``capture_frames`` each detection row also carries the frame and tip
    at detection (for proof sheets); scoring is unchanged either way.
    """
    if baseline_frame < 1:
        raise ValueError(f"--baseline-frame must be >= 1 (got {baseline_frame})")
    det = DartDetector(cfg, darts_per_turn=3)
    got: list[tuple] = []
    sample = None
    n = 0
    for n, frame in enumerate(frames, start=1):
        if n == baseline_frame:
            det.capture_baseline(frame)
            if capture_frames:
                sample = frame.copy()
            continue
        d = det.update(frame)
        det.after_scored()
        if d is not None:
            flat = cal.to_board(d.tip)
            got.append(
                (
                    score_point(*flat),
                    n,
                    flat,
                    d.tip if capture_frames else None,
                    frame.copy() if capture_frames else None,
                )
            )
    if n < baseline_frame:
        raise ValueError(
            f"--baseline-frame {baseline_frame} is past the end of the clip ({n} frames)"
        )
    rows = []
    for i, (e, g) in enumerate(zip_longest(expected, got), start=1):
        rows.append(
            Row(
                i,
                e,
                g[0] if g else None,
                g[1] if g else None,
                g[2] if g else None,
                g[3] if g else None,
                g[4] if g else None,
            )
        )
    return ReplayResult(rows, n, sample, baseline_frame if sample is not None else None)


def replay_dual(
    frames1: Iterable[np.ndarray],
    frames2: Iterable[np.ndarray],
    cal1: Calibrator,
    cal2: Calibrator,
    cfg: DetectorConfig,
    expected: Sequence[Score] = (),
    baseline_frame: int = 5,
    window: int = 45,
    min_angle: float = 20.0,
    cfg2: Optional[DetectorConfig] = None,
    capture_frames: bool = False,
) -> ReplayResult:
    """Two-camera replay: both clips are stepped in lock-step and detections fused.

    With ``capture_frames`` each row carries camera 1's frame at detection and
    the fused tip reprojected into camera 1 pixels (for proof sheets).
    """
    if baseline_frame < 1:
        raise ValueError(f"--baseline-frame must be >= 1 (got {baseline_frame})")
    d1, d2 = DartDetector(cfg, darts_per_turn=3), DartDetector(cfg2 or cfg, darts_per_turn=3)
    pairer = DetectionPairer(window)
    got: list[tuple] = []
    sample = None
    current: list = [None]  # camera 1 frame being processed, for capture
    n = 0

    def emit(pairs):
        for a, b in pairs:
            tip = fuse(a, cal1, b, cal2, min_angle)
            if tip is not None:
                cam_tip = None
                image = None
                if capture_frames and current[0] is not None:
                    pt = cal1.to_camera(np.array([tip.flat], np.float64))[0]
                    cam_tip = (float(pt[0]), float(pt[1]))
                    image = current[0].copy()
                got.append((score_point(*tip.flat), n, tip.flat, cam_tip, image))

    for n, (f1, f2) in enumerate(zip(frames1, frames2), start=1):
        current[0] = f1
        if n == baseline_frame:
            d1.capture_baseline(f1)
            d2.capture_baseline(f2)
            if capture_frames:
                sample = f1.copy()
            continue
        ready = []
        for cam, det, frame in ((1, d1, f1), (2, d2, f2)):
            d = det.update(frame)
            det.after_scored()
            if d is not None:
                ready += pairer.push(cam, d)
        ready += pairer.tick()
        emit(ready)
    if n < baseline_frame:
        raise ValueError(
            f"--baseline-frame {baseline_frame} is past the end of the clips ({n} frames)"
        )
    for cam, (_, det) in list(pairer._pending.items()):  # clip ended with a lone detection
        emit([(det, None) if cam == 1 else (None, det)])
    rows = []
    for i, (e, g) in enumerate(zip_longest(expected, got), start=1):
        rows.append(
            Row(
                i,
                e,
                g[0] if g else None,
                g[1] if g else None,
                g[2] if g else None,
                g[3] if g else None,
                g[4] if g else None,
            )
        )
    return ReplayResult(rows, n, sample, baseline_frame if sample is not None else None)


def format_table(res: ReplayResult) -> str:
    lines = [f"{'#':>3}  {'expected':<10} {'got':<10} {'frame':>6}  {'flat (x, y)':<14} result"]
    for r in res.rows:
        e = r.expected.label if r.expected else "-"
        g = r.got.label if r.got else "(missed)"
        pos = f"{r.flat[0]:.0f}, {r.flat[1]:.0f}" if r.flat else ""
        verdict = (
            "ok"
            if r.ok
            else ("EXTRA" if r.expected is None else "MISS" if r.got is None else "WRONG")
        )
        lines.append(f"{r.index:>3}  {e:<10} {g:<10} {r.frame or '':>6}  {pos:<14} {verdict}")
    n = sum(r.expected is not None for r in res.rows)
    hit = sum(r.ok for r in res.rows)
    lines.append(f"\n{hit}/{n} correct ({res.accuracy:.0%}), {res.frames} frames")
    return "\n".join(lines)


def _video_frames(vf: VideoFile):
    while (f := vf.read()) is not None:
        yield f


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Replay a clip and compare with expected scores")
    ap.add_argument("video")
    ap.add_argument("--expect", help="file with the scores in throw order")
    ap.add_argument(
        "--calibration",
        help="calibration file (default calibration.json; not with --auto-calibrate)",
    )
    ap.add_argument(
        "--auto-calibrate",
        action="store_true",
        help="detect the board on the baseline frame instead of loading --calibration",
    )
    ap.add_argument(
        "--auto-calibrate-min-confidence",
        type=float,
        default=AUTO_MIN_CONFIDENCE,
        metavar="0..1",
        help=f"minimum auto-cal confidence to accept (default {AUTO_MIN_CONFIDENCE}); "
        "sanity checks may still reject the fit",
    )
    ap.add_argument("--video2", help="second camera's clip: enables two-camera fusion")
    ap.add_argument(
        "--calibration2",
        help="second camera's calibration file (default calibration2.json; "
        "not with --auto-calibrate2)",
    )
    ap.add_argument(
        "--auto-calibrate2",
        action="store_true",
        help="detect the board on the second clip's baseline frame "
        "instead of loading --calibration2",
    )
    ap.add_argument(
        "--resize",
        type=parse_resize,
        metavar="WIDTHxHEIGHT",
        help="process frames at this size before detection (e.g. 1280x720 for "
        "1080p footage); calibration files must match the resized size",
    )
    ap.add_argument("--camera-side2", choices=("bottom", "top", "left", "right"), default="bottom")
    ap.add_argument("--fuse-window", type=int, default=45)
    ap.add_argument("--min-cross-angle", type=float, default=20.0)
    ap.add_argument("--baseline-frame", type=int, default=5)
    ap.add_argument(
        "--proof-sheet",
        metavar="PATH",
        help="also write a visual proof sheet PNG of this run to PATH "
        "(frame at each detection, labelled with its score)",
    )
    ap.add_argument(
        "--min-accuracy",
        type=float,
        default=1.0,
        help="exit non-zero below this fraction correct (default 1.0)",
    )
    for f in fields(DetectorConfig):
        choices = None
        if f.name == "tip_method":
            choices = ("fitline", "lowest", "centroid")
        elif f.name == "camera_side":
            choices = ("bottom", "top", "left", "right")
        ap.add_argument(
            f"--{f.name.replace('_', '-')}",
            type=parse_bool if f.type in ("bool", bool) else type(f.default),
            default=f.default,
            choices=choices,
        )
    a = ap.parse_args(argv)
    if a.auto_calibrate and a.calibration:
        ap.error("--auto-calibrate and --calibration are mutually exclusive")
    if a.auto_calibrate2 and a.calibration2:
        ap.error("--auto-calibrate2 and --calibration2 are mutually exclusive")
    if a.auto_calibrate2 and not a.video2:
        ap.error("--auto-calibrate2 needs --video2")
    cfg = DetectorConfig(**{f.name: getattr(a, f.name) for f in fields(DetectorConfig)})
    calibration = a.calibration or "calibration.json"
    calibration2 = a.calibration2 or "calibration2.json"

    vf = VideoFile(a.video)
    if not vf.is_open():
        print(f"cannot open {a.video}", file=sys.stderr)
        return 2
    processed = a.resize or vf.size
    cal = None
    cal_desc = ""
    if not a.auto_calibrate:
        cal = Calibrator(calibration)
        if not cal.load(processed):
            print(
                f"no usable calibration at {calibration} for "
                f"{processed[0]}x{processed[1]} processed video "
                f"(native {vf.size[0]}x{vf.size[1]})",
                file=sys.stderr,
            )
            vf.release()
            return 2
        cal_desc = f"calibration file {Path(calibration).name}"
    expected = []
    if a.expect:
        with open(a.expect) as fh:
            expected = parse_expected(fh.read())
    vf2 = None
    cal2_desc = ""
    try:
        frames = _resized_frames(_video_frames(vf), a.resize)
        if a.auto_calibrate:
            frames, cal, confidence = _auto_calibrate(
                frames, a.baseline_frame, min_confidence=a.auto_calibrate_min_confidence
            )
            cal_desc = f"auto-calibrated on frame {a.baseline_frame} (confidence {confidence:.2f})"
            print(f"auto-calibration: confidence {confidence:.2f} on frame {a.baseline_frame}")
        if a.video2:
            vf2 = VideoFile(a.video2)
            if not vf2.is_open():
                print(f"cannot open {a.video2}", file=sys.stderr)
                vf.release()
                return 2
            processed2 = a.resize or vf2.size
            cal2 = None
            if not a.auto_calibrate2:
                cal2 = Calibrator(calibration2)
                if not cal2.load(processed2):
                    print(
                        f"no usable calibration at {calibration2} for "
                        f"{processed2[0]}x{processed2[1]} processed video "
                        f"(native {vf2.size[0]}x{vf2.size[1]})",
                        file=sys.stderr,
                    )
                    vf.release()
                    vf2.release()
                    return 2
                cal2_desc = f"calibration file {Path(calibration2).name}"
            frames2 = _resized_frames(_video_frames(vf2), a.resize)
            if a.auto_calibrate2:
                frames2, cal2, confidence2 = _auto_calibrate(
                    frames2,
                    a.baseline_frame,
                    label=" (camera 2)",
                    min_confidence=a.auto_calibrate_min_confidence,
                )
                cal2_desc = (
                    f"auto-calibrated on frame {a.baseline_frame} (confidence {confidence2:.2f})"
                )
                print(
                    "auto-calibration (camera 2): "
                    f"confidence {confidence2:.2f} on frame {a.baseline_frame}"
                )
            import dataclasses

            res = replay_dual(
                frames,
                frames2,
                cal,
                cal2,
                cfg,
                expected,
                a.baseline_frame,
                a.fuse_window,
                a.min_cross_angle,
                dataclasses.replace(cfg, camera_side=a.camera_side2),
                capture_frames=bool(a.proof_sheet),
            )
            vf2.release()
        else:
            res = replay(
                frames,
                cal,
                cfg,
                expected,
                a.baseline_frame,
                capture_frames=bool(a.proof_sheet),
            )
    except ValueError as e:
        print(str(e), file=sys.stderr)
        vf.release()
        if vf2 is not None:
            vf2.release()
        return 2
    vf.release()
    print(format_table(res))
    if a.proof_sheet:
        notes = [
            cal_desc
            + (f" + {cal2_desc} (two-camera fusion)" if a.video2 else "")
            + f", video {vf.size[0]}x{vf.size[1]}"
            + (f" processed {processed[0]}x{processed[1]}" if a.resize else "")
            + f", camera_side={cfg.camera_side}, tip_method={cfg.tip_method}"
        ]
        try:
            out = write_proof_sheet(
                res,
                a.proof_sheet,
                title=f"{Path(a.video).name} - proof sheet",
                calibrator=cal,
                notes=notes,
            )
        except OSError as e:
            print(str(e), file=sys.stderr)
            return 2
        print(f"proof sheet: {out}")
    if not a.expect:
        return 0
    return (
        0 if res.accuracy >= a.min_accuracy and all(r.expected is not None for r in res.rows) else 1
    )


if __name__ == "__main__":
    sys.exit(main())
