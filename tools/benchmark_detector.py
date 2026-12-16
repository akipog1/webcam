#!/usr/bin/env python3
"""Reproducible detector timing benchmark (synthetic 720p frames).

Measures ``DartDetector.update()`` on three frame kinds so detector
optimisations can be compared on numbers anyone can re-run, e.g.::

    python tools/benchmark_detector.py
    python tools/benchmark_detector.py --iterations 300 --json

Scenarios:
  identical-idle  the exact baseline frame again (paused/static video)
  noisy-idle      baseline plus small per-frame noise (a real camera at
                  rest: pixels change, but below the diff threshold)
  changed         a dart-sized blob appears against the baseline
                  (the settling/detection path; detector state is reset
                  between iterations, outside the timed section)

Timings are wall-clock per ``update()`` call on this machine; compare
branches back-to-back on the same machine rather than trusting absolute
numbers. The median is the headline figure (means are skewed by hiccups).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dart_scorer.config import DetectorConfig  # noqa: E402
from dart_scorer.detector import DartDetector, State  # noqa: E402

WIDTH, HEIGHT = 1280, 720


def make_frames(seed: int = 0) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Deterministic synthetic board-ish frame, noisy variants, and a dart frame."""
    rng = np.random.default_rng(seed)
    base = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    # Board-like structure: concentric rings + sectors, so blur/diff do
    # realistic work instead of timing a flat image.
    centre = (WIDTH // 2, HEIGHT // 2)
    for i, radius in enumerate(range(340, 20, -40)):
        colour = (200, 200, 200) if i % 2 else (40, 40, 40)
        cv2.circle(base, centre, radius, colour, -1)
    cv2.circle(base, centre, 18, (0, 0, 200), -1)
    base = cv2.add(base, rng.integers(0, 6, base.shape, dtype=np.uint8))

    noisy = [cv2.add(base, rng.integers(0, 4, base.shape, dtype=np.uint8)) for _ in range(16)]

    dart = base.copy()
    cv2.line(
        dart, (centre[0] + 40, centre[1] - 160), (centre[0] + 52, centre[1] - 40), (10, 10, 10), 7
    )
    cv2.circle(dart, (centre[0] + 54, centre[1] - 28), 16, (30, 30, 220), -1)
    return base, noisy, dart


def _time_calls(fn, iterations: int) -> list[float]:
    samples = []
    for i in range(iterations):
        t0 = time.perf_counter()
        fn(i)
        samples.append((time.perf_counter() - t0) * 1000.0)
    return samples


def run_benchmark(iterations: int = 200, warmup: int = 20) -> dict[str, dict[str, float]]:
    base, noisy, dart = make_frames()
    results: dict[str, dict[str, float]] = {}

    def scenario(name: str, setup, call) -> None:
        det = DartDetector(DetectorConfig())
        det.capture_baseline(base)
        if setup is not None:
            setup(det)
        for i in range(warmup):
            call(det, i)
            if setup is not None:
                setup(det)
        samples = []
        for i in range(iterations):
            t0 = time.perf_counter()
            call(det, i)
            samples.append((time.perf_counter() - t0) * 1000.0)
            if setup is not None:
                setup(det)
        results[name] = {
            "median_ms": statistics.median(samples),
            "mean_ms": statistics.fmean(samples),
            "p95_ms": sorted(samples)[int(0.95 * len(samples)) - 1],
            "iterations": iterations,
        }

    scenario("identical-idle", None, lambda det, i: det.update(base))
    scenario("noisy-idle", None, lambda det, i: det.update(noisy[i % len(noisy)]))

    baseline_img = DartDetector(DetectorConfig()).preprocess(base)

    def reset_changed(det: DartDetector) -> None:
        # Outside the timed section: put the detector back to just-baselined
        # so every timed call takes the changed/settling path.
        det.reference = baseline_img.copy()
        det.turn_baseline = baseline_img.copy()
        det.state = State.WAIT_THROW
        det.darts_this_turn = 0
        det._settle_count = 0
        det._last_mask = None

    scenario("changed", reset_changed, lambda det, i: det.update(dart))
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--iterations", type=int, default=200, help="timed calls per scenario")
    ap.add_argument("--warmup", type=int, default=20, help="untimed warm-up calls per scenario")
    ap.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = ap.parse_args(argv)
    if args.iterations < 1 or args.warmup < 0:
        ap.error("--iterations must be >= 1 and --warmup >= 0")

    results = run_benchmark(args.iterations, args.warmup)
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print(
            f"Detector benchmark: synthetic {WIDTH}x{HEIGHT}, {args.iterations} iterations/scenario"
        )
        print(f"{'scenario':<16} {'median':>9} {'mean':>9} {'p95':>9}")
        for name, r in results.items():
            print(f"{name:<16} {r['median_ms']:8.3f}ms {r['mean_ms']:8.3f}ms {r['p95_ms']:8.3f}ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
