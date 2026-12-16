"""Smoke test for the reproducible detector benchmark script."""

import importlib.util
from pathlib import Path


def _load_benchmark():
    path = Path(__file__).parent.parent / "tools" / "benchmark_detector.py"
    spec = importlib.util.spec_from_file_location("benchmark_detector", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_benchmark_runs_all_scenarios():
    bench = _load_benchmark()
    results = bench.run_benchmark(iterations=3, warmup=1)
    assert set(results) == {"identical-idle", "noisy-idle", "changed"}
    for r in results.values():
        assert r["median_ms"] > 0 and r["iterations"] == 3
