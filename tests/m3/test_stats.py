"""trace_bench.stats: agreement with SciPy, edge cases, and noise on real tasks."""
from __future__ import annotations

import math
import random

import pytest

from trace_bench.runner import _extract_response
from trace_bench.stats import (
    describe,
    noise_floor,
    paired_comparison,
    sign_test,
    student_t_ppf,
    student_t_sf,
)

from . import _sweep

scipy_stats = pytest.importorskip("scipy.stats")


@pytest.mark.parametrize("df", [1, 2, 3, 5, 9, 29, 200])
@pytest.mark.parametrize("t", [-6.0, -1.5, -0.1, 0.0, 0.3, 2.1, 8.0])
def test_t_sf_matches_scipy(t, df):
    assert student_t_sf(t, df) == pytest.approx(scipy_stats.t.sf(t, df), abs=1e-9)


@pytest.mark.parametrize("df", [1, 4, 30])
@pytest.mark.parametrize("q", [0.025, 0.5, 0.9, 0.975])
def test_t_ppf_matches_scipy(q, df):
    assert student_t_ppf(q, df) == pytest.approx(scipy_stats.t.ppf(q, df), abs=1e-7)


@pytest.mark.parametrize("w,l", [(0, 0), (5, 0), (22, 10), (10, 22), (7, 7), (1, 30)])
def test_sign_test_matches_scipy(w, l):
    expected = 1.0 if w + l == 0 else scipy_stats.binomtest(w, w + l, 0.5).pvalue
    assert sign_test(w, l) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("seed", range(25))
def test_paired_t_matches_scipy_on_random_data(seed):
    rng = random.Random(seed)
    n = rng.randint(3, 60)
    a = [rng.random() for _ in range(n)]
    b = [x + rng.gauss(0.03, 0.2) for x in a]
    r = paired_comparison(a, b, n_boot=2000, seed=seed)
    ref = scipy_stats.ttest_rel(b, a)
    assert r["t"] == pytest.approx(ref.statistic, rel=1e-9)
    assert r["p_t"] == pytest.approx(ref.pvalue, abs=1e-9)
    assert r["ci_low"] <= r["mean_diff"] <= r["ci_high"]
    assert r["wins"] + r["losses"] + r["ties"] == n


def test_paired_drops_missing_and_is_deterministic():
    a = [0.1, None, 0.5, float("nan"), 0.3, "x"]
    b = [0.2, 0.4, None, 0.9, 0.6, 0.1]
    r1 = paired_comparison(a, b, seed=3)
    r2 = paired_comparison(a, b, seed=3)
    assert r1 == r2 and r1["n"] == 2 and r1["n_dropped"] == 4
    with pytest.raises(ValueError):
        paired_comparison([1, 2], [1])


@pytest.mark.parametrize("a,b,expect", [
    ([], [], dict(n=0, p_sign=1.0, p_t=None)),
    ([0.5], [0.7], dict(n=1, wins=1, p_t=None)),
    ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5], dict(t=0.0, p_t=1.0, ties=3)),
    ([0.1, 0.2, 0.3], [0.2, 0.3, 0.4], dict(p_t=0.0, wins=3)),  # constant +0.1 shift
])
def test_paired_edge_cases(a, b, expect):
    r = paired_comparison(a, b)
    for k, v in expect.items():
        assert r[k] == pytest.approx(v) if isinstance(v, float) else r[k] == v


def test_describe_and_noise_floor():
    d = describe([0.5, 0.7, None, "bad", 0.6])
    ref = scipy_stats.t.interval(0.95, 2, loc=0.6, scale=scipy_stats.sem([0.5, 0.7, 0.6]))
    assert d["n"] == 3 and d["n_dropped"] == 2
    assert (d["ci_low"], d["ci_high"]) == pytest.approx(ref)
    assert describe([])["mean"] is None and describe([1.0])["ci_low"] is None
    nf = noise_floor([0.70, 0.72, 0.69, 0.71])
    assert nf["k"] == 4 and nf["all_identical"] is False
    assert nf["min_detectable_diff"] == pytest.approx(scipy_stats.t.ppf(0.975, 3) * nf["sd"] * math.sqrt(2))
    assert noise_floor([0.5, 0.5, 0.5])["min_detectable_diff"] == 0.0
    assert noise_floor([0.5])["sd"] is None


@pytest.mark.parametrize("task_id", _sweep.task_ids())
def test_noise_floor_on_every_task(task_id):
    """Evaluate the same (initial) candidate 3 times on every task. The output is
    always well formed; stochastic guides (gym, pymoo) show a non-zero floor."""
    bundle = _sweep.load_bundle(task_id)
    if bundle is None:
        pytest.skip("task not loadable offline")
    x, info = _sweep.first_example(bundle)
    scores = []
    with _sweep.time_limit(240):
        for _ in range(3):
            y = _extract_response(bundle["param"], x)
            s = bundle["guide"](x, y, info)[0]
            scores.append(s)
    nf = noise_floor(scores)
    assert nf["k"] == sum(1 for s in scores if isinstance(s, (int, float)) and math.isfinite(s))
    if nf["k"] >= 2:
        assert nf["sd"] >= 0 and nf["min_detectable_diff"] >= 0
        assert nf["all_identical"] == (nf["sd"] == 0)
