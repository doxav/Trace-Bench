"""Seed aggregation (status-aware) and Pareto front."""
from __future__ import annotations

import csv
import json
import os
import random
from pathlib import Path

import pytest

from trace_bench.config import RunConfig
from trace_bench.results import AGGREGATE_COLUMNS, aggregate_results, pareto_front, summarize_results
from trace_bench.runner import BenchRunner

REPO_ROOT = Path(__file__).resolve().parents[2]


def _row(task="t", trainer="A", status="ok", si=0.2, sf=0.4, sv=None, st=None, tok=10, opt="o"):
    return {"task_id": task, "trainer_id": trainer, "resolved_optimizer": opt, "status": status,
            "score_val_initial": si, "score_val_final": sf, "score_val": sv if sv is not None else sf,
            "score_test": st, "time_seconds": 1.0, "total_tokens": tok}


def test_failed_and_budget_jobs_excluded_from_means_but_counted():
    rows = [_row(sv=0.5, st=0.4), _row(sv=0.7, st=0.6), _row(status="failed", sv=0.99, st=0.99, tok=100),
            _row(status="budget_exceeded", sv=0.98, tok=50), _row(trainer="B", sv=0.1)]
    agg = {r["trainer_id"]: r for r in aggregate_results(rows)}
    a = agg["A"]
    assert a["n_jobs"] == 4 and a["n_ok"] == 2 and a["n_not_ok"] == 2
    assert json.loads(a["statuses"]) == {"budget_exceeded": 1, "failed": 1, "ok": 2}
    assert a["score_val_mean"] == pytest.approx(0.6) and a["score_val_max"] == 0.7
    assert a["score_test_mean"] == pytest.approx(0.5) and a["n_test"] == 2
    assert a["total_tokens_sum"] == 170  # cost of failed jobs is still a cost
    assert a["gain_mean"] == pytest.approx(0.2)
    assert agg["B"]["score_val_sd"] is None and agg["B"]["score_val_ci_low"] is None  # one seed: no spread
    s = summarize_results(rows)
    assert s["quality"]["n"] == 3 and s["quality"]["score_val_mean"] == pytest.approx((0.5 + 0.7 + 0.1) / 3)
    assert s["counts"]["failed"] == 1 and s["counts"]["budget_exceeded"] == 1


def test_csv_strings_and_junk_values():
    rows = [_row(si="0.1", sf="0.3", sv="0.3", st=""), _row(si="nan", sf="x", sv="inf", st=None),
            {"status": "ok"}, _row(status="")]
    agg = aggregate_results(rows)
    t = [r for r in agg if r["task_id"] == "t"][0]
    assert t["score_val_mean"] == pytest.approx(0.3) and t["n_test"] == 0
    assert all(set(AGGREGATE_COLUMNS) <= set(r) for r in agg)
    assert aggregate_results([]) == []


def test_runner_writes_aggregate_csv(tmp_path):
    os.chdir(REPO_ROOT)
    cfg = RunConfig.from_dict({"runs_dir": str(tmp_path), "mode": "stub", "seeds": [1, 2, 3],
                               "tasks": [{"id": "internal:numeric_param"}, {"id": "internal:code_param"}],
                               "trainers": [{"id": "NoOpTrainer"}]})
    summary = BenchRunner(cfg).run()
    run_dir = tmp_path / summary.run_id
    with (run_dir / "aggregate.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 and {r["n_jobs"] for r in rows} == {"3"}
    with (run_dir / "results.csv").open(encoding="utf-8") as f:
        back = aggregate_results(list(csv.DictReader(f)))  # from CSV strings
    assert [r["score_val_mean"] for r in back] == [pytest.approx(float(r["score_val_mean"])) for r in rows]
    assert "quality" in json.loads((run_dir / "summary.json").read_text())


def _brute_front(points, metrics, minimize):
    def val(p, m):
        return -p[m] if m in minimize else p[m]
    ok = [i for i, p in enumerate(points) if all(m in p and p[m] is not None for m in metrics)]
    front = []
    for i in ok:
        if not any(all(val(points[j], m) >= val(points[i], m) for m in metrics)
                   and any(val(points[j], m) > val(points[i], m) for m in metrics) for j in ok):
            front.append(i)
    return front


@pytest.mark.parametrize("seed", range(30))
def test_pareto_front_matches_brute_force(seed):
    rng = random.Random(seed)
    metrics = rng.sample(["acc", "cost", "lat", "f1"], rng.randint(1, 3))
    minimize = {m for m in metrics if m in ("cost", "lat") and rng.random() < 0.8}
    pts = []
    for _ in range(rng.randint(0, 25)):
        p = {m: round(rng.random(), 1) for m in metrics}
        if rng.random() < 0.1:
            p.pop(rng.choice(metrics))
        pts.append(p)
    assert pareto_front(pts, metrics, minimize) == _brute_front(pts, metrics, minimize)


def test_pareto_front_edge_cases():
    pts = [{"a": 1, "b": 1}, {"a": 1, "b": 1}, {"a": "0.5", "b": "2"}, {"a": float("nan"), "b": 9}, {"a": 0, "b": 0}]
    assert pareto_front(pts, ["a", "b"]) == [0, 1, 2]  # duplicates kept, strings parsed, NaN excluded
    assert pareto_front(pts, ["a", "b"], minimize={"a", "b"}) == [4]
    assert pareto_front([], ["a"]) == []
    with pytest.raises(ValueError):
        pareto_front(pts, [])


def test_params_variants_are_aggregated_apart():
    from trace_bench.results import aggregate_results, variant_label

    auto, human = variant_label({"ps_steps": 2}), variant_label({"ps_steps": 2, "human_feedback": {"replay": "x" * 50}})
    assert auto == "ps_steps=2" and human.startswith("human_feedback=") and len(human) < 40
    assert variant_label(None) == "" and variant_label({"b": 1, "a": "z"}) == "a=z;b=1"
    rows = [{"task_id": "t", "trainer_id": "PS", "resolved_optimizer": "O", "status": "ok", "score_val": v,
             "variant": var} for v, var in ((0.2, auto), (0.4, auto), (0.9, human))]
    agg = {r["variant"]: r for r in aggregate_results(rows)}
    assert agg[auto]["n_jobs"] == 2 and abs(agg[auto]["score_val_mean"] - 0.3) < 1e-9
    assert agg[human]["score_val_mean"] == 0.9
    legacy = aggregate_results([{k: v for k, v in r.items() if k != "variant"} for r in rows])
    assert len(legacy) == 1 and legacy[0]["n_jobs"] == 3  # rows without variant: one group, as before
