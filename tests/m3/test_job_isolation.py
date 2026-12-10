"""Regression: in-process jobs must not inherit state from earlier jobs on the same task.

Before the fix, BenchRunner cached one bundle per task and every in-process job
reused it, so job 2 started from the parameters job 1 had trained (and from its
stateful guide/environment). Baselines and comparisons were contaminated.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import trace_bench.runner as R
from trace_bench.config import RunConfig

REPO_ROOT = Path(__file__).resolve().parents[2]


def _mutating_train(orig):
    def fake_train(bundle, trainer_spec, params, mode):
        out = orig(bundle, trainer_spec, params, mode)
        p = bundle["param"]
        for q in (list(p.parameters()) if hasattr(p, "parameters") else [p]):
            if getattr(q, "trainable", False) and isinstance(q.data, (int, float)) and not isinstance(q.data, bool):
                q._data = q.data + 1000  # simulate an optimiser update
        bundle["guide"].touched_by_job = getattr(bundle["guide"], "touched_by_job", 0) + 1
        return out
    return fake_train


@pytest.mark.parametrize("max_workers", [1, 2])
def test_each_job_starts_from_initial_state(tmp_path, monkeypatch, max_workers):
    os.chdir(REPO_ROOT)
    monkeypatch.setattr(R, "_train_bundle", _mutating_train(R._train_bundle))
    cfg = RunConfig.from_dict({
        "runs_dir": str(tmp_path), "mode": "stub", "seeds": [1, 2, 3], "max_workers": max_workers,
        "tasks": [{"id": "internal:numeric_param"}],
        "trainers": [{"id": "PrioritySearch", "params_variants": [{"ps_steps": 1, "ps_batches": 1}]},
                     {"id": "NoOpTrainer"}],
    })
    summary = R.BenchRunner(cfg).run()
    run_dir = tmp_path / summary.run_id
    initial_values, initial_scores = set(), set()
    n = 0
    for job in (run_dir / "jobs").iterdir():
        state = json.loads((job / "artifacts" / "initial_state.json").read_text())
        nums = tuple(p["value"] for p in state.get("parameters", []) if isinstance(p["value"], (int, float)))
        initial_values.add(nums)
        initial_scores.add(json.loads((job / "results.json").read_text())["score_val_initial"])
        n += 1
    assert n == 6
    assert initial_values == {(0.0,)}, initial_values
    assert initial_scores == {-3.0}, initial_scores


def test_first_job_reuses_cached_bundle_then_reloads(monkeypatch):
    os.chdir(REPO_ROOT)
    loads = []
    real = R.load_task_bundle
    monkeypatch.setattr(R, "load_task_bundle", lambda *a, **k: loads.append(a[0]) or real(*a, **k))
    cfg = RunConfig.from_dict({"mode": "stub", "tasks": [{"id": "internal:numeric_param"}],
                               "trainers": [{"id": "NoOpTrainer"}]})
    runner = R.BenchRunner(cfg)
    task = runner.config.tasks[0]
    b1 = runner._get_job_bundle(task)[1]
    b2 = runner._get_job_bundle(task)[1]
    b3 = runner._get_job_bundle(task)[1]
    assert len(loads) == 3  # 1 cached load + 2 fresh loads
    assert b1 is runner._get_bundle(task)[1]
    assert b1 is not b2 and b2 is not b3
    assert b1["guide"] is not b2["guide"]


def test_load_failure_after_claim_is_reported(monkeypatch):
    os.chdir(REPO_ROOT)
    cfg = RunConfig.from_dict({"mode": "stub", "tasks": [{"id": "internal:numeric_param"}],
                               "trainers": [{"id": "NoOpTrainer"}]})
    runner = R.BenchRunner(cfg)
    task = runner.config.tasks[0]
    assert runner._get_job_bundle(task)[0] == "ok"

    def boom(*a, **k):
        raise RuntimeError("disk gone")

    monkeypatch.setattr(R, "load_task_bundle", boom)
    status, bundle, err = runner._get_job_bundle(task)
    assert status == "failed" and bundle is None and "disk gone" in err
