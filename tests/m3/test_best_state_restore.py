"""Regression: the best-validation state is really restored before the test evaluation.

Trace nodes have a read-only ``data`` property, so ``node.data = v`` raised and
the error was swallowed: ``_apply_model_state`` silently did nothing and the
test split was scored on the *final* state even when validation preferred the
initial one.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import trace_bench.runner as R
from trace_bench.config import RunConfig

from . import _sweep

REPO_ROOT = Path(__file__).resolve().parents[2]


def _params(model):
    if hasattr(model, "parameters"):
        return [p for p in model.parameters()]
    return [model]


def _perturb(value):
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)):
        return value + 7
    if isinstance(value, str):
        return value + "\n# perturbed"
    return None


def test_bare_parameter_node_restored():
    from opto import trace

    p = trace.node("a", trainable=True)
    snap = R._snapshot_model_state(p)
    p._set("b")
    assert R._apply_model_state(p, snap) == 1 and p.data == "a"


@pytest.mark.parametrize("task_id", _sweep.task_ids())
def test_snapshot_restore_roundtrip_on_every_task(task_id):
    bundle = _sweep.load_bundle(task_id)
    if bundle is None:
        pytest.skip("task not loadable offline")
    model = bundle["param"]
    snap = R._snapshot_model_state(model)
    params = _params(model)
    changed = 0
    for q in params:
        new = _perturb(getattr(q, "data", None))
        if new is not None and getattr(q, "trainable", False):
            q._set(new) if hasattr(q, "_set") else setattr(q, "_data", new)
            changed += 1
    if not changed:
        pytest.skip("no trainable scalar/str parameter")
    restored = R._apply_model_state(model, snap)
    assert restored >= changed
    assert R._snapshot_model_state(model) == snap


def test_test_split_scored_on_best_val_state(tmp_path, monkeypatch):
    """Final state worse on validation -> test must be scored on the initial state."""
    os.chdir(REPO_ROOT)
    real_load, real_train = R.load_task_bundle, R._train_bundle

    def load_with_test(*a, **k):
        b = real_load(*a, **k)
        b["test_dataset"] = dict(b["train_dataset"])
        return b

    def worsening_train(bundle, *a, **k):
        out = real_train(bundle, *a, **k)
        for q in _params(bundle["param"]):
            if getattr(q, "trainable", False) and isinstance(q.data, float):
                q._set(q.data + 1000.0)
        return out

    monkeypatch.setattr(R, "load_task_bundle", load_with_test)
    monkeypatch.setattr(R, "_train_bundle", worsening_train)
    cfg = RunConfig.from_dict({"runs_dir": str(tmp_path), "mode": "stub", "seeds": [1],
                               "tasks": [{"id": "internal:numeric_param"}], "trainers": [{"id": "NoOpTrainer"}]})
    summary = R.BenchRunner(cfg).run()
    job = next((tmp_path / summary.run_id / "jobs").iterdir())
    res = json.loads((job / "results.json").read_text())
    assert res["score_val_final"] < res["score_val_initial"] == -3.0
    assert res["score_val"] == -3.0
    assert res["score_test"] == -3.0  # was -1003.0 before the fix
