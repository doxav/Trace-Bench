"""OptimizeAnythingTrainer: OpenTrace experimental and gepa backends on Trace-Bench tasks."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import trace_bench.runner as R
from trace_bench.config import RunConfig
from trace_bench.trainers.optimize_anything_trainer import (
    OptimizeAnythingTrainer,
    available_backends,
    candidate_from_model,
)

from . import _sweep

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKENDS = available_backends()
pytestmark = pytest.mark.skipif(not BACKENDS, reason="neither OpenTrace experimental nor gepa installed")


def _climbing_proposer(key):
    """Deterministic proposer: +1 on a numeric component (no LLM)."""
    def propose(candidate, *args, **kwargs):
        new = dict(candidate)
        new[key] = json.dumps(float(json.loads(candidate[key])) + 1.0)
        return new
    return propose


def _numeric_bundle():
    os.chdir(REPO_ROOT)
    return _sweep.load_bundle("internal:numeric_param")


@pytest.mark.parametrize("backend", BACKENDS)
def test_finds_target_and_leaves_model_at_best(backend):
    b = _numeric_bundle()
    cand, nodes = candidate_from_model(b["param"], ["float"])
    (key,) = cand  # node names carry a global counter (float:0, float:1, ...)
    assert key.startswith("float:") and cand[key] == "0.0"
    t = OptimizeAnythingTrainer(b["param"])
    out = t.train(b["guide"], b["train_dataset"], mode="real", backend=backend, max_metric_calls=20,
                  params=["float"], proposer=_climbing_proposer(key))
    assert out["status"] == "ok" and out["backend"] == backend
    assert nodes[key].data == 3.0  # target of the task; overshoot (4.0, 5.0...) is worse
    assert isinstance(nodes[key].data, float)  # type restored from JSON text
    assert out["optimized_params"] == [key]
    code = [p for p in b["param"].parameters() if p.name.startswith("__code")][0]
    assert "def emit" in code.data  # frozen parameter untouched


def test_unknown_param_and_bad_backend_and_budget():
    b = _numeric_bundle()
    t = OptimizeAnythingTrainer(b["param"])
    with pytest.raises(ValueError, match="unknown parameter"):
        t.train(b["guide"], b["train_dataset"], params=["nope"])
    with pytest.raises(ValueError):
        t.train(b["guide"], b["train_dataset"], backend="dspy")
    with pytest.raises(ValueError):
        t.train(b["guide"], b["train_dataset"], max_metric_calls=0)


def test_missing_backends_give_actionable_error(monkeypatch):
    import trace_bench.trainers.optimize_anything_trainer as M

    monkeypatch.setattr(M, "_BACKEND_MODULES", {"opentrace": "no_such_mod_a", "gepa": "no_such_mod_b"})
    b = _numeric_bundle()
    with pytest.raises(ImportError, match="experimental"):
        OptimizeAnythingTrainer(b["param"]).train(b["guide"], b["train_dataset"])


@pytest.mark.parametrize("backend", BACKENDS)
def test_multiobjective_scores_reach_side_info(backend):
    """Guide metrics go to side_info['scores'], minimised metrics negated."""
    b = _sweep.load_bundle("internal:multiobjective_convex", {"objective_mode": "pareto"})
    t = OptimizeAnythingTrainer(b["param"])
    t.train(b["guide"], b["train_dataset"], mode="stub", backend=backend, max_metric_calls=2,
            objective_config=b["objective_config"])
    scored = [h for h in t.history if h["scores"]]
    assert scored, t.history
    s = scored[0]["scores"]
    raw = b["guide"].get_score_dict(None, b["param"].data, None)
    assert s == {k: -v for k, v in raw.items()}  # base_loss / reg_loss are minimised


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("task_id", _sweep.task_ids())
def test_plumbing_on_every_task(task_id, backend):
    """Stub mode (identity proposer, no LLM): runs on every task, the model ends
    in a valid state and evaluation errors become fail scores, not crashes."""
    b = _sweep.load_bundle(task_id)
    if b is None:
        pytest.skip("task not loadable offline")
    if not R._has_trainables(b["param"]):
        pytest.skip("no trainable parameter")
    try:
        cand, _ = candidate_from_model(b["param"])
    except (TypeError, ValueError) as exc:
        pytest.skip(f"model not supported: {exc}")
    snap = R._snapshot_model_state(b["param"])
    t = OptimizeAnythingTrainer(b["param"])
    with _sweep.time_limit(300):
        out = t.train(b["guide"], b["train_dataset"], validate_dataset=b.get("validate_dataset"),
                      mode="stub", backend=backend, max_metric_calls=3)
    assert out["status"] == "ok"
    assert out["total_metric_calls"] is None or out["total_metric_calls"] >= 1
    assert t.history and all(isinstance(h["score"], float) for h in t.history)
    assert R._snapshot_model_state(b["param"]) == snap  # identity proposer -> unchanged model


@pytest.mark.parametrize("backend", BACKENDS)
def test_through_benchrunner(tmp_path, backend):
    os.chdir(REPO_ROOT)
    cfg = RunConfig.from_dict({
        "runs_dir": str(tmp_path), "mode": "stub", "seeds": [1],
        "tasks": [{"id": "internal:numeric_param"}],
        "trainers": [{"id": "OptimizeAnythingTrainer",
                      "params_variants": [{"backend": backend, "max_metric_calls": 3, "params": ["float"]}]}],
    })
    s = R.BenchRunner(cfg).run()
    job = next((tmp_path / s.run_id / "jobs").iterdir())
    res = json.loads((job / "results.json").read_text())
    assert res["status"] == "ok", res["feedback"]
    assert res["resolved_optimizer"].startswith(f"optimize_anything[{backend}]")


def test_gepa_alias_fallback_is_recorded(tmp_path):
    """GEPA-* ids resolve to ParetobasedPS when opto.features.gepa is absent: say so."""
    os.chdir(REPO_ROOT)
    info = R._trainer_resolution("GEPA-UCB")
    try:
        import opto.features.gepa.gepa_algorithms  # noqa: F401
        has_gepa_module = True
    except Exception:
        has_gepa_module = False
    assert info["compat_fallback"] is (not has_gepa_module)
    assert R._trainer_resolution("PrioritySearch") == {"requested": "PrioritySearch", "resolved": "PrioritySearch",
                                                       "compat_fallback": False}
    oa = R._trainer_resolution("OptimizeAnythingTrainer")
    assert oa["resolved"].endswith("OptimizeAnythingTrainer") and not oa["compat_fallback"]
    cfg = RunConfig.from_dict({"runs_dir": str(tmp_path), "mode": "stub", "seeds": [1],
                               "tasks": [{"id": "internal:numeric_param"}],
                               "trainers": [{"id": "GEPA-UCB", "params_variants": [{"gepa_iters": 1}]}]})
    s = R.BenchRunner(cfg).run()
    job = next((tmp_path / s.run_id / "jobs").iterdir())
    meta = json.loads((job / "job_meta.json").read_text())
    assert meta["trainer_resolution"]["requested"] == "GEPA-UCB"
    if not has_gepa_module:
        assert any(w["check"] == "trainer_fallback" for w in meta["warnings"])
        assert meta["trainer_resolution"]["resolved"].endswith("ParetobasedPS")
