"""trainable_params / frozen_params: choose what an optimiser may change, on any task."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import trace_bench.runner as R
from trace_bench.config import RunConfig
from trace_bench.resolve import resolve_trainer_kwargs

from . import _sweep

REPO_ROOT = Path(__file__).resolve().parents[2]


def _trainable_names(model):
    ps = [model] if not hasattr(model, "parameters") else list(model.parameters())
    return sorted(p.name for p in ps if getattr(p, "trainable", False))


def test_selection_semantics():
    os.chdir(REPO_ROOT)
    b = _sweep.load_bundle("internal:numeric_param")
    names = _trainable_names(b["param"])
    code = [n for n in names if n.startswith("__code")][0]
    num = [n for n in names if n.startswith("float")][0]
    sel = R._select_trainables(b["param"], include=["float"])
    assert sel == {"trainable": [num], "frozen": [code]} and _trainable_names(b["param"]) == [num]
    b = _sweep.load_bundle("internal:numeric_param")  # fresh load: new global counters in names
    names = _trainable_names(b["param"])
    code = [n for n in names if n.startswith("__code")][0]
    num = [n for n in names if n.startswith("float")][0]
    assert R._select_trainables(b["param"], exclude=[code])["trainable"] == [num]  # full name works too
    b = _sweep.load_bundle("internal:numeric_param")
    assert R._select_trainables(b["param"]) == {} and len(_trainable_names(b["param"])) == 2


@pytest.mark.parametrize("include,exclude,msg", [
    (["nope"], None, "unknown parameter"),
    (None, ["nope"], "unknown parameter"),
    (["float"], ["float"], "leave no trainable"),
])
def test_selection_errors(include, exclude, msg):
    b = _sweep.load_bundle("internal:numeric_param")
    with pytest.raises(ValueError, match=msg):
        R._select_trainables(b["param"], include=include, exclude=exclude)


def test_unsupported_model_type():
    with pytest.raises(ValueError, match="not supported"):
        R._select_trainables(object(), include=["x"])


def test_keys_never_reach_trainers():
    kw = resolve_trainer_kwargs({"trainable_params": ["a"], "frozen_params": ["b"], "num_steps": 2}, "NoOpTrainer")
    assert "trainable_params" not in kw and "frozen_params" not in kw and kw["num_steps"] == 2


@pytest.mark.parametrize("task_id", _sweep.task_ids())
def test_freeze_each_parameter_on_every_task(task_id):
    """For every task with >= 2 trainable parameters, freezing any one leaves exactly
    the others trainable; for single-parameter tasks, selecting it is a no-op."""
    b = _sweep.load_bundle(task_id)
    if b is None:
        pytest.skip("task not loadable offline")
    try:
        names = _trainable_names(b["param"])
    except Exception:
        pytest.skip("model without parameters()")
    if not names:
        pytest.skip("no trainable parameter")
    if len(names) == 1:
        sel = R._select_trainables(b["param"], include=[names[0]])
        assert sel == {"trainable": names, "frozen": []}
        return
    for k in range(len(names)):
        b = _sweep.load_bundle(task_id)  # fresh bundle; node names get new global counters
        fresh = _trainable_names(b["param"])
        frozen = fresh[k]
        sel = R._select_trainables(b["param"], exclude=[frozen])
        assert sel["frozen"] == [frozen] and _trainable_names(b["param"]) == sorted(set(fresh) - {frozen})


@pytest.mark.parametrize("timeout", [None, 120])
def test_benchrunner_frozen_param_unchanged_and_recorded(tmp_path, monkeypatch, timeout):
    """In-process and subprocess paths: the selection is applied and recorded in
    job_meta; a bad name fails the job with a clear message."""
    os.chdir(REPO_ROOT)
    cfg = RunConfig.from_dict({
        "runs_dir": str(tmp_path), "mode": "stub", "seeds": [1], "job_timeout": timeout,
        "tasks": [{"id": "internal:numeric_param"}],
        "trainers": [{"id": "PrioritySearch",
                      "params_variants": [{"ps_steps": 1, "ps_batches": 1, "frozen_params": ["float"]}]},
                     {"id": "NoOpTrainer", "params_variants": [{"trainable_params": ["missing_name"]}]}],
    })
    s = R.BenchRunner(cfg, job_timeout=timeout).run()
    metas = [json.loads((j / "job_meta.json").read_text()) for j in (tmp_path / s.run_id / "jobs").iterdir()]
    results = {m["trainer_id"]: json.loads((tmp_path / s.run_id / "jobs" / m["job_id"] / "results.json").read_text())
               for m in metas}
    ps_meta = [m for m in metas if m["trainer_id"] == "PrioritySearch"][0]
    assert ps_meta["trainable_selection"]["frozen"][0].startswith("float")
    final = json.loads((tmp_path / s.run_id / "jobs" / ps_meta["job_id"] / "artifacts" / "final_state.json").read_text())
    assert [p["value"] for p in final["parameters"] if p["name"].startswith("float")] == [0.0]
    assert results["NoOpTrainer"]["status"] == "failed"
    assert "trainable_selection_error" in results["NoOpTrainer"]["feedback"]


def test_equal_valued_nodes_are_distinguished():
    """Trace nodes overload ==; two parameters holding the same value must still
    be frozen independently (internal:multi_param has two 0.0 floats)."""
    b = _sweep.load_bundle("internal:multi_param")
    floats = [p for p in b["param"].parameters() if p.name.startswith("float")]
    assert len(floats) == 2 and floats[0].data == floats[1].data
    sel = R._select_trainables(b["param"], exclude=[floats[1].name])
    assert sel["frozen"] == [floats[1].name]
    assert floats[0].trainable is True and floats[1].trainable is False


def test_opto_optimizer_ignores_frozen_parameters():
    """The freezing mechanism: OpenTrace optimisers only update trainable nodes."""
    from opto import trace
    from opto.optimizers.optimizer import Optimizer

    a, b = trace.node(1.0, trainable=True), trace.node(2.0, trainable=True)

    class _Opt(Optimizer):
        def _step(self, *args, **kwargs):
            return {}

    opt = _Opt([a, b])
    R._select_trainables(a, include=[a.name])  # no-op on a single node
    b.trainable = False
    opt.update({a: 10.0, b: 20.0})
    assert a.data == 10.0 and b.data == 2.0


def test_runner_settings_make_distinct_jobs():
    """Variants differing only in runner-applied settings (targets, feedback template, replayed human
    feedback) are distinct jobs; configs without them keep their job ids."""
    from trace_bench.matrix import expand_matrix

    base = {"ps_steps": 1}
    variants = [base, {**base, "trainable_params": ["a"]}, {**base, "frozen_params": ["a"]},
                {**base, "feedback_template": "raw"}, {**base, "human_feedback": {"replay": "x.jsonl"}}]
    cfg = RunConfig.from_dict({"mode": "stub", "seeds": [1], "tasks": [{"id": "internal:numeric_param"}],
                               "trainers": [{"id": "PrioritySearch", "params_variants": variants}]})
    jobs = expand_matrix(cfg)
    assert len({j.job_id for j in jobs}) == len(variants)
    assert "job_settings" not in jobs[0].resolved_kwargs
