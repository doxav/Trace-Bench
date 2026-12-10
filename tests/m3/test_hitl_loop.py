"""Human-in-the-loop harness, replayed answers, candidate choice, usage ledger, guide wrappers in BenchRunner."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from trace_bench.hitl import (Decision, DecisionLog, FeedbackPolicy, HumanGate, ReplayResponder, SelectionPolicy,
                              choose_candidate)
from trace_bench.usage import BudgetExceeded, MeteredLLM, UsageLedger

REPO_ROOT = Path(__file__).resolve().parents[2]


def _decision(kind="feedback", info_id=None, draft=None):
    return Decision(request_id="r", kind=kind, step=0, created_at=0.0,
                    payload={"info": {"id": info_id}} if info_id else {}, draft=draft)


def _records():
    gate = HumanGate(responder=lambda d: f"answer for {d.payload['info']['id']}")
    for case in ("a", "b", "a"):
        gate.request("feedback", {"info": {"id": case}})
    gate.request("selection", {"options": []}, default=0)
    return gate.log.records


def test_replay_in_order_and_by_case():
    in_order = ReplayResponder(_records())
    assert [in_order(_decision()) for _ in range(4)] == ["answer for a", "answer for b", "answer for a", None]
    by_case = ReplayResponder(_records(), match="payload.info.id")
    assert by_case(_decision(info_id="b")) == "answer for b"
    assert by_case(_decision(info_id="b")) is None  # each answer is used once
    assert by_case(_decision(info_id="a")) == "answer for a" and by_case.remaining == 1
    assert by_case(_decision(info_id="zzz")) is None and by_case(_decision()) is None
    annotations = ReplayResponder(_records(), match="payload.info.id", reuse=True)
    assert [annotations(_decision(info_id="b")) for _ in range(3)] == ["answer for b"] * 3


def test_choose_candidate_policies():
    gate = HumanGate(responder=lambda d: d.payload["options"][-1]["index"])  # always the last shortlisted
    scores = [0.5, 0.9, 0.89]
    assert choose_candidate(gate, SelectionPolicy("never"), "abc", scores) == (1, None)
    idx, dec = choose_candidate(gate, SelectionPolicy("close_scores", top_k=2, margin=0.05), "abc", scores)
    assert idx == 2 and dec.kind == "selection" and dec.draft == 1
    idx, dec = choose_candidate(gate, SelectionPolicy("close_scores", margin=0.001), "abc", scores)
    assert idx == 1 and dec is None  # not close: automatic choice, no request
    bad = HumanGate(responder=lambda d: 99)  # outside the shortlist: keep the automatic choice
    assert choose_candidate(bad, SelectionPolicy("each_step"), "abc", scores)[0] == 1
    with pytest.raises(ValueError):
        choose_candidate(gate, SelectionPolicy("each_step"), "ab", scores)


def test_usage_ledger_limits_and_tokens():
    class Resp:
        usage = {"prompt_tokens": 7, "completion_tokens": 3}

    ledger = UsageLedger(limits={"agent": 2})
    llm = MeteredLLM(lambda *a, **k: Resp(), ledger, "agent")
    llm(), llm()
    with pytest.raises(BudgetExceeded):
        llm()
    s = ledger.summary()["agent"]
    assert s["calls"] == 2 and s["prompt_tokens"] == 14 and s["completion_tokens"] == 6 and s["limit"] == 2
    assert ledger.remaining("agent") == 0 and ledger.remaining("other") is None
    ledger.reserve("runs")
    assert ledger.calls() == 3 and ledger.calls("runs") == 1


def _toy_model():
    """A Trace model whose output is its trainable number; the guide wants 10."""
    from opto import trace
    from opto.optimizers.optimizer import Optimizer
    from opto.trainer.guide import Guide

    @trace.model
    class Toy:
        def __init__(self):
            self.x = trace.node(0, trainable=True, name="x")

        def forward(self, q):
            return self.x + 0

    class G(Guide):
        def get_feedback(self, task, response, info, **kw):
            v = getattr(response, "data", response)
            return -abs(10 - v), f"distance {abs(10 - v)}"

    class Step(Optimizer):  # proposes x+1, x+2, ... on successive calls
        def __init__(self, params):
            super().__init__(params)
            self.n = 0

        def _step(self, *a, **k):
            self.n += 1
            return {p: p.data + self.n for p in self.parameters}

    model = Toy()
    return model, G(), Step(model.parameters())


def test_optimize_with_human_loop():
    from trace_bench.hitl_loop import optimize_with_human

    model, guide, opt = _toy_model()
    train = [(i, {"id": f"c{i}"}) for i in range(3)]
    log = DecisionLog()
    asked = []

    def human(d):
        asked.append(d.kind)
        return "go up" if d.kind == "feedback" else d.payload["options"][-1]["index"]  # worst shortlisted

    gate = HumanGate(responder=human, log=log)
    ledger = UsageLedger(limits={"model_run": 100})
    res = optimize_with_human(model, guide, train, opt, steps=2, candidates=2, batch_size=1, gate=gate,
                              ledger=ledger, feedback_policy=FeedbackPolicy("first_k", k=1),
                              selection_policy=SelectionPolicy("final"))
    # step 0: x=0, candidates 1, 2 -> x=2; step 1: candidates 5, 6 -> x=6 ("final" never fires inside the loop)
    assert [r["chosen"] for r in res["history"]] == [2, 2] and res["final"] == {"x": 6}
    assert res["history"][0]["candidate_scores"] == [-10.0, -9.0, -8.0] and res["history"][0]["human_feedback"]
    assert asked == ["feedback"] and res["usage"]["model_run"]["calls"] == 2 * (1 + 2)

    model, guide, opt = _toy_model()
    gate = HumanGate(responder=human)
    res = optimize_with_human(model, guide, train, opt, steps=1, candidates=2, batch_size=1, gate=gate,
                              selection_policy=SelectionPolicy("each_step"))
    assert res["history"][0]["chosen"] == 0 and res["history"][0]["chosen_by"] == "human"  # human kept x=0
    assert res["final"] == {"x": 0}

    model, guide, opt = _toy_model()
    res = optimize_with_human(model, guide, train, opt, steps=5, candidates=2, batch_size=1,
                              ledger=UsageLedger(limits={"model_run": 4}))
    assert res["stopped"] == "budget" and len(res["history"]) == 1


def test_benchrunner_feedback_wrappers_and_replay(tmp_path):
    """feedback_template and replayed human feedback are applied, recorded, and never reach the trainer."""
    import trace_bench.runner as R
    from trace_bench.config import RunConfig
    from trace_bench.resolve import resolve_trainer_kwargs

    os.chdir(REPO_ROOT)
    replay = tmp_path / "human.jsonl"
    gate = HumanGate(responder=lambda d: "Try a larger value.", log=DecisionLog(replay))
    gate.request("feedback", {})
    cfg = RunConfig.from_dict({
        "runs_dir": str(tmp_path / "runs"), "mode": "stub", "seeds": [1],
        "tasks": [{"id": "internal:numeric_param"}],
        "trainers": [{"id": "PrioritySearch", "params_variants": [
            {"ps_steps": 1, "ps_batches": 1, "feedback_template": "score_first",
             "human_feedback": {"policy": "first_k", "k": 1, "replay": str(replay)}}]},
            {"id": "NoOpTrainer", "params_variants": [{"human_feedback": {"policy": "first_k"}}]}],
    })
    s = R.BenchRunner(cfg).run()
    run = tmp_path / "runs" / s.run_id
    metas = {m["trainer_id"]: m for m in (json.loads((j / "job_meta.json").read_text()) for j in (run / "jobs").iterdir())}
    ps = metas["PrioritySearch"]
    wrappers = ps["trainable_selection"]["guide_wrappers"]
    assert wrappers["feedback_template"] == "score_first" and wrappers["human_feedback"]["policy"] == "first_k"
    decisions = DecisionLog.read(run / "jobs" / ps["job_id"] / "artifacts" / "decisions.jsonl")
    assert decisions and decisions[0]["final"] == "Try a larger value."
    noop = json.loads((run / "jobs" / metas["NoOpTrainer"]["job_id"] / "results.json").read_text())
    assert noop["status"] == "failed" and "replay" in noop["feedback"]
    kw = resolve_trainer_kwargs({"feedback_template": "raw", "human_feedback": {}, "num_steps": 1}, "NoOpTrainer")
    assert "feedback_template" not in kw and "human_feedback" not in kw


def test_run_session_from_setup_config():
    """The setup tab's session config drives the loop: targets, policies, multi-metric scoring."""
    from opto.trainer.guide import Guide

    from trace_bench.hitl_loop import run_session, weighted_scalarizer
    from trace_bench.ui.setup_tab import default_session, task_parameters

    model, guide, opt = _toy_model()

    class Metrics(Guide):  # score dict: closeness to 10, and a size to minimise
        def get_feedback(self, task, response, info, **kw):
            return guide.get_feedback(task, response, info)

        def get_score_dict(self, task, response, info, **kw):
            v = getattr(response, "data", response)
            return {"close": -abs(10 - v), "size": float(v)}

    bundle = {"param": model, "guide": Metrics(), "train_dataset": {"inputs": [0, 1], "infos": [{"id": "a"}, {"id": "b"}]}}
    session = default_session("toy", task_parameters(model), ["close", "size"])
    session.update(steps=1, candidates=2, batch_size=1, human_selection={"policy": "each_step", "top_k": 3})
    picks = []
    gate = HumanGate(responder=lambda d: picks.append(d.payload["options"]) or d.draft)
    res = run_session(bundle, session, gate=gate, optimizer=opt)
    assert res["final"] == {"x": 2} and len(picks[0]) == 3
    # size weighted heavily as a cost: keeping x=0 wins
    model, guide, opt = _toy_model()
    bundle["param"] = model
    session["objective"] = {"mode": "weighted", "weights": {"close": 1.0, "size": 5.0}, "minimize": ["size"]}
    assert run_session(bundle, session, optimizer=opt)["final"] == {"x": 0}
    assert weighted_scalarizer({"a": 2, "b": 1}, ["b"])({"a": 1.0, "b": 3.0}) == -1.0
