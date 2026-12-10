"""Human-in-the-loop policies, gate, decision log and guide wrapper."""
from __future__ import annotations

import threading
import time

import pytest

from trace_bench.hitl import (
    DecisionLog,
    FeedbackPolicy,
    HumanFeedbackGuide,
    HumanGate,
    SelectionPolicy,
)
from trace_bench.runner import _extract_response, _score_dataset

from . import _sweep


# ---------------------------------------------------------------- policies
@pytest.mark.parametrize(
    "policy,step,history,score,expected",
    [
        (FeedbackPolicy("never"), 0, [], 0.0, False),
        (FeedbackPolicy("every_step"), 99, [], None, True),
        (FeedbackPolicy("first_k", k=2), 0, [], 0.0, True),
        (FeedbackPolicy("first_k", k=2), 1, [0.1], 0.0, True),
        (FeedbackPolicy("first_k", k=2), 2, [0.1, 0.2], 0.0, False),
        (FeedbackPolicy("first_k", k=0), 0, [], 0.0, False),
        (FeedbackPolicy("low_score", threshold=0.5), 3, [], 0.49, True),
        (FeedbackPolicy("low_score", threshold=0.5), 3, [], 0.5, False),
        (FeedbackPolicy("low_score", threshold=0.5), 3, [], None, False),
        (FeedbackPolicy("low_score", threshold=0.5), 3, [], float("nan"), False),
        (FeedbackPolicy("low_score", threshold=0.5), 3, [], {"a": 1}, False),
        # stagnation: last 2 steps did not beat the earlier best
        (FeedbackPolicy("on_stagnation", patience=2), 3, [0.5, 0.4, 0.5], None, True),
        (FeedbackPolicy("on_stagnation", patience=2), 3, [0.5, 0.4, 0.6], None, False),
        (FeedbackPolicy("on_stagnation", patience=2), 1, [0.5, 0.5], None, False),  # not enough history
        (FeedbackPolicy("on_stagnation", patience=1, min_delta=0.05), 2, [0.5, 0.54], None, True),
        (FeedbackPolicy("on_stagnation", patience=1), 2, [0.5, None, float("nan"), 0.4], None, True),
    ],
)
def test_feedback_policy_truth_table(policy, step, history, score, expected):
    assert policy.should_ask(step, history, score) is expected


@pytest.mark.parametrize("kwargs", [dict(mode="sometimes"), dict(mode="first_k", k=-1),
                                    dict(mode="on_stagnation", patience=0), dict(min_delta=-1)])
def test_feedback_policy_validation(kwargs):
    with pytest.raises(ValueError):
        FeedbackPolicy(**kwargs)


def test_selection_policy():
    scores = [0.50, None, 0.70, 0.69, float("nan"), 0.10]
    p = SelectionPolicy("close_scores", top_k=3, margin=0.02)
    assert p.shortlist(scores) == [2, 3, 0]
    assert p.should_ask(scores) is True
    assert SelectionPolicy("close_scores", margin=0.0).should_ask(scores) is False
    assert SelectionPolicy("final").should_ask(scores) is False
    assert SelectionPolicy("final").should_ask(scores, is_final=True) is True
    assert SelectionPolicy("each_step").should_ask(scores) is True
    assert SelectionPolicy("never").should_ask(scores, is_final=True) is False
    # fewer than two valid candidates -> nothing to choose
    assert SelectionPolicy("each_step").should_ask([None, 0.3]) is False
    assert SelectionPolicy("each_step").shortlist([]) == []
    # ties are stable (lowest index first)
    assert SelectionPolicy(top_k=2).shortlist([0.5, 0.5, 0.5]) == [0, 1]
    with pytest.raises(ValueError):
        SelectionPolicy("random")


# ---------------------------------------------------------------- gate + log
def test_gate_with_responder_and_log(tmp_path):
    log = DecisionLog(tmp_path / "decisions.jsonl")
    gate = HumanGate(responder=lambda d: d.draft.upper(), log=log)
    ans, d = gate.request("feedback", {"x": 1}, draft="abc", step=3)
    assert ans == "ABC" and d.status == "answered" and d.source == "human" and d.edited is True
    gate2 = HumanGate(responder=lambda d: 1 / 0, log=log)
    ans2, d2 = gate2.request("selection", default=7)
    assert ans2 == 7 and d2.status == "error" and "ZeroDivisionError" in d2.meta["error"]
    recs = DecisionLog.read(tmp_path / "decisions.jsonl")
    assert [r["kind"] for r in recs] == ["feedback", "selection"]
    assert {"request_id", "created_at", "answered_at", "latency_s", "draft", "final", "source", "status"} <= set(recs[0])
    s = log.summary()
    assert s["requests"] == 2 and s["answered"] == 1 and s["edited"] == 1


def test_gate_blocking_answered_from_another_thread():
    gate = HumanGate(timeout=5)
    out = {}

    def worker():
        out["ans"], out["d"] = gate.request("selection", {"cands": [0, 1]}, default=0)

    t = threading.Thread(target=worker)
    t.start()
    pend = gate.wait_for_pending(timeout=5)
    assert len(pend) == 1
    assert gate.respond("unknown-id", 1) is False
    assert gate.respond(pend[0].request_id, 1) is True
    t.join(5)
    assert out["ans"] == 1 and out["d"].status == "answered"
    assert gate.pending() == []


def test_gate_timeout_uses_default_and_never_hangs():
    gate = HumanGate(timeout=0.05)
    t0 = time.monotonic()
    ans, d = gate.request("feedback", default="auto")
    assert ans == "auto" and d.status == "timeout" and d.source == "default"
    assert time.monotonic() - t0 < 2


def test_gate_parallel_requests_and_close():
    gate = HumanGate(timeout=10)
    results = []
    threads = [threading.Thread(target=lambda i=i: results.append(gate.request("f", {"i": i}, default=-1)[0]))
               for i in range(4)]
    for t in threads:
        t.start()
    deadline = time.monotonic() + 5
    while len(gate.pending()) < 4 and time.monotonic() < deadline:
        time.sleep(0.01)
    pend = gate.pending()
    assert len(pend) == 4
    gate.respond(pend[0].request_id, pend[0].payload["i"])
    gate.close()  # the three others get their default immediately
    for t in threads:
        t.join(5)
    assert sorted(results) == sorted([pend[0].payload["i"], -1, -1, -1])
    assert gate.log.summary()["requests"] == 4
    # after close, new requests return the default without blocking
    assert gate.request("f", default="d")[0] == "d"


# ---------------------------------------------------------------- guide wrapper
class _ToyGuide:
    def get_feedback(self, task, response, info=None, **kw):
        return (1.0 if response == info else 0.0), f"expected {info}"

    def __call__(self, task, response, info=None, **kw):
        return self.get_feedback(task, response, info)

    def get_score_dict(self, task, response, info=None, **kw):
        return {"acc": 1.0 if response == info else 0.0, "len": float(len(str(response)))}


def test_wrapper_first_k_steps_and_calls_per_step():
    asked = []
    gate = HumanGate(responder=lambda d: asked.append(d.step) or "be concise")
    g = HumanFeedbackGuide(_ToyGuide(), gate, FeedbackPolicy("first_k", k=2), calls_per_step=2)
    for _ in range(6):
        s, fb = g("q", "a", "a")
        assert s == 1.0
    assert asked == [0, 0, 1, 1]
    assert g.history == [1.0, 1.0, 1.0]


def test_wrapper_never_asks_during_evaluation_and_score_dict_passthrough():
    gate = HumanGate(responder=lambda d: pytest.fail("asked during evaluation"))
    g = HumanFeedbackGuide(_ToyGuide(), gate, FeedbackPolicy("every_step"))
    with g.evaluation_context():
        assert g("q", "a", "b")[0] == 0.0
    assert g.metric("q", "a", "a") == 1.0
    assert g.get_score_dict("q", "abc", "abc") == {"acc": 1.0, "len": 3.0}
    assert g._calls == 0  # evaluation calls do not advance steps


@pytest.mark.parametrize("merge,answer,check", [
    ("append", "H", lambda fb: fb.endswith("Human feedback: H") and fb.startswith("expected")),
    ("prepend", "H", lambda fb: fb.startswith("Human feedback: H")),
    ("replace", "H", lambda fb: fb == "H"),
    ("append", "   ", lambda fb: fb == "expected b"),
    ("append", None, lambda fb: fb == "expected b"),
])
def test_wrapper_merge_modes(merge, answer, check):
    g = HumanFeedbackGuide(_ToyGuide(), HumanGate(responder=lambda d: answer), FeedbackPolicy("every_step"), merge=merge)
    s, fb = g("q", "a", "b")
    assert s == 0.0 and check(fb), fb


def test_runner_scoring_does_not_ask_human():
    gate = HumanGate(responder=lambda d: pytest.fail("runner evaluation asked a human"))
    bundle = {"param": lambda x: x, "guide": HumanFeedbackGuide(_ToyGuide(), gate, FeedbackPolicy("every_step"))}
    res = _score_dataset(bundle, {"inputs": ["a", "b"], "infos": ["a", "c"]}, "validate_dataset")
    assert res["score"] == 0.5


# ---------------------------------------------------------------- generic sweep
class _Spy:
    """Calls the real guide and records what it returned (guides may be stochastic)."""

    def __init__(self, base):
        self._base, self.returned = base, []

    def get_feedback(self, task, response, info=None, **kw):
        fn = getattr(self._base, "get_feedback", None)
        out = fn(task, response, info, **kw) if callable(fn) else self._base(task, response, info, **kw)
        self.returned.append(out)
        return out

    def __getattr__(self, name):
        if name.startswith("__") or name == "_base":
            raise AttributeError(name)
        return getattr(self._base, name)


def _same(a, b):
    return a == b or (isinstance(a, float) and isinstance(b, float) and a != a and b != b)


@pytest.mark.parametrize("task_id", _sweep.task_ids())
def test_wrapper_is_transparent_on_every_task(task_id):
    """On every task, with the task's real guide: the wrapper returns exactly the
    guide's score; 'never' returns its feedback unchanged; 'every_step' appends
    the human text after it."""
    bundle = _sweep.load_bundle(task_id)
    if bundle is None:
        pytest.skip("task not loadable offline")
    x, info = _sweep.first_example(bundle)
    base = bundle["guide"]
    with _sweep.time_limit(120):
        y = _extract_response(bundle["param"], x)
        spy = _Spy(base)
        s1, f1 = HumanFeedbackGuide(spy, HumanGate(responder=lambda d: "X"), FeedbackPolicy("never"))(x, y, info)
        s2, f2 = HumanFeedbackGuide(spy, HumanGate(responder=lambda d: "Check the units."),
                                    FeedbackPolicy("every_step"))(x, y, info)
    (b1, bf1), (b2, bf2) = spy.returned
    assert _same(s1, b1) and _same(s2, b2)
    assert f1 == bf1
    assert f2 == f"{bf2}\n\nHuman feedback: Check the units."
    # attributes of the wrapped guide stay reachable (e.g. set_trace_bench_context)
    wrapped = HumanFeedbackGuide(base, HumanGate(), FeedbackPolicy("never"))
    assert hasattr(wrapped, "set_trace_bench_context") == hasattr(base, "set_trace_bench_context")
