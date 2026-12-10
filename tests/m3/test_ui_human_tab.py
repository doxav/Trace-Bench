"""Human review tab: a reviewer answers a running HumanFeedbackGuide through the UI helpers."""
from __future__ import annotations

import threading
import time

import pytest

from trace_bench.hitl import DecisionLog, FeedbackPolicy, HumanFeedbackGuide, HumanGate
from trace_bench.ui.human_tab import answer_request, gate_tab_builder, pending_rows, request_detail


class _Guide:
    def get_feedback(self, task, response, info=None, **kw):
        return 0.0, "machine says: wrong year"


def _wait_pending(gate, n=1, timeout=5.0):
    deadline = time.monotonic() + timeout
    while len(gate.pending()) < n and time.monotonic() < deadline:
        time.sleep(0.01)
    return gate.pending()


def test_reviewer_answers_running_optimiser(tmp_path):
    gate = HumanGate(log=DecisionLog(tmp_path / "d.jsonl"), timeout=10)
    guide = HumanFeedbackGuide(_Guide(), gate, FeedbackPolicy("every_step"))
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", guide("q", "1901", "1900")))
    t.start()
    pend = _wait_pending(gate)
    rows = pending_rows(gate)
    assert [r["request_id"] for r in rows] == [pend[0].request_id] and rows[0]["policy"] == "every_step"
    det = request_detail(gate, rows[0]["request_id"])
    assert det["draft"] == "machine says: wrong year" and det["payload"]["response"] == "1901"
    assert "Empty answer" in answer_request(gate, rows[0]["request_id"], "   ")
    assert answer_request(gate, rows[0]["request_id"], "Use the context date.") == "Sent."
    t.join(5)
    assert out["r"] == (0.0, "machine says: wrong year\n\nHuman feedback: Use the context date.")
    assert "No such pending" in answer_request(gate, rows[0]["request_id"], "late")
    assert gate.log.summary()["answered"] == 1


def test_accept_draft(tmp_path):
    gate = HumanGate(timeout=10)
    guide = HumanFeedbackGuide(_Guide(), gate, FeedbackPolicy("every_step"), merge="replace")
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", guide("q", "a", "b")))
    t.start()
    rid = _wait_pending(gate)[0].request_id
    assert answer_request(gate, rid, None, use_draft=True) == "Sent."
    t.join(5)
    assert out["r"][1] == "machine says: wrong year"
    rec = gate.log.records[0]
    assert rec["edited"] is False and rec["source"] == "human"


def test_tab_builds_with_gradio(tmp_path):
    pytest.importorskip("gradio")
    from trace_bench.ui import build_ui

    demo = build_ui(str(tmp_path), extra_tabs=[("Human review", gate_tab_builder(HumanGate()))],
                    include_registered_tabs=False)
    assert demo.trace_bench_failed_tabs == []
    assert "Human review" in demo.trace_bench_extra_tabs
