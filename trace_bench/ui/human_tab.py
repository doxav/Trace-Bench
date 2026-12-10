"""A 'Human review' tab for any HumanGate (see trace_bench.hitl).

Usage, in the process that runs the optimisation::

    from trace_bench.hitl import HumanGate, DecisionLog
    from trace_bench.ui import register_ui_tab, launch_ui
    from trace_bench.ui.human_tab import gate_tab_builder

    gate = HumanGate(log=DecisionLog("runs/decisions.jsonl"), timeout=900)
    register_ui_tab("Human review", gate_tab_builder(gate))
    # start the optimisation thread with HumanFeedbackGuide(guide, gate, policy)
    launch_ui("runs")

The tab polls the gate, shows what the optimiser asks (payload and machine
draft), and sends the reviewer's answer, the draft unchanged, or nothing (the
request's default). Pure helpers are tested without Gradio.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional

from trace_bench.hitl import HumanGate

__all__ = ["pending_rows", "request_detail", "answer_request", "gate_tab_builder"]


def pending_rows(gate: HumanGate) -> List[Dict[str, Any]]:
    return [
        {"request_id": d.request_id, "kind": d.kind, "step": d.step, "policy": d.meta.get("policy", "")}
        for d in gate.pending()
    ]


def request_detail(gate: HumanGate, request_id: Optional[str]) -> Dict[str, Any]:
    for d in gate.pending():
        if d.request_id == request_id:
            return {"kind": d.kind, "step": d.step, "payload": d.payload, "draft": d.draft, "meta": d.meta}
    return {}


def answer_request(gate: HumanGate, request_id: Optional[str], text: Optional[str], use_draft: bool = False) -> str:
    detail = request_detail(gate, request_id)
    if not detail:
        return "No such pending request (answered, timed out, or cancelled)."
    answer: Any = detail.get("draft") if use_draft else text
    if not use_draft and (text is None or not str(text).strip()):
        return "Empty answer not sent: type an answer, or accept the draft."
    ok = gate.respond(str(request_id), answer)
    return "Sent." if ok else "Too late: the request is no longer pending."


def gate_tab_builder(gate: HumanGate, poll_seconds: float = 2.0) -> Callable[[Any, Any], None]:
    """Return a ``register_ui_tab`` builder bound to ``gate``."""

    def build(gr: Any, ctx: Any) -> None:
        gr.Markdown("Requests from a running optimisation. Unanswered requests fall back to their "
                    "default after the gate's timeout; every decision is logged.")
        table = gr.Dataframe(label="Pending requests", interactive=False)
        req = gr.Dropdown(choices=[], label="Request")
        detail = gr.JSON(label="What the optimiser shows")
        text = gr.Textbox(label="Your answer", lines=6)
        with gr.Row():
            send = gr.Button("Send answer", variant="primary")
            accept = gr.Button("Accept draft unchanged")
        status = gr.Markdown()
        summary = gr.JSON(label="Decision log summary")

        def _poll(current):
            rows = pending_rows(gate)
            ids = [r["request_id"] for r in rows]
            cols = ["request_id", "kind", "step", "policy"]
            keep = current if current in ids else (ids[0] if ids else None)
            return ({"headers": cols, "data": [[r[c] for c in cols] for r in rows]},
                    gr.Dropdown(choices=ids, value=keep), gate.log.summary())

        req.change(lambda rid: request_detail(gate, rid), inputs=[req], outputs=[detail])
        send.click(lambda rid, t: answer_request(gate, rid, t), inputs=[req, text], outputs=[status])
        accept.click(lambda rid: answer_request(gate, rid, None, use_draft=True), inputs=[req], outputs=[status])
        timer_cls = getattr(gr, "Timer", None)
        if timer_cls is not None:
            timer_cls(poll_seconds).tick(_poll, inputs=[req], outputs=[table, req, summary])
        else:  # older Gradio: manual refresh
            gr.Button("Refresh").click(_poll, inputs=[req], outputs=[table, req, summary])

    return build
