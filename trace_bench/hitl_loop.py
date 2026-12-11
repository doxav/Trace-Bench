"""A minimal optimisation loop with a human in it, for any Trace model.

One step: run the model on a minibatch, collect feedback (the human adds
theirs when the feedback policy fires), let the optimiser propose
``candidates`` updates, score each on the same minibatch, then keep the best
one, or the one a human picks when the selection policy fires. The current
parameters are always candidate 0, so a step can keep them.

Everything a human did is in the gate's :class:`~trace_bench.hitl.DecisionLog`;
the per-step history is returned, and ``ledger`` (``trace_bench.usage``)
counts model runs under ``run_role`` and stops at its limit.

It is a harness, not a trainer: for benchmarks over seeds and trainers use
BenchRunner, whose ``human_feedback`` variant replays this loop's log.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from trace_bench.hitl import (FeedbackPolicy, HumanFeedbackGuide, HumanGate, SelectionPolicy, choose_candidate)
from trace_bench.usage import BudgetExceeded, UsageLedger

__all__ = ["optimize_with_human", "run_session", "weighted_scalarizer", "param_values", "set_param_values"]


def _name(p: Any) -> str:
    return str(getattr(p, "name", "") or "").split(":", 1)[0]


def param_values(params: Sequence[Any]) -> Dict[str, Any]:
    return {_name(p): p.data for p in params}


def set_param_values(params: Sequence[Any], values: Dict[str, Any]) -> None:
    for p in params:
        if _name(p) in values:
            p._data = values[_name(p)]


def optimize_with_human(
    model: Any,
    guide: Any,
    train: Sequence[Tuple[Any, Any]],
    optimizer: Any,
    *,
    steps: int = 4,
    candidates: int = 3,
    batch_size: int = 2,
    feedback_policy: FeedbackPolicy = FeedbackPolicy("never"),
    selection_policy: SelectionPolicy = SelectionPolicy("never"),
    gate: Optional[HumanGate] = None,
    ledger: Optional[UsageLedger] = None,
    run_role: str = "model_run",
    on_step: Optional[Callable[[Dict[str, Any]], None]] = None,
    scalarize: Optional[Callable[[Dict[str, float]], float]] = None,
) -> Dict[str, Any]:
    """Optimise ``optimizer.parameters`` of ``model`` on ``train`` = [(input, info), ...].

    Candidates are compared on the guide's score, or on ``scalarize(guide.get_score_dict(...))``
    when given (several metrics, e.g. :func:`weighted_scalarizer`).
    """
    from opto.trainer.utils import batchify

    gate = gate or HumanGate(responder=lambda d: None)
    hguide = HumanFeedbackGuide(guide, gate, feedback_policy, calls_per_step=batch_size)
    params = [p for p in optimizer.parameters if getattr(p, "trainable", False)]
    ledger = ledger or UsageLedger()
    history: List[Dict[str, Any]] = []
    stopped = "steps"

    def run(x: Any) -> Any:
        ledger.reserve(run_role)
        return model(x)

    def one_score(x: Any, out: Any, info: Any) -> float:
        if scalarize is None:
            return float(hguide.metric(x, out, info))
        return float(scalarize(hguide.get_score_dict(x, out, info)))

    def batch_score(batch: Sequence[Tuple[Any, Any]]) -> float:
        with hguide.evaluation_context():
            return sum(one_score(x, run(x).data, info) for x, info in batch) / len(batch)

    for step in range(steps):
        t0 = time.time()
        batch = [train[(step * batch_size + j) % len(train)] for j in range(batch_size)]
        try:
            outputs = [run(x) for x, _ in batch]
            fbs = [hguide.get_feedback(x, out.data, info) for (x, info), out in zip(batch, outputs)]
            current = param_values(params)
            optimizer.zero_feedback()
            optimizer.backward(batchify(*outputs), batchify(*[f for _, f in fbs]).data)
            pool = [current]
            for _ in range(candidates):
                update = optimizer.propose()
                optimizer.project(update)
                cand = {**current, **{_name(p): v for p, v in update.items() if getattr(p, "trainable", False)}}
                if cand not in pool:
                    pool.append(cand)
            if scalarize is None:
                scores = [sum(float(s) for s, _ in fbs) / len(fbs)]
            else:
                with hguide.evaluation_context():
                    scores = [sum(one_score(x, o.data, i) for (x, i), o in zip(batch, outputs)) / len(batch)]
            for cand in pool[1:]:
                set_param_values(params, cand)
                scores.append(batch_score(batch))
            set_param_values(params, current)
        except BudgetExceeded:
            set_param_values(params, current if "current" in locals() else param_values(params))
            stopped = "budget"
            break

        def describe(c: Dict[str, Any]) -> Dict[str, Any]:
            return {k: v for k, v in c.items() if v != current.get(k)} or {"(unchanged)": "keep current values"}

        index, decision = choose_candidate(gate, selection_policy, pool, scores, step=step, describe=describe)
        set_param_values(params, pool[index])
        row = {
            "step": step,
            "batch": [str(info.get("id", i)) if isinstance(info, dict) else str(i) for i, (_, info) in enumerate(batch)],
            "score_before": scores[0],
            "candidate_scores": scores,
            "chosen": index,
            "chosen_by": "human" if decision is not None and decision.source == "human" else "auto",
            "human_feedback": any(r.get("kind") == "feedback" and r.get("step") == step and r.get("source") == "human"
                                  for r in gate.log.records),
            "changed": describe(pool[index]) if index else {},
            "candidates": [describe(c) if i else {} for i, c in enumerate(pool)],
            "seconds": round(time.time() - t0, 3),
        }
        history.append(row)
        if on_step:
            on_step(row)
    return {"history": history, "final": param_values(params), "stopped": stopped,
            "decisions": gate.log.summary(), "usage": ledger.summary()}


def weighted_scalarizer(weights: Dict[str, float], minimize: Sequence[str] = ()) -> Callable[[Dict[str, float]], float]:
    """``sum(w * metric)``, with metrics in ``minimize`` counted negatively."""
    low = set(minimize)

    def scalar(metrics: Dict[str, float]) -> float:
        return sum(float(w) * (-1.0 if k in low else 1.0) * float(metrics.get(k, 0.0)) for k, w in weights.items())

    return scalar


def run_session(
    bundle: Dict[str, Any],
    session: Dict[str, Any],
    *,
    gate: Optional[HumanGate] = None,
    optimizer_llm: Any = None,
    optimizer: Any = None,
    ledger: Optional[UsageLedger] = None,
    on_step: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Run :func:`optimize_with_human` on a task bundle from a session config.

    ``session`` is the dict written by the 'Optimisation setup' tab
    (``trace_bench.ui.setup_tab``): architecture, targets, objective, feedback
    template, human feedback and selection policies, steps, candidates, batch size.
    The default optimiser is OptoPrimeV2 on the selected targets.
    """
    from trace_bench.architectures import apply_architecture
    from trace_bench.feedback import FeedbackTemplateGuide
    from trace_bench.runner import _select_trainables

    bundle = apply_architecture(bundle, session.get("architecture") or (session.get("architectures") or [None])[0])
    model, guide = bundle["param"], bundle["guide"]
    names = {str(getattr(p, "name", "")).split(":", 1)[0] for p in model.parameters()}
    targets = [t for t in session.get("targets") or [] if t in names]  # native target names do not apply to others
    if targets:
        _select_trainables(model, include=targets)
    template = session.get("feedback_template") or "raw"
    if template != "raw":
        guide = FeedbackTemplateGuide(guide, template)
    if optimizer is None:
        from opto.optimizers import OptoPrimeV2

        objective = (bundle.get("optimizer_kwargs") or {}).get("objective")
        trainable = [p for p in model.parameters() if getattr(p, "trainable", False)]
        optimizer = OptoPrimeV2(trainable, llm=optimizer_llm, **({"objective": objective} if objective else {}))
    obj = session.get("objective") or {}
    scalarize = None
    if obj.get("mode", "scalar") != "scalar" and obj.get("weights"):
        scalarize = weighted_scalarizer(obj["weights"], obj.get("minimize") or ())
    hf, hs = dict(session.get("human_feedback") or {}), dict(session.get("human_selection") or {})
    fpolicy = FeedbackPolicy(mode=hf.pop("policy", "never"), **{k: hf[k] for k in ("k", "patience", "min_delta", "threshold") if k in hf})
    spolicy = SelectionPolicy(mode=hs.pop("policy", "never"), **{k: hs[k] for k in ("top_k", "margin") if k in hs})
    ds = bundle["train_dataset"]
    return optimize_with_human(
        model, guide, list(zip(ds["inputs"], ds["infos"])), optimizer,
        steps=int(session.get("steps", 4)), candidates=int(session.get("candidates", 3)),
        batch_size=int(session.get("batch_size", 2)), feedback_policy=fpolicy, selection_policy=spolicy,
        gate=gate, ledger=ledger, run_role=str(session.get("run_role", "model_run")), on_step=on_step,
        scalarize=scalarize,
    )
