"""An 'Optimisation setup' tab: what to optimise, how to score it, when a human steps in.

The tab writes one *session config* (a plain dict), usable two ways:

* ``on_start(session)``: a callback from the process that owns the agent
  (e.g. a notebook) starts a live session; the 'Human review' tab
  (``trace_bench.ui.human_tab``) then answers its feedback and selection
  requests;
* :func:`bench_config`: the same choices as a BenchRunner config, with an
  automatic variant and, given a recorded decision log, a variant that
  replays the human's answers, so both run over the same seeds and trainers.

Usage::

    from trace_bench.ui import register_ui_tab, launch_ui
    from trace_bench.ui.setup_tab import setup_tab_builder
    register_ui_tab("Optimisation setup", setup_tab_builder("internal:my_task", on_start=start))
    launch_ui("runs")

Pure helpers (``task_parameters``, ``bench_config``, ``preview_feedback``)
are tested without Gradio.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional, Sequence

from trace_bench.feedback import PRESET_TEMPLATES, render_feedback
from trace_bench.hitl import _FEEDBACK_MODES, _SELECTION_MODES

__all__ = ["task_parameters", "default_session", "bench_config", "preview_feedback", "setup_tab_builder"]


def task_parameters(param: Any) -> List[Dict[str, Any]]:
    """Trainable parameters of a model or node: name (without counter), type, description, value preview."""
    if hasattr(param, "parameters") and callable(param.parameters):
        nodes = list(param.parameters())
    else:
        nodes = [param]
    out = []
    for p in nodes:
        if not getattr(p, "trainable", False):
            continue
        name = str(getattr(p, "name", "") or "").split(":", 1)[0]
        data = getattr(p, "data", None)
        kind = "code" if callable(data) or "def " in str(data)[:200] else type(data).__name__
        out.append({"name": name, "type": kind, "description": str(getattr(p, "description", "") or ""),
                    "value": str(data)[:160]})
    return out


def default_session(task_id: str, parameters: Sequence[Dict[str, Any]], metrics: Sequence[str] = ()) -> Dict[str, Any]:
    return {
        "task": task_id,
        "eval_kwargs": {},
        "targets": [p["name"] for p in parameters],
        "objective": {"mode": "scalar", "weights": {m: 1.0 for m in metrics}, "minimize": []},
        "feedback_template": "raw",
        "human_feedback": {"policy": "never", "k": 1, "patience": 2, "threshold": 0.5},
        "human_selection": {"policy": "never", "top_k": 3, "margin": 0.02},
        "candidates": 3,
        "batch_size": 2,
        "steps": 4,
        "trainers": ["PrioritySearch"],
        "seeds": [1, 2, 3],
        "mode": "stub",
        "architectures": ["native"],
        "available_targets": [p["name"] for p in parameters],
    }


def preview_feedback(template: str, sample: Optional[Dict[str, Any]]) -> str:
    """Render ``template`` on a sample ``{task, response, info, score, feedback}``."""
    if not sample:
        return "(no sample available)"
    template = PRESET_TEMPLATES.get(template, template)
    info = sample.get("info") or {}
    fields = {**(info if isinstance(info, dict) else {}), **sample}
    fields.setdefault("reference", info.get("answer", info.get("reference", "")) if isinstance(info, dict) else "")
    return render_feedback(template, max_field_chars=600, **fields)


def bench_config(session: Dict[str, Any], replay: Optional[str] = None, match: Optional[str] = None,
                 runs_dir: str = "runs") -> Dict[str, Any]:
    """BenchRunner config for a session: an automatic variant, plus a replayed-human variant if ``replay``."""
    obj = session.get("objective") or {}
    eval_kwargs = dict(session.get("eval_kwargs") or {})
    if obj.get("mode", "scalar") != "scalar":
        eval_kwargs.update({"objective_mode": obj["mode"], "objective_weights": obj.get("weights") or {},
                            "objective_minimize": list(obj.get("minimize") or [])})
    architectures = list(session.get("architectures") or ["native"])
    targets = list(session.get("targets") or [])
    base: Dict[str, Any] = {}
    if architectures == ["native"]:
        base["trainable_params"] = targets
    elif set(targets) != set(session.get("available_targets") or targets):
        raise ValueError("a target selection names the native agent's parameters: benchmark other "
                         "architectures with every target selected")
    template = session.get("feedback_template")
    if template and template != "raw":
        base["feedback_template"] = template
    variants = [dict(base)]
    hf = session.get("human_feedback") or {}
    if replay and hf.get("policy", "never") != "never":
        variants.append({**base, "human_feedback": {**hf, "replay": replay, **({"match": match} if match else {})}})
    trainer_params = dict(session.get("trainer_params") or {})
    return {
        "runs_dir": runs_dir,
        "mode": session.get("mode", "stub"),
        "seeds": list(session.get("seeds") or [1]),
        "tasks": [{"id": session["task"], "eval_kwargs": eval_kwargs if a == "native" else {**eval_kwargs, "architecture": a}}
                  for a in architectures],
        "trainers": [{"id": t, "params_variants": [{**trainer_params.get(t, {}), **v} for v in variants]}
                     for t in session.get("trainers") or []],
    }


def setup_tab_builder(
    task_id: str,
    param: Any = None,
    *,
    metrics: Sequence[str] = (),
    trainers: Sequence[str] = ("PrioritySearch", "OptimizeAnythingTrainer", "NoOpTrainer"),
    sample: Optional[Dict[str, Any]] = None,
    on_start: Optional[Callable[[Dict[str, Any]], str]] = None,
    replay: Optional[str] = None,
    session: Optional[Dict[str, Any]] = None,
    architectures: Optional[Dict[str, Any]] = None,
) -> Callable[[Any, Any], None]:
    """Return a ``register_ui_tab`` builder. ``param`` lists the targets (default: load ``task_id``).

    ``architectures``: ``trace_bench.architectures.applicable_architectures(bundle)``; the
    applicable ones are offered (native only when omitted), the others listed with their reason.
    """
    if param is None:
        from trace_bench.registry import load_task_bundle
        from trace_bench.ui.app import _default_tasks_root

        param = load_task_bundle(task_id, _default_tasks_root())["param"]
    params = task_parameters(param)
    state = dict(session or default_session(task_id, params, metrics))
    state.setdefault("architectures", ["native"])
    verdicts = dict(architectures or {})
    arch_choices = ["native"] + [n for n, v in verdicts.items() if n != "native" and v.ok]
    arch_notes = "\n".join(f"- `{n}`: {v.reason}" for n, v in verdicts.items() if not v.ok)

    def build(gr: Any, ctx: Any) -> None:
        gr.Markdown(f"**Task** `{task_id}`. Choose what the optimiser may change, how a result is scored, "
                    "what feedback it reads, and when a human gives feedback or picks a candidate.")
        with gr.Row():
            with gr.Column():
                targets = gr.CheckboxGroup(
                    choices=[(f"{p['name']} ({p['type']})", p["name"]) for p in params],
                    value=state["targets"], label="1. Targets (trainable parameters)")
                gr.Markdown("\n".join(["| target | type | what it is |", "|---|---|---|"] + [
                    f"| `{p['name']}` | {p['type']} | {(p['description'] or p['value']).replace('|', '/')} |" for p in params]))
                mode = gr.Radio(["scalar", "weighted", "pareto"], value=state["objective"]["mode"],
                                label="2. Scoring: selection over metrics")
                weights = gr.Code(json.dumps(state["objective"]["weights"], indent=1), language="json",
                                  label="Metric weights (weighted / pareto tie-break)")
                minimize = gr.CheckboxGroup(list(metrics), value=state["objective"]["minimize"],
                                            label="Metrics to minimise")
            with gr.Column():
                preset = gr.Dropdown(list(PRESET_TEMPLATES), value="raw", label="3. Feedback template preset")
                template = gr.Textbox(PRESET_TEMPLATES.get(state["feedback_template"], state["feedback_template"]),
                                      lines=3, label="Feedback template (fields: {feedback} {score} {task} {response} ...)")
                preview = gr.Textbox(preview_feedback(state["feedback_template"], sample), lines=6,
                                     label="Feedback the optimiser will read (sample)")
                fb_mode = gr.Radio(list(_FEEDBACK_MODES), value=state["human_feedback"]["policy"],
                                   label="4. When a human gives feedback")
                fb_k = gr.Number(state["human_feedback"]["k"], precision=0, label="k (first_k steps)")
                sel_mode = gr.Radio(list(_SELECTION_MODES), value=state["human_selection"]["policy"],
                                    label="5. When a human picks among candidates")
                with gr.Row():
                    sel_top = gr.Number(state["human_selection"]["top_k"], precision=0, label="shortlist size")
                    sel_margin = gr.Number(state["human_selection"]["margin"], label="close-score margin")
        with gr.Row():
            arch_box = gr.CheckboxGroup(arch_choices, value=[a for a in state["architectures"] if a in arch_choices],
                                        label="Architectures (applicable)")
            if arch_notes:
                gr.Markdown("Not applicable here:\n" + arch_notes)
        with gr.Row():
            trainer_box = gr.CheckboxGroup(list(trainers), value=[t for t in state["trainers"] if t in trainers],
                                           label="Benchmark trainers")
            seeds = gr.Textbox(",".join(map(str, state["seeds"])), label="Seeds")
            steps = gr.Number(state["steps"], precision=0, label="Steps")
            cands = gr.Number(state["candidates"], precision=0, label="Candidates per step")
        with gr.Row():
            start = gr.Button("Start session", variant="primary", interactive=on_start is not None)
            export = gr.Button("Show benchmark config")
        status = gr.Markdown()
        with gr.Accordion("Session config (JSON)", open=False):
            session_json = gr.JSON(value=state, label="Session config")
        yaml_box = gr.Code(language="yaml", label="Benchmark config (BenchRunner)")

        inputs = [targets, mode, weights, minimize, template, fb_mode, fb_k, sel_mode, sel_top, sel_margin,
                  trainer_box, seeds, steps, cands, arch_box]

        def collect(tg, md, w, mn, tpl, fm, fk, sm, st, smg, tr, sd, stp, cd, ar):
            try:
                w = json.loads(w or "{}")
            except ValueError:
                w = {}
            state.update({
                "targets": list(tg or []), "feedback_template": tpl or "raw",
                "objective": {"mode": md, "weights": w, "minimize": list(mn or [])},
                "human_feedback": {**state["human_feedback"], "policy": fm, "k": int(fk or 0)},
                "human_selection": {"policy": sm, "top_k": int(st or 1), "margin": float(smg or 0)},
                "trainers": list(tr or []), "steps": int(stp or 1), "candidates": int(cd or 1),
                "architectures": list(ar or []) or ["native"],
                "seeds": [int(x) for x in str(sd).replace(" ", "").split(",") if x.strip().lstrip("-").isdigit()],
            })
            return dict(state)

        preset.change(lambda p: PRESET_TEMPLATES.get(p, p), inputs=[preset], outputs=[template])
        template.change(lambda t: preview_feedback(t, sample), inputs=[template], outputs=[preview])
        for comp in inputs:
            comp.change(collect, inputs=inputs, outputs=[session_json])

        def _export(*vals):
            import yaml

            class _Plain(yaml.SafeDumper):  # no &id001 anchors in the shown config
                def ignore_aliases(self, data: Any) -> bool:
                    return True

            s = collect(*vals)
            cfg = bench_config(s, replay=replay, runs_dir=getattr(ctx, "runs_dir", None) or "runs")
            return s, yaml.dump(cfg, Dumper=_Plain, sort_keys=False, width=100)

        export.click(_export, inputs=inputs, outputs=[session_json, yaml_box])

        def _start(*vals):
            s = collect(*vals)
            if not s["targets"]:
                return "Select at least one target."
            return on_start(dict(s)) if on_start else "No session runner attached."

        start.click(_start, inputs=inputs, outputs=[status])

    return build
