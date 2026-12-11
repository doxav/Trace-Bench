"""Pair-scoped student UI. Only metered actions are exposed by this app."""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from graphlib import TopologicalSorter
from html import escape
from typing import Any

from trace_bench.architectures import applicable_architectures
from trace_bench.hitl import DecisionLog, FeedbackPolicy, HumanGate, SelectionPolicy
from trace_bench.hitl_loop import param_values
from trace_bench.student_lab import BATCHES, METHODS, TRACES, StudentLab
from trace_bench.ui.human_tab import gate_tab_builder
from trace_bench.usage import BudgetExceeded


@lru_cache(maxsize=64)
def _diagram(serialized: str) -> str:
    """Draw an accessible, layered SVG from the transmitted adjacency list."""

    graph = json.loads(serialized)
    if not graph:
        return "<p>Trace off · no graph sent.</p>"
    diagrams = []
    for source, nodes in graph.items():
        if source == "native":
            edges = [(key, key, value["parents"]) for key, value in nodes.items()]
        elif source == "otel":
            edges = [(v["id"], v["name"], list(v["inputs"].values())) for v in nodes]
        else:
            edges = [(v["id"], v["name"], [v["parent_id"]] if v["parent_id"] else []) for v in nodes]
        labels = {key: label for key, label, _ in edges}
        parents = {key: [p for p in dependencies if p in labels] for key, _, dependencies in edges}
        positions = {}
        counts = {}
        for node in TopologicalSorter(parents).static_order():
            depth = max((positions[p][0] for p in parents[node]), default=-1) + 1
            positions[node] = depth, counts.get(depth, 0)
            counts[depth] = counts.get(depth, 0) + 1
        width, height = 220 * len(counts), 48 * max(counts.values(), default=1)
        lines, boxes = [], []
        for key, (depth, index) in positions.items():
            x, y = 220 * depth, 48 * index
            for parent in parents[key]:
                px, py = positions[parent]
                lines.append(f'<path d="M{220*px+182},{48*py+19} L{x},{y+19}" stroke="#597794"/>')
            label = escape(labels[key])
            boxes.append(
                f'<g><title>{label}</title><rect x="{x}" y="{y+2}" width="182" height="34" '
                f'rx="4" fill="#e1eff8"/><text x="{x+6}" y="{y+24}" font-size="12" '
                f'fill="#102533">{escape(labels[key][:24])}</text></g>'
            )
        diagrams.append(
            f'<figure><figcaption>{escape(source)} · left to right</figcaption><div style="overflow:auto">'
            f'<svg role="img" aria-label="{escape(source)} graph" width="{width}" height="{height}">'
            + "".join(lines + boxes)
            + "</svg></div></figure>"
        )
    return "".join(diagrams)


def student_ui(lab: StudentLab) -> Any:
    """Build the assignment UI, with the same live budget above every tab."""
    import matplotlib

    # A standalone Gradio server must not initialize a GUI backend on a polling thread.
    if "matplotlib.pyplot" not in sys.modules:
        matplotlib.use("Agg")
    import gradio as gr

    gate = HumanGate(log=DecisionLog(lab.directory / "human_decisions.jsonl"))

    def balance() -> str:
        """Show the two quotas and the protected part of the RAG quota."""
        amounts = lab.balance()
        return "　·　".join(
            f"**{role.upper()}** {v['remaining']} / {v['total']} left ({v['used']} used)"
            for role, v in amounts.items()
        )

    def completed(task: str) -> list[dict]:
        """List eligible parents in chronological order."""
        return [
            r for r in lab.trials() if r["task"] == task and r["kind"] == "trial" and r["status"] == "complete"
        ]

    def parents(task: str) -> Any:
        """Select the highest validation score by default."""
        rows = completed(task)
        best = max(rows, key=lambda r: r["score"]) if rows else None
        return gr.Dropdown(
            choices=[(f"#{r['id']} {r['architecture']} · {r['score']:.3f}", r["id"]) for r in rows],
            value=best["id"] if best else None,
        )

    def arches(task: str, parent: int | None) -> Any:
        """Restore the parent architecture and offer compatible designs for a fork."""
        rows = completed(task)
        prior = next((r for r in rows if r["id"] == parent), None)
        current = prior["architecture"] if prior else "single_llm"
        choices = [current]
        if prior:
            verdicts = applicable_architectures(lab.bundle(task))
            choices = [k for k, v in verdicts.items() if v.ok and (k != "native" or not task.startswith("dea:"))]
        return gr.Dropdown(choices=choices, value=current)

    def targets(task: str, arch: str) -> Any:
        """Offer state actually available on the selected agent."""
        model = lab.bundle(task, arch)["param"]
        names = list(param_values([p for p in model.parameters() if p.trainable]))
        return gr.CheckboxGroup(choices=[*names, "memory"], value=names)

    def preview(task: str, arch: str, method: str, batch: int, candidates: int) -> str:
        """Explain headroom before the launch button is used."""
        try:
            maximum = lab.estimate(task, arch, method, batch, candidates)
        except ValueError as exc:
            return str(exc)
        funds = lab.balance()
        return "　·　".join(f"{r.upper()} ≤ {n} ({funds[r]['remaining']} left)" for r, n in maximum.items())

    def inspect_trials() -> tuple[list, list, str]:
        """Refresh ancestry and the exact optimizer-bound graph, including pending steps."""
        history = lab.trials()
        table = [
            [
                r["id"],
                r["parent"],
                r["task"],
                r["architecture"],
                r["hypothesis"],
                r.get("score"),
                r["status"],
                r.get("actual", {}),
            ]
            for r in history
        ]
        requests = [
            {
                "step": r["id"],
                "input_bytes": len(json.dumps(msg, ensure_ascii=False, separators=(",", ":")).encode()),
                "messages": [*msg[:-1], {**msg[-1], "content": json.loads(msg[-1]["content"])}],
            }
            for r in history
            for msg in lab.requests(r["id"])
        ]
        pictures = []
        for i, request in enumerate(requests, 1):
            observations = request["messages"][-1]["content"]["observations"]
            for sample in observations:
                pictures.append(
                    f"<details open><summary>Trial {request['step']} · request {i} · "
                    f"{escape(str(sample['case']))}</summary>{_diagram(json.dumps(sample['graph']))}</details>"
                )
        return table, requests, "".join(pictures)

    with gr.Blocks(
        title="Trace-Bench student workshop",
        css="#pair-budget {position:sticky;top:0;z-index:5;background:var(--background-fill-primary);padding:8px}",
    ) as app:
        banner = gr.Markdown(balance, elem_id="pair-budget")
        timer = gr.Timer(2)
        timer.tick(balance, outputs=banner, queue=False)
        with gr.Tab("Trial"):
            task = gr.Dropdown(list(lab.tasks), value="dea:demo", label="Task / dataset")
            parent = gr.Dropdown(label="Parent · best validation trial selected on load")
            arch = gr.Dropdown(["single_llm"], value="single_llm", label="Architecture")
            method = gr.Radio(METHODS[:-1], value="evaluate", label="Intervention")
            target = gr.CheckboxGroup(
                ["system_prompt", "memory"], value=["system_prompt"], label="Trainable state"
            )
            hypothesis = gr.Textbox(label="Hypothesis")
            with gr.Row():
                trace = gr.Dropdown(TRACES, value="off", label="Graph sent to optimizer")
                sampling = gr.Dropdown(BATCHES, value="sequential", label="Batch sampling")
                batch = gr.Number(1, minimum=1, precision=0, label="Batch length")
                candidates = gr.Number(1, minimum=1, precision=0, label="Proposals")
            with gr.Row():
                feedback = gr.Dropdown(
                    ["never", "every_step", "first_k", "on_stagnation", "low_score"],
                    value="never",
                    label="Request human feedback",
                )
                selection = gr.Dropdown(
                    ["never", "each_step", "close_scores", "final"],
                    value="never",
                    label="Human candidate selection",
                )
            with gr.Accordion("Human policy settings", open=False), gr.Row():
                k = gr.Number(1, precision=0, minimum=0, label="First k steps")
                patience = gr.Number(2, precision=0, minimum=1, label="Stagnation patience")
                delta = gr.Number(0, minimum=0, label="Minimum gain")
                threshold = gr.Number(0.5, label="Low-score threshold")
                shortlist = gr.Number(3, precision=0, minimum=1, label="Shortlist size")
                margin = gr.Number(0.02, minimum=0, label="Close-score margin")
            cost = gr.Markdown()
            start = gr.Button("Run one trial", variant="primary")
            status = gr.JSON(label="Trial result and per-case scores")
            with gr.Accordion("Final submission", open=False):
                confirm = gr.Checkbox(label="I freeze this parent and open the held-out test once for this pair.")
                finish = gr.Button("Evaluate frozen candidate and baseline")

            def submit(t: str, a: str, **settings: Any) -> dict:
                """Surface actionable validation and budget messages in the UI."""
                try:
                    return lab.run(t, a, **settings)
                except (BudgetExceeded, ValueError) as exc:
                    raise gr.Error(str(exc)) from exc

            def launch(
                t: str,
                a: str,
                p: int | None,
                m: str,
                h: str,
                tg: list[str],
                tr: str,
                b: int,
                sampling_mode: str,
                c: int,
                f: str,
                s: str,
                first_k: int,
                patience_steps: int,
                min_delta: float,
                low_score: float,
                top_k: int,
                close_margin: float,
            ) -> dict:
                """Submit the displayed intervention with its chosen parent and reviewer."""
                return submit(
                    t,
                    a,
                    parent=p,
                    method=m,
                    hypothesis=h,
                    targets=tg,
                    trace=tr,
                    batch=b,
                    sampling=sampling_mode,
                    candidates=c,
                    feedback=FeedbackPolicy(f, first_k, patience_steps, min_delta, low_score),
                    selection=SelectionPolicy(s, top_k, close_margin),
                    gate=gate,
                )

            def freeze(t: str, p: int, confirmed: bool) -> dict:
                """Freeze the saved parent without applying pending UI edits."""
                if not confirmed:
                    raise gr.Error("Confirm the final submission first.")
                prior = next((r for r in completed(t) if r["id"] == p), None)
                if not prior:
                    raise gr.Error("Select a completed trial.")
                return submit(t, prior["architecture"], parent=p, freeze=True)

            def methods(source: str, current: str) -> Any:
                """Offer only methods that can consume the selected trace."""
                choices = METHODS if source == "native" else METHODS[:-1]
                return gr.Radio(choices=choices, value=current if current in choices else "feedback search")

            trace.input(methods, [trace, method], method)
            inputs = [task, arch, method, batch, candidates]
            for comp in inputs:
                comp.change(preview, inputs, cost)
            app.load(preview, inputs, cost)

            def last_task() -> str:
                """Reconnect to the latest assignment dataset, including instructor-seeded workspaces."""
                rows = lab.trials()
                return rows[-1]["task"] if rows else "dea:demo"

            app.load(last_task, outputs=task).then(parents, task, parent).then(arches, [task, parent], arch).then(
                targets, [task, arch], target
            )
            task.input(parents, task, parent).then(arches, [task, parent], arch).then(
                targets, [task, arch], target
            )
            parent.input(arches, [task, parent], arch).then(targets, [task, arch], target)
            arch.input(targets, [task, arch], target)
            start.click(
                launch,
                [
                    task,
                    arch,
                    parent,
                    method,
                    hypothesis,
                    target,
                    trace,
                    batch,
                    sampling,
                    candidates,
                    feedback,
                    selection,
                    k,
                    patience,
                    delta,
                    threshold,
                    shortlist,
                    margin,
                ],
                status,
            ).success(parents, task, parent).then(arches, [task, parent], arch).then(targets, [task, arch], target)
            finish.click(freeze, [task, parent, confirm], status)
        with gr.Tab("Human review"):
            gate_tab_builder(gate)(gr, None)
        with gr.Tab("Trial history and optimizer graphs"):
            table = gr.Dataframe(
                headers=["Trial", "Parent", "Task", "Agent", "Hypothesis", "Score", "Status", "Calls"],
                interactive=False,
            )
            graphs = gr.JSON(label="Optimizer requests per step (adjacency lists, feedback and serialized length)")
            diagrams = gr.HTML(label="Graphs transmitted to the optimizer")
            timer.tick(inspect_trials, outputs=[table, graphs, diagrams], queue=False)
            export = gr.File(label="Assignment results")
            gr.Button("Export results.json").click(lab.export, outputs=export)
    return app
