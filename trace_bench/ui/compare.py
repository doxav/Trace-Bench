"""'Compare' tab: spread over seeds, Pareto front, paired job comparison, warnings.

The functions here are pure (files in, rows out) so they are tested without
Gradio; :func:`build_compare_tab` only wires them to widgets.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from trace_bench.results import aggregate_results, pareto_front
from trace_bench.ui.discovery import _read_csv, _read_json

__all__ = [
    "load_job_rows",
    "numeric_columns",
    "pareto_rows",
    "paired_jobs",
    "warning_rows",
    "build_compare_tab",
]

_BASE_NUMERIC = ("score_val", "score_test", "score_val_initial", "score_val_final",
                 "time_seconds", "total_tokens", "prompt_tokens", "completion_tokens")


def _num(v: Any) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f and abs(f) != float("inf") else None


def load_job_rows(run_dir: str | Path) -> List[Dict[str, Any]]:
    """results.csv rows joined with per-job metrics (``metric:<name>``) and warnings."""
    run = Path(run_dir)
    rows = _read_csv(run / "results.csv")
    out = []
    for r in rows:
        row = dict(r)
        meta = _read_json(run / "jobs" / str(r.get("job_id")) / "job_meta.json")
        for name, v in ((meta.get("metrics_val_final") or {}) or {}).items():
            row[f"metric:{name}"] = v
        row["warnings"] = len(meta.get("warnings") or [])
        sel = meta.get("selection") or {}
        row["selection"] = sel.get("rule", "")
        if "params" in meta:
            from trace_bench.results import variant_label

            row["variant"] = variant_label(meta.get("params"), meta.get("eval_kwargs"))
        out.append(row)
    return out


def numeric_columns(rows: Sequence[Dict[str, Any]]) -> List[str]:
    cols = [c for c in _BASE_NUMERIC if any(_num(r.get(c)) is not None for r in rows)]
    extra = sorted({k for r in rows for k in r if k.startswith("metric:") and _num(r.get(k)) is not None})
    return cols + extra


def pareto_rows(
    rows: Sequence[Dict[str, Any]],
    metrics: Sequence[str],
    minimize: Sequence[str] = (),
    only_ok: bool = True,
) -> List[Dict[str, Any]]:
    """Rows annotated with ``on_front``; front first, then by the first metric."""
    pool = [r for r in rows if not only_ok or str(r.get("status")) == "ok"]
    front = set(pareto_front(list(pool), list(metrics), set(minimize)))
    out = []
    for i, r in enumerate(pool):
        rec = {k: r.get(k) for k in ("job_id", "task_id", "trainer_id", "seed", "status")}
        rec.update({m: r.get(m) for m in metrics})
        rec["on_front"] = i in front
        out.append(rec)
    first, lower_better = metrics[0], metrics[0] in set(minimize)

    def _key(d: Dict[str, Any]) -> Tuple[bool, float]:
        v = _num(d.get(first))
        if v is None:
            return (not d["on_front"], float("inf"))
        return (not d["on_front"], v if lower_better else -v)

    out.sort(key=_key)
    return out


def _per_example(run: Path, job_id: str, split: str) -> Optional[List[float]]:
    ev = _read_json(run / "jobs" / job_id / "artifacts" / "evaluation.json")
    part = ev.get(split) or {}
    pe = part.get("per_example")
    return pe if isinstance(pe, list) else None


def paired_jobs(run_dir: str | Path, job_a: str, job_b: str, split: str = "val_final") -> Dict[str, Any]:
    """Paired per-example comparison of two jobs (B - A) on the same split.

    ``split`` is ``val_initial``, ``val_final`` or ``test``. Refuses jobs of
    different tasks or with a different number of examples.
    """
    from trace_bench.stats import paired_comparison

    run = Path(run_dir)
    meta_a = _read_json(run / "jobs" / job_a / "job_meta.json")
    meta_b = _read_json(run / "jobs" / job_b / "job_meta.json")
    if meta_a.get("task_id") != meta_b.get("task_id"):
        return {"error": f"different tasks: {meta_a.get('task_id')} vs {meta_b.get('task_id')}"}
    a, b = _per_example(run, job_a, split), _per_example(run, job_b, split)
    if a is None or b is None:
        return {"error": f"no per-example scores for split {split!r} (run predates evaluation.json?)"}
    if len(a) != len(b):
        return {"error": f"different example counts: {len(a)} vs {len(b)}"}
    res = paired_comparison(a, b)
    res.update({"job_a": job_a, "job_b": job_b, "split": split, "task_id": meta_a.get("task_id")})
    return res


def warning_rows(run_dir: str | Path) -> List[Dict[str, Any]]:
    run = Path(run_dir)
    out = []
    jobs = run / "jobs"
    if not jobs.exists():
        return out
    for job in sorted(p for p in jobs.iterdir() if p.is_dir()):
        meta = _read_json(job / "job_meta.json")
        for w in meta.get("warnings") or []:
            detail = {k: v for k, v in w.items() if k != "check"}
            out.append({"job_id": job.name, "task_id": meta.get("task_id"), "trainer_id": meta.get("trainer_id"),
                        "check": w.get("check"), "detail": json.dumps(detail, sort_keys=True, default=str)[:300]})
    return out


def _table(rows: List[Dict[str, Any]], columns: Optional[List[str]] = None) -> Tuple[List[str], List[List[Any]]]:
    cols = columns or (list(rows[0].keys()) if rows else [])
    return cols, [[r.get(c) for c in cols] for r in rows]


def build_compare_tab(gr: Any, ctx: Any) -> None:
    """Gradio widgets for the Compare tab (called inside ``with gr.Tab(...)``)."""
    from trace_bench.ui.discovery import discover_runs

    gr.Markdown(
        "Spread over seeds (ok jobs only), Pareto front over any two or more numeric columns, "
        "paired per-example comparison of two jobs, and the warnings recorded per job."
    )
    runs_dir = gr.Textbox(value=ctx.runs_dir, label="runs_dir")
    run_sel = gr.Dropdown(choices=[(r.label or r.run_id, str(r.run_dir)) for r in discover_runs(ctx.runs_dir)],
                          label="Run")
    refresh = gr.Button("Refresh runs")
    agg = gr.Dataframe(label="Spread over seeds (aggregate)", interactive=False)
    with gr.Row():
        metrics = gr.Dropdown(choices=[], multiselect=True, label="Pareto metrics (2+)")
        minimize = gr.Dropdown(choices=[], multiselect=True, label="Lower is better")
    pareto_btn = gr.Button("Compute Pareto front")
    pareto = gr.Dataframe(label="Pareto front (on_front first)", interactive=False)
    with gr.Row():
        job_a = gr.Dropdown(choices=[], label="Job A (baseline)")
        job_b = gr.Dropdown(choices=[], label="Job B")
        split = gr.Dropdown(choices=["val_final", "val_initial", "test"], value="val_final", label="Split")
    paired_btn = gr.Button("Paired comparison (B - A)")
    paired = gr.JSON(label="Paired comparison")
    warns = gr.Dataframe(label="Warnings (split overlap, candidate checks, trainer fallback)", interactive=False)

    def _refresh(rd):
        return gr.Dropdown(choices=[(r.label or r.run_id, str(r.run_dir)) for r in discover_runs(rd)])

    def _load(run_dir):
        if not run_dir:
            return None, gr.Dropdown(choices=[]), gr.Dropdown(choices=[]), gr.Dropdown(choices=[]), gr.Dropdown(choices=[]), None
        rows = load_job_rows(run_dir)
        cols, data = _table(aggregate_results(rows))
        num = numeric_columns(rows)
        ids = [str(r.get("job_id")) for r in rows]
        wc, wd = _table(warning_rows(run_dir))
        default = [c for c in ("score_val", "total_tokens") if c in num]
        return ({"headers": cols, "data": data},
                gr.Dropdown(choices=num, value=default, multiselect=True),
                gr.Dropdown(choices=num, value=[c for c in default if c != "score_val"], multiselect=True),
                gr.Dropdown(choices=ids, value=ids[0] if ids else None),
                gr.Dropdown(choices=ids, value=ids[1] if len(ids) > 1 else None),
                {"headers": wc, "data": wd} if wc else None)

    def _pareto(run_dir, ms, mins):
        if not run_dir or not ms or len(ms) < 2:
            return None
        rows = pareto_rows(load_job_rows(run_dir), ms, mins or [])
        cols, data = _table(rows)
        return {"headers": cols, "data": data}

    refresh.click(_refresh, inputs=[runs_dir], outputs=[run_sel])
    run_sel.change(_load, inputs=[run_sel], outputs=[agg, metrics, minimize, job_a, job_b, warns])
    pareto_btn.click(_pareto, inputs=[run_sel, metrics, minimize], outputs=[pareto])
    paired_btn.click(lambda rd, a, b, s: paired_jobs(rd, a, b, s) if rd and a and b else {},
                     inputs=[run_sel, job_a, job_b, split], outputs=[paired])
