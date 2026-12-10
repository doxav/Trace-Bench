"""Compare tab helpers on real runs (BenchRunner stub runs and an external run)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from trace_bench.config import RunConfig
from trace_bench.external_run import ExternalRunWriter
from trace_bench.runner import BenchRunner
from trace_bench.ui.compare import load_job_rows, numeric_columns, paired_jobs, pareto_rows, warning_rows

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def mo_run(tmp_path_factory):
    os.chdir(REPO_ROOT)
    runs = tmp_path_factory.mktemp("runs")
    cfg = RunConfig.from_dict({
        "runs_dir": str(runs), "mode": "stub", "seeds": [1, 2],
        "tasks": [{"id": "internal:multiobjective_convex", "eval_kwargs": {"objective_mode": "pareto"}},
                  {"id": "internal:numeric_param"}],
        "trainers": [{"id": "NoOpTrainer"}, {"id": "GEPA-Beam", "params_variants": [{"gepa_iters": 1}]}],
    })
    s = BenchRunner(cfg).run()
    return runs / s.run_id


def test_rows_metrics_and_columns(mo_run):
    rows = load_job_rows(mo_run)
    assert len(rows) == 8
    cols = numeric_columns(rows)
    assert "score_val" in cols and "metric:base_loss" in cols and "metric:reg_loss" in cols
    assert {r["selection"] for r in rows if r["task_id"] == "internal:multiobjective_convex" and r["status"] == "ok"} \
        == {"objective_config:pareto"}


def test_pareto_rows_on_metrics(mo_run):
    rows = [r for r in load_job_rows(mo_run) if r["task_id"] == "internal:multiobjective_convex"]
    pr = pareto_rows(rows, ["metric:base_loss", "metric:reg_loss"], minimize=["metric:base_loss", "metric:reg_loss"])
    assert pr and pr[0]["on_front"] is True
    assert all(not r["on_front"] for r in pr[[r["on_front"] for r in pr].count(True):])


def test_paired_and_refusals(mo_run):
    rows = load_job_rows(mo_run)
    num = [r["job_id"] for r in rows if r["task_id"] == "internal:numeric_param"]
    conv = [r["job_id"] for r in rows if r["task_id"] == "internal:multiobjective_convex"]
    res = paired_jobs(mo_run, num[0], num[1], "val_final")
    assert res["n"] == 1 and res["task_id"] == "internal:numeric_param"
    assert "different tasks" in paired_jobs(mo_run, num[0], conv[0])["error"]
    assert "no per-example" in paired_jobs(mo_run, num[0], num[1], "test")["error"]


def test_warning_rows_show_gepa_fallback(mo_run):
    try:
        import opto.features.gepa.gepa_algorithms  # noqa: F401
        pytest.skip("opto.features.gepa installed: no fallback to report")
    except Exception:
        pass
    w = warning_rows(mo_run)
    assert {x["check"] for x in w} == {"trainer_fallback"}
    assert all(x["trainer_id"] == "GEPA-Beam" for x in w)


def test_external_run_is_comparable(tmp_path):
    w = ExternalRunWriter(tmp_path, run_id="ext")
    ev = lambda a, b: {"val_initial": {"per_example": a}, "val_final": {"per_example": b}}  # noqa: E731
    j1 = w.add_job(task_id="t", trainer_id="auto", score_val_initial=0.5, score_val_final=0.6,
                   evaluation=ev([0, 1, 0, 1], [1, 1, 0, 1]))
    j2 = w.add_job(task_id="t", trainer_id="human", score_val_initial=0.5, score_val_final=0.75,
                   evaluation=ev([0, 1, 0, 1], [1, 1, 1, 1]))
    w.finalize()
    res = paired_jobs(tmp_path / "ext", j1, j2)
    assert res["wins"] == 1 and res["losses"] == 0 and res["ties"] == 3


def test_tab_builds(tmp_path):
    pytest.importorskip("gradio")
    from trace_bench.ui import build_ui

    demo = build_ui(str(tmp_path))
    assert demo is not None
