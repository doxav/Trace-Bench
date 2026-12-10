"""ExternalRunWriter writes the same layout as BenchRunner, readable by the UI."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import pytest

from trace_bench.config import RunConfig
from trace_bench.external_run import ExternalRunWriter, atomic_write_text
from trace_bench.results import RESULT_COLUMNS
from trace_bench.runner import BenchRunner
from trace_bench.ui.discovery import discover_runs, load_job_details, load_run_summary

REPO_ROOT = Path(__file__).resolve().parents[2]


def _rel_files(root: Path) -> set:
    out = set()
    for p in root.rglob("*"):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            parts = rel.split("/")
            if parts[0] == "jobs":  # normalise job ids
                parts[1] = "<job>"
            out.add("/".join(parts))
    return out


@pytest.fixture(scope="module")
def stub_run(tmp_path_factory):
    os.chdir(REPO_ROOT)
    runs = tmp_path_factory.mktemp("runs")
    cfg = RunConfig.from_dict({
        "runs_dir": str(runs), "mode": "stub", "seeds": [1],
        "tasks": [{"id": "internal:numeric_param"}],
        "trainers": [{"id": "PrioritySearch", "params_variants": [{"ps_steps": 1, "ps_batches": 1}]}],
    })
    summary = BenchRunner(cfg).run()
    return Path(cfg.runs_dir) / summary.run_id


def test_layout_matches_benchrunner(stub_run, tmp_path):
    with ExternalRunWriter(tmp_path, run_id="ext1", label="test") as run:
        run.add_job(task_id="internal:numeric_param", trainer_id="Human+OptoPrime", seed=1,
                    score_val_initial=0.2, score_val_final=0.6, score_test=0.5,
                    initial_state={"x": 1}, final_state={"x": 2})
    produced = _rel_files(tmp_path / "ext1")
    reference = _rel_files(stub_run)
    # Every file BenchRunner writes is written too (tb/ event files excepted).
    missing = {f for f in reference - produced if "/tb/" not in f}
    assert not missing, missing
    with (tmp_path / "ext1" / "results.csv").open(encoding="utf-8") as f:
        header = next(csv.reader(f))
    with (stub_run / "results.csv").open(encoding="utf-8") as f:
        ref_header = next(csv.reader(f))
    assert header == ref_header == RESULT_COLUMNS


def test_ui_reads_external_run(tmp_path):
    w = ExternalRunWriter(tmp_path, run_id="ext2")
    jid_ok = w.add_job(task_id="hf:hotpot_qa", trainer_id="GEPA", seed=0,
                       score_val_initial=0.3, score_val_final=0.4, score_test=0.35,
                       initial_state={"p": "a"}, final_state={"p": "b"},
                       history=[{"score": 0.33, "state": {"p": "a1"}, "source": "human"}],
                       extra={"decision_log": "decisions.jsonl"})
    w.add_job(task_id="hf:hotpot_qa", trainer_id="GEPA", seed=1, status="failed", feedback="budget")
    w.finalize()
    recs = discover_runs(tmp_path)
    assert [r.run_id for r in recs] == ["ext2"]
    assert recs[0].counts == {"ok": 1, "failed": 1, "skipped": 0}
    s = load_run_summary(recs[0].run_dir)
    assert len(s["results_rows"]) == 2
    assert s["leaderboard_rows"][0]["job_id"] == jid_ok  # failed job excluded
    d = load_job_details(recs[0].run_dir, jid_ok)
    assert d["best_state"] == {"p": "b"}
    kinds = [json.loads(l)["kind"] for l in d["state_history_tail"].splitlines()]
    assert kinds == ["initial", "step", "final", "best"]
    assert d["job_meta"]["extra"]["decision_log"] == "decisions.jsonl"


def test_best_state_follows_best_score(tmp_path):
    w = ExternalRunWriter(tmp_path, run_id="ext3")
    jid = w.add_job(task_id="t", trainer_id="x", score_val_initial=0.9, score_val_final=0.1,
                    initial_state={"v": "init"}, final_state={"v": "final"})
    row = json.loads((tmp_path / "ext3" / "jobs" / jid / "results.json").read_text())
    assert row["score_val"] == 0.9
    best = json.loads((tmp_path / "ext3" / "jobs" / jid / "artifacts" / "best_state.json").read_text())
    assert best == {"v": "init"}


@pytest.mark.parametrize("bad", [dict(task_id="", trainer_id="x"), dict(task_id="t", trainer_id=""),
                                 dict(task_id="t", trainer_id="x", status="weird")])
def test_rejects_bad_jobs(tmp_path, bad):
    w = ExternalRunWriter(tmp_path, run_id="bad")
    with pytest.raises(ValueError):
        w.add_job(**bad)


@pytest.mark.parametrize("rid", ["../escape", "a/b", "", ".."])
def test_rejects_unsafe_run_id(tmp_path, rid):
    with pytest.raises(ValueError):
        ExternalRunWriter(tmp_path, run_id=rid or "..")


def test_duplicate_job_and_after_finalize(tmp_path):
    w = ExternalRunWriter(tmp_path, run_id="dup")
    w.add_job(task_id="t", trainer_id="x", job_id="j1")
    with pytest.raises(ValueError):
        w.add_job(task_id="t", trainer_id="x", job_id="j1")
    w.finalize()
    with pytest.raises(RuntimeError):
        w.add_job(task_id="t", trainer_id="x")


def test_non_json_values_are_sanitised(tmp_path):
    class Obj:
        def __repr__(self):
            return "<Obj>"

    w = ExternalRunWriter(tmp_path, run_id="san")
    jid = w.add_job(task_id="t", trainer_id="x", initial_state={"o": Obj(), "s": {1, 2}},
                    params={"llm": Obj()}, score_val_initial=float("nan"))
    json.loads((tmp_path / "san" / "jobs" / jid / "artifacts" / "initial_state.json").read_text())
    json.loads((tmp_path / "san" / "summary.json").read_text())


def test_atomic_write_leaves_no_temp_on_error(tmp_path, monkeypatch):
    target = tmp_path / "f.json"
    atomic_write_text(target, "old")

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        atomic_write_text(target, "new")
    assert target.read_text() == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["f.json"]
