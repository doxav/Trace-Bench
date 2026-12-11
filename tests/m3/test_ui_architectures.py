"""The UI detects which generic architectures apply to the selected tasks and proposes only those."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from trace_bench.architectures import Applicability, applicability_markdown, expand_task_entries, task_applicability

REPO_ROOT = Path(__file__).resolve().parents[2]
OK = Applicability(True, "", "inferred")


def _no(reason):
    return Applicability(False, reason, "")


TABLE = {
    "hf:gsm8k": {"native": Applicability(True, "", "native"), "single_llm": OK, "harness": OK, "langgraph3": OK},
    "llm4ad:x": {"native": Applicability(True, "", "native"), "single_llm": _no("the trainable parameter is the solution"),
                 "harness": _no("the trainable parameter is the solution"),
                 "langgraph3": _no("the trainable parameter is the solution")},
}


def test_expand_task_entries_keeps_only_applicable_cells():
    entries, skipped = expand_task_entries(["hf:gsm8k", "llm4ad:x"], ["native", "harness"], TABLE.get)
    assert entries == [{"id": "hf:gsm8k"}, {"id": "hf:gsm8k", "eval_kwargs": {"architecture": "harness"}},
                       {"id": "llm4ad:x"}]
    assert skipped == [("llm4ad:x", "harness", "the trainable parameter is the solution")]
    assert expand_task_entries(["hf:gsm8k"], [], TABLE.get)[0] == [{"id": "hf:gsm8k"}]  # nothing chosen: native


def test_expand_keeps_task_eval_kwargs():
    entries, _ = expand_task_entries([{"id": "hf:gsm8k", "eval_kwargs": {"num_train": 3}}], ["single_llm"], TABLE.get)
    assert entries == [{"id": "hf:gsm8k", "eval_kwargs": {"num_train": 3, "architecture": "single_llm"}}]


def test_applicability_markdown_shows_reasons():
    md = applicability_markdown({"hf:gsm8k": TABLE["hf:gsm8k"], "llm4ad:x": TABLE["llm4ad:x"]})
    lines = md.splitlines()
    assert lines[0].startswith("| task | native | single_llm | harness | langgraph3")
    assert "| hf:gsm8k | ✓ | ✓ (inferred) |" in md and "the trainable parameter is the solution" in md


def test_task_applicability_loads_once_and_reports_load_errors():
    os.chdir(REPO_ROOT)
    first = task_applicability("internal:numeric_param", "LLM4AD/benchmark_tasks")
    assert first["native"].ok and not first["harness"].ok and "LLM" in first["harness"].reason
    assert task_applicability("internal:numeric_param", "LLM4AD/benchmark_tasks") is first  # cached
    broken = task_applicability("internal:does_not_exist", "LLM4AD/benchmark_tasks")
    assert all(not v.ok and "does not load" in v.reason for v in broken.values())


def test_launch_run_config_expands_architectures(monkeypatch):
    import yaml

    import trace_bench.architectures as arch
    from trace_bench.ui.app import _compose_editor_config

    monkeypatch.setattr(arch, "task_applicability", lambda task_id, tasks_root, eval_kwargs=None: TABLE[task_id])
    text = _compose_editor_config("stub", ["hf:gsm8k", "llm4ad:x"], ["NoOpTrainer"], "custom", "", "m", False,
                                  architectures=["native", "single_llm"])
    cfg = yaml.safe_load(text)
    assert cfg["tasks"] == [{"id": "hf:gsm8k"}, {"id": "hf:gsm8k", "eval_kwargs": {"architecture": "single_llm"}},
                            {"id": "llm4ad:x"}]
    assert "# not applicable: llm4ad:x / single_llm" in text
    legacy = yaml.safe_load(_compose_editor_config("stub", ["hf:gsm8k"], ["NoOpTrainer"], "custom", "", "m", False))
    assert legacy["tasks"] == [{"id": "hf:gsm8k"}]  # unchanged without architectures


def test_launch_run_has_the_architectures_controls(tmp_path):
    pytest.importorskip("gradio")
    from trace_bench.ui import build_ui

    demo = build_ui(str(tmp_path), include_registered_tabs=False)
    labels = {c.get("props", {}).get("label") for c in demo.config["components"]}
    values = {v for c in demo.config["components"] if isinstance(v := c.get("props", {}).get("value"), str)}
    assert "Architectures" in labels and "Check applicability" in values


def test_setup_tab_offers_applicable_architectures_and_exports_them(tmp_path):
    from trace_bench.ui.setup_tab import bench_config, default_session, setup_tab_builder, task_parameters

    from .test_architectures import agent_bundle

    b = agent_bundle()
    from trace_bench.architectures import applicable_architectures

    verdicts = applicable_architectures(b)
    session = default_session("internal:toy", task_parameters(b["param"]))
    assert session["architectures"] == ["native"]
    assert bench_config(session)["tasks"] == [{"id": "internal:toy", "eval_kwargs": {}}]  # unchanged default
    session["architectures"] = ["native", "harness"]
    assert bench_config(session)["tasks"] == [{"id": "internal:toy", "eval_kwargs": {}},
                                              {"id": "internal:toy", "eval_kwargs": {"architecture": "harness"}}]
    pytest.importorskip("gradio")
    from trace_bench.ui import build_ui

    builder = setup_tab_builder("internal:toy", b["param"], architectures=verdicts)
    demo = build_ui(str(tmp_path), extra_tabs=[("Optimisation setup", builder)], include_registered_tabs=False)
    assert demo.trace_bench_failed_tabs == []
    choices = [c["props"].get("choices") for c in demo.config["components"]
               if c.get("props", {}).get("label") == "Architectures (applicable)"]
    assert choices and [x[0] if isinstance(x, (list, tuple)) else x for x in choices[0]] == \
        ["native", "single_llm", "harness", "langgraph3"]


def test_target_selection_is_for_the_native_agent_only():
    from trace_bench.ui.setup_tab import bench_config, default_session

    session = default_session("internal:toy", [{"name": "a"}, {"name": "b"}])
    session["architectures"] = ["native", "single_llm"]
    variants = bench_config(dict(session, trainers=["NoOpTrainer"]))["trainers"][0]["params_variants"]
    assert "trainable_params" not in variants[0]  # every target selected: patterns keep all their prompts
    with pytest.raises(ValueError, match="native"):
        bench_config(dict(session, targets=["a"]))
