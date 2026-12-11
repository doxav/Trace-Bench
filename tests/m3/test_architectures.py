"""Generic architectures (single_llm, harness, langgraph3) on any task whose contract allows it.

Written before the implementation. Covers: contract helpers, applicability rules,
the three patterns (forward -> guide -> backward reaches every prompt), tools,
batched tasks (split / pack, as in DEA), deep copies, apply_architecture,
the registry hook, every offline task, BenchRunner jobs and aggregation, DEA,
the RAG task and run_session.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import pytest

from opto import trace
from opto.optimizers import OptoPrimeV2
from opto.trainer.guide import Guide
from opto.utils.llm import DummyLLM

from trace_bench.architectures import (
    ARCHITECTURES,
    NATIVE,
    TaskContract,
    applicable_architectures,
    apply_architecture,
    architecture_names,
    as_text,
    last_answer,
)
from trace_bench.architectures.patterns import chat, run_stats

from . import _sweep

REPO_ROOT = Path(__file__).resolve().parents[2]
PATTERNS = ["single_llm", "harness", "langgraph3"]
NOOPT = DummyLLM(lambda *a, **k: '{"suggestion": {}}')


# --------------------------------------------------------------------------- fixtures

class Recorder:
    """Fake LLM: records every (system, user) pair and answers with ``reply(system, user)``."""

    def __init__(self, reply=lambda system, user: "Plan: look it up\nAnswer: 42"):
        self.reply, self.calls = reply, []

    def __call__(self, messages=None, **kwargs):
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        user = messages[-1]["content"]
        self.calls.append((system, user))
        return {"choices": [{"message": {"content": self.reply(system, user)}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2}}


class ExactGuide(Guide):
    """Scores 1 when the response equals the reference exactly (like BBEH)."""

    def get_feedback(self, task, response, info, **kwargs):
        ok = getattr(response, "data", response) == info
        return float(ok), "correct" if ok else f"expected exactly {info!r}"


@trace.model
class NativeAgent:
    def __init__(self):
        self.llm = Recorder()
        self.instructions = trace.node("Answer in one word.", trainable=True, name="instructions")

    @trace.bundle()
    def call(self, instructions, question):
        """Native single call."""
        return chat(self.llm, instructions, question)

    def forward(self, question):
        return self.call(self.instructions, question)


def agent_bundle(**extra):
    b = {"param": NativeAgent(), "guide": ExactGuide(),
         "train_dataset": {"inputs": ["What is 6 x 7?"], "infos": ["42"]},
         "validate_dataset": {"inputs": ["What is 2 + 2?"], "infos": ["4"]},
         "test_dataset": {"inputs": [], "infos": []},
         "optimizer_kwargs": {"objective": "answer"}, "metadata": {"benchmark": "toy"},
         "stub_llm": DummyLLM(lambda *a, **k: "task stand-in")}
    b.update(extra)
    return b


def prompts_reached(model, output, feedback="wrong"):
    params = [p for p in model.parameters() if p.trainable]
    opt = OptoPrimeV2(params, llm=NOOPT)
    opt.zero_feedback()
    opt.backward(output, feedback)
    return {p.name.split(":")[0]: bool(p.feedback) for p in params}


# --------------------------------------------------------------------------- helpers

def test_text_rendering_and_answer_parsing():
    class Q:
        question, context = "Who?", "Ada wrote it."

    assert as_text("plain") == "plain"
    assert as_text(Q()) == "Context:\nAda wrote it.\n\nQuestion: Who?"
    assert as_text({"b": 1, "a": 2}) == '{"a": 2, "b": 1}'
    assert as_text(trace.node("in a node")) == "in a node"
    assert last_answer("reasoning\nAnswer: True") == "True"
    assert last_answer("Answer: 1\nmore\nanswer:  (B) ") == "(B)"
    assert last_answer("  a cited note [patent:EP1].  ") == "a cited note [patent:EP1]."


@pytest.mark.parametrize("response,text", [
    ({"choices": [{"message": {"content": "dict"}}]}, "dict"),
    ("plain string", "plain string"),
])
def test_chat_accepts_common_response_shapes_and_counts_calls(response, text):
    with run_stats() as stats:
        assert chat(lambda **kw: response, "sys", "user") == text
        assert chat(DummyLLM(lambda *a, **k: "object"), "sys", "user") == "object"
    assert stats["llm_calls"] == 2
    assert chat(lambda **kw: response, "s", "u") == text  # outside run_stats: no accounting, no error


# --------------------------------------------------------------------------- applicability rules

def test_native_is_always_applicable_and_names_are_stable():
    assert architecture_names() == [NATIVE, *PATTERNS] and set(ARCHITECTURES) == set(PATTERNS)
    verdicts = applicable_architectures(agent_bundle())
    assert list(verdicts) == architecture_names()
    assert verdicts[NATIVE].ok and verdicts[NATIVE].source == "native"


def test_inferred_contract_starts_from_the_native_instruction():
    v = applicable_architectures(agent_bundle())
    assert all(v[n].ok and v[n].source == "inferred" for n in PATTERNS)
    assert v["single_llm"].contract.instruction == "Answer in one word."


@pytest.mark.parametrize("make,keyword", [
    (lambda: agent_bundle(param=trace.node("def f(x): return x", trainable=True)), "solution"),
    (lambda: agent_bundle(param=_model_without_llm()), "LLM"),
    (lambda: agent_bundle(param=_model_with_code_only()), "text parameter"),
    (lambda: agent_bundle(train_dataset={"inputs": [{"rows": [1]}], "infos": [None]}), "not text"),
    (lambda: agent_bundle(task_contract="tool target: the bridge decides"), "bridge"),
])
def test_not_applicable_with_a_reason(make, keyword):
    v = applicable_architectures(make())
    assert v[NATIVE].ok
    for name in PATTERNS:
        assert not v[name].ok and keyword in v[name].reason, (name, v[name].reason)


def test_declared_contract_wins_even_without_a_runtime_llm():
    c = TaskContract(instruction="Write the document.")
    v = applicable_architectures(agent_bundle(param=_model_without_llm(), task_contract=c))
    assert all(v[n].ok and v[n].source == "declared" and v[n].contract is c for n in PATTERNS)


def test_missing_langgraph_is_reported(monkeypatch):
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "langgraph" else real(name, *a))
    v = applicable_architectures(agent_bundle())
    assert v["single_llm"].ok and not v["langgraph3"].ok and "langgraph" in v["langgraph3"].reason


def _model_without_llm():
    @trace.model
    class Deterministic:
        def __init__(self):
            self.prompt = trace.node("Hello", trainable=True, name="prompt")

        def forward(self, x):
            return self.prompt

    return Deterministic()


def _model_with_code_only():
    @trace.model
    class CodeOnly:
        def __init__(self):
            self.llm = Recorder()

        @trace.bundle(trainable=True)
        def solve(self, x):
            """Trainable code."""
            return x

        def forward(self, x):
            return self.solve(x)

    return CodeOnly()


# --------------------------------------------------------------------------- the patterns

@pytest.mark.parametrize("name", PATTERNS)
def test_pattern_answers_parses_and_trains_every_prompt(name):
    llm = Recorder()
    model = ARCHITECTURES[name](llm, TaskContract(instruction="Answer briefly."))
    out = model("What is 6 x 7?")
    assert out.data == "42"  # "Answer: 42" parsed by the default parser
    assert ExactGuide()("What is 6 x 7?", out.data, "42")[0] == 1.0
    reached = prompts_reached(model, out)
    assert reached and all(reached.values()), reached
    assert len(llm.calls) == {"single_llm": 1, "harness": 3, "langgraph3": 3}[name]
    assert any(system == "Answer briefly." for system, _ in llm.calls)


@pytest.mark.parametrize("name", PATTERNS)
def test_tools_give_evidence_to_the_writer(name):
    seen = []
    tools = {"search": lambda q: seen.append(q) or f"[doc:{len(seen)}] evidence for {q[:20]}"}
    llm = Recorder(lambda system, user: "step one\nstep two" if "steps" in system.lower() else "note")
    model = ARCHITECTURES[name](llm, TaskContract(instruction="Write.", tools=tools, parse=str.strip))
    model("Which patent?")
    assert seen and seen[0] == "Which patent?"
    writer = [u for s, u in llm.calls if s == "Write."][0]
    assert "Evidence:" in writer and "[doc:1]" in writer
    if name != "single_llm":  # planners turn plan lines into extra queries
        assert "step one" in seen


@pytest.mark.parametrize("name", PATTERNS)
def test_batched_inputs_are_split_answered_and_packed(name):
    def pack(x, answers, runs):
        return {"outputs": [{"row": r, "candidate_answer": a, "calls": run["llm_calls"]}
                            for r, a, run in zip(json.loads(x), answers, runs)]}

    contract = TaskContract(instruction="Summarise.", split=json.loads, render=lambda row: row["request_prompt"],
                            pack=pack)
    model = ARCHITECTURES[name](Recorder(), contract)
    batch = json.dumps([{"task_id": "a", "request_prompt": "doc A"}, {"task_id": "b", "request_prompt": "doc B"}])
    out = model(batch)
    rows = out.data["outputs"]
    assert [r["row"]["task_id"] for r in rows] == ["a", "b"] and rows[0]["candidate_answer"] == "42"
    assert {r["calls"] for r in rows} == {1 if name == "single_llm" else 3}
    assert all(prompts_reached(model, out).values())


@pytest.mark.parametrize("name", PATTERNS)
def test_deep_copies_use_their_own_prompts(name):
    llm = Recorder()
    original = ARCHITECTURES[name](llm, TaskContract(instruction="ORIGINAL"))
    clone = copy.deepcopy(original)
    for p in clone.parameters():
        if p.data == "ORIGINAL":
            p._set("CLONE")
    clone.llm = llm
    clone("q")
    assert any(s == "CLONE" for s, _ in llm.calls) and not any(s == "ORIGINAL" for s, _ in llm.calls)
    assert [p.data for p in original.parameters()].count("ORIGINAL") == 1


# --------------------------------------------------------------------------- apply_architecture and the registry

def test_apply_architecture_replaces_only_the_agent():
    b = agent_bundle()
    native_llm = b["param"].llm
    out = apply_architecture(b, "harness")
    assert out is not b and out["guide"] is b["guide"] and out["train_dataset"] is b["train_dataset"]
    assert out["param"].llm is native_llm  # the task's client: same model and provider options
    assert out["metadata"]["architecture"] == "harness" and out["metadata"]["architecture_contract"] == "inferred"
    assert "stub_llm" not in out  # stand-ins written for the native agent do not apply
    assert apply_architecture(b, NATIVE) is b and apply_architecture(b, None) is b
    with pytest.raises(ValueError, match="unknown architecture"):
        apply_architecture(b, "nope")
    with pytest.raises(ValueError, match="not applicable"):
        apply_architecture(agent_bundle(param=_model_without_llm()), "single_llm")


def test_registry_never_passes_architecture_to_the_task(monkeypatch):
    import types

    import trace_bench.registry as reg

    received = {}

    def build_trace_problem(*, strict_only=1):  # a task that rejects unknown keyword arguments
        received["strict_only"] = strict_only
        return agent_bundle()

    monkeypatch.setattr(reg, "load_task_module", lambda *a, **k: types.SimpleNamespace(build_trace_problem=build_trace_problem))
    b = reg.load_task_bundle("internal:toy", ".", {"strict_only": 2, "architecture": "single_llm"})
    assert received == {"strict_only": 2} and b["metadata"]["architecture"] == "single_llm"
    assert "architecture" not in reg.load_task_bundle("internal:toy", ".", {"architecture": "native"})["metadata"]


def test_registry_explains_a_task_that_cannot_change_architecture():
    os.chdir(REPO_ROOT)
    with pytest.raises(ValueError, match="not applicable.*solution|not applicable.*LLM"):
        _sweep.load_bundle("internal:numeric_param", {"architecture": "single_llm"})


# --------------------------------------------------------------------------- every existing task

@pytest.mark.parametrize("task_id", _sweep.task_ids())
def test_every_task_gets_a_motivated_decision(task_id):
    b = _sweep.load_bundle(task_id)
    if b is None:
        pytest.skip("task not loadable offline")
    v = applicable_architectures(b)
    assert v[NATIVE].ok
    agent_like = task_id.startswith("hf:") or task_id in {"internal:multiobjective_gsm8k", "internal:rag_research_team"}
    for name in PATTERNS:
        assert v[name].reason or v[name].ok
        assert v[name].ok == agent_like, (task_id, name, v[name].reason)


@pytest.mark.parametrize("task_id", ["hf:hotpot_qa", "hf:bbeh/boolean_expressions", "hf:gsm8k", "hf:humaneval",
                                     "internal:multiobjective_gsm8k"])
@pytest.mark.parametrize("name", PATTERNS)
def test_patterns_run_on_existing_tasks(task_id, name):
    b = _sweep.load_bundle(task_id, {"architecture": name})
    assert b["metadata"]["architecture"] == name
    ds = b["train_dataset"]
    out = b["param"](ds["inputs"][0])
    score = b["guide"](ds["inputs"][0], out.data, ds["infos"][0])[0]
    assert isinstance(score, (int, float))
    assert all(prompts_reached(b["param"], out).values())


def test_benchrunner_runs_each_architecture_as_its_own_variant(tmp_path):
    import csv

    import trace_bench.runner as R
    from trace_bench.config import RunConfig

    os.chdir(REPO_ROOT)
    cfg = RunConfig.from_dict({
        "runs_dir": str(tmp_path), "mode": "stub", "seeds": [1],
        "tasks": [{"id": "internal:multiobjective_gsm8k"}]
                 + [{"id": "internal:multiobjective_gsm8k", "eval_kwargs": {"architecture": a}} for a in PATTERNS],
        "trainers": [{"id": "PrioritySearch", "params_variants": [{"ps_steps": 1, "ps_batches": 1, "num_threads": 1}]}],
    })
    s = R.BenchRunner(cfg).run()
    assert [r["status"] for r in s.results] == ["ok"] * 4
    assert len({r["job_id"] for r in s.results}) == 4
    with (tmp_path / s.run_id / "aggregate.csv").open() as f:
        variants = [row["variant"] for row in csv.DictReader(f)]
    assert len(variants) == 4 and sum("architecture=" in v for v in variants) == 3


# --------------------------------------------------------------------------- DEA (batched documents)

def _dea(**options):
    from trace_bench.registry import load_task_bundle

    os.chdir(REPO_ROOT)
    return load_task_bundle("dea:demo", ".", options)


@pytest.mark.parametrize("name", PATTERNS)
def test_dea_documents_with_each_architecture(name, monkeypatch, tmp_path):
    monkeypatch.setenv("DEA_REPO_ROOT", str(tmp_path / "invalid"))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    native = _dea()
    v = applicable_architectures(native)
    assert v[name].ok and v[name].source == "declared"
    b = _dea(architecture=name)
    b["param"].llm = DummyLLM(lambda *a, **k: "A faithful summary.\nAnswer: A faithful Markdown summary.")
    ds = b["train_dataset"]
    out = b["param"](ds["inputs"][0])
    items = out.data["outputs"]
    assert [i["row"]["task_id"] for i in items] == [r["task_id"] for r in ds["infos"][0]]
    assert items[0]["candidate_answer"] == "A faithful Markdown summary."
    assert len(items[0]["raw_response"]["trace"]["rounds"]) == (1 if name == "single_llm" else 3)
    score, feedback = b["guide"](ds["inputs"][0], out.data, ds["infos"][0])
    assert 0 <= score <= 1 and "stub" in feedback.lower()
    assert all(prompts_reached(b["param"], out).values())


@pytest.mark.parametrize("options,keyword", [
    ({"generation_backend": "bridge"}, "bridge"),
    ({"generation_backend": "bridge", "optimize_target": "tool"}, "tool"),
])
def test_dea_configurations_that_keep_the_native_agent(options, keyword):
    v = applicable_architectures(_dea(**options))
    assert v[NATIVE].ok and all(not v[n].ok and keyword in v[n].reason for n in PATTERNS)


def test_dea_benchrunner_stub_with_an_architecture(tmp_path, monkeypatch):
    import trace_bench.runner as R
    from trace_bench.config import RunConfig

    monkeypatch.setenv("DEA_REPO_ROOT", str(tmp_path / "invalid"))
    os.chdir(REPO_ROOT)
    cfg = RunConfig.from_dict({
        "runs_dir": str(tmp_path / "runs"), "mode": "stub", "seeds": [1],
        "tasks": [{"id": "dea:demo"}, {"id": "dea:demo", "eval_kwargs": {"architecture": "harness"}}],
        "trainers": [{"id": "NoOpTrainer"}],
    })
    s = R.BenchRunner(cfg).run()
    assert [r["status"] for r in s.results] == ["ok", "ok"]
    assert all(r["score_test"] is not None for r in s.results)


def test_dea_real_mode_client_uses_openrouter(monkeypatch):
    from trace_bench.dea import generation

    sent = {}

    class Reply:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "doc"}}], "usage": {"total_tokens": 5}}

    import requests

    monkeypatch.setattr(requests, "post", lambda url, json, timeout, headers: sent.update(url=url, body=json) or Reply())
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    b = _dea(target_model_id="openrouter/openai/gpt-4o-mini")
    llm = applicable_architectures(b)["single_llm"].contract.llm
    assert chat(llm, "sys", "user") == "doc"
    assert sent["body"]["model"] == "openai/gpt-4o-mini" and sent["url"].startswith(generation.OPENROUTER)


# --------------------------------------------------------------------------- RAG research team (tools)

def _rag_or_skip(**kw):
    from trace_bench.examples.rag_research_team import build_trace_problem
    from trace_bench.examples.rag_research_team.corpus import load_corpus

    try:
        load_corpus(download=False)
    except FileNotFoundError:
        pytest.skip("RAG corpus not available offline")
    return build_trace_problem(**kw)


def test_rag_declares_its_corpus_as_tools():
    b = _rag_or_skip()
    v = applicable_architectures(b)
    contract = v["harness"].contract
    assert v["harness"].source == "declared" and set(contract.tools) == {"articles", "patents", "references"}
    lines = contract.tools["patents"]("dispensing container pressure").splitlines()
    assert lines and lines[0].startswith("[patent:")


@pytest.mark.parametrize("name", PATTERNS)
def test_rag_architectures_cite_the_corpus_through_tools(name):
    import re

    b = _rag_or_skip()
    def copy_evidence(*a, messages=None, **k):  # stand-in writer: one cited sentence per evidence line
        user = messages[-1]["content"]
        if "Draft:" in user:
            return user.split("Draft:", 1)[1].strip()
        found = re.findall(r"^(\[(?:article|patent|ref):[^\]]+\])\s+(.{20,160}?)(?:\.|$)", user, re.M)
        return " ".join(f"{t} {tag}." for tag, t in found[:6]) or "no evidence"

    copier = DummyLLM(copy_evidence)
    model = apply_architecture(b, name)["param"]
    model.llm = copier
    val = b["validate_dataset"]
    scores = [b["guide"](q, model(q).data, i)[0] for q, i in zip(val["inputs"], val["infos"])]
    assert sum(scores) > 0


# --------------------------------------------------------------------------- run_session

def test_run_session_applies_the_session_architecture():
    from trace_bench.hitl_loop import run_session

    b = agent_bundle(train_dataset={"inputs": ["What is 6 x 7?", "What is 2 + 2?"], "infos": ["42", "4"]})
    session = {"architectures": ["harness"], "steps": 1, "candidates": 1, "batch_size": 1}
    res = run_session(b, session, optimizer_llm=NOOPT)
    assert set(res["final"]) == {"planner_prompt", "solver_prompt", "reviewer_prompt"}


def test_run_session_ignores_native_targets_for_another_architecture():
    from trace_bench.hitl_loop import run_session

    b = agent_bundle(train_dataset={"inputs": ["What is 6 x 7?"], "infos": ["42"]})
    session = {"architecture": "single_llm", "targets": ["instructions"], "steps": 1, "candidates": 1, "batch_size": 1}
    assert set(run_session(b, session, optimizer_llm=NOOPT)["final"]) == {"system_prompt"}


def test_variant_label_includes_task_settings_but_not_the_runner_framework():
    from trace_bench.results import variant_label

    assert variant_label({"a": 1}, {"architecture": "harness", "framework": "dspy"}) == "a=1;task.architecture=harness"
    assert variant_label({"a": 1}) == variant_label({"a": 1}, {}) == "a=1"
