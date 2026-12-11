"""Three generic architectures for any task contract.

* ``single_llm``: one LLM call; trainable: its system prompt.
* ``harness``: plan -> research (tools, no LLM) -> solve -> review, each step a
  traced ``@trace.bundle``; trainable: the three prompts.
* ``langgraph3``: the same roles orchestrated by a compiled LangGraph
  ``StateGraph``. Each node calls the traced steps with the prompt nodes passed
  explicitly, so feedback on the answer reaches every prompt and any
  Trace-Bench trainer can optimise the graph.

The solver starts from the task's instruction (the native agent's prompt, or
the declared one), so comparisons start from the same point. ``llm`` is a
public attribute: Trace-Bench's stub mode replaces it as for native agents.
"""
from __future__ import annotations

import contextlib
import functools
import re
import threading
import time
from typing import Any, Dict, Iterator, List

from opto import trace

from .contract import TaskContract

__all__ = ["chat", "gather", "run_stats", "SingleLLM", "Harness", "LangGraph3"]

PLANNER = "Break the task into a few short steps, one per line."
REVIEWER = "Check the draft against the task and return the final answer only, in the format the task asks for."
_STATE = threading.local()


@contextlib.contextmanager
def run_stats() -> Iterator[Dict[str, Any]]:
    """Count the LLM calls, tokens and seconds spent inside the block (this thread)."""
    previous = getattr(_STATE, "stats", None)
    stats: Dict[str, Any] = {"llm_calls": 0, "seconds": 0.0, "usage": {}}
    _STATE.stats, start = stats, time.perf_counter()
    try:
        yield stats
    finally:
        stats["seconds"] = time.perf_counter() - start
        _STATE.stats = previous


def _content(response: Any) -> str:
    try:
        return response.choices[0].message.content or ""
    except (AttributeError, IndexError, TypeError):
        pass
    if isinstance(response, dict):
        try:
            return response["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            pass
    return str(response)


def _usage(response: Any) -> Dict[str, float]:
    usage = response.get("usage") if isinstance(response, dict) else getattr(response, "usage", None)
    items = usage.items() if isinstance(usage, dict) else (vars(usage).items() if hasattr(usage, "__dict__") else ())
    return {k: v for k, v in items if isinstance(v, (int, float)) and not isinstance(v, bool)}


def chat(llm: Any, system: str, user: str) -> str:
    """One LLM call (OpenAI-style client, DummyLLM, or a callable returning text or a dict)."""
    if llm is None:
        raise RuntimeError("no LLM client: set the architecture's .llm (stub mode does it)")
    response = llm(messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    stats = getattr(_STATE, "stats", None)
    if stats is not None:
        stats["llm_calls"] += 1
        for key, value in _usage(response).items():
            stats["usage"][key] = stats["usage"].get(key, 0) + value
    return _content(response)


def gather(tools: Dict[str, Any], queries: List[str]) -> str:
    """Run every tool on every query (no LLM); distinct non-empty lines, in order."""
    lines: List[str] = []
    for query in queries:
        for tool in tools.values():
            for line in str(tool(query) or "").splitlines():
                if line.strip() and line not in lines:
                    lines.append(line)
    return "\n".join(lines)


def _plan_queries(plan: str, limit: int = 3) -> List[str]:
    steps = [re.sub(r"^[\s\-\*\d\.\)]+", "", line).strip() for line in str(plan).splitlines()]
    return [s for s in steps if s][:limit]


class _Pattern:
    """Shared by every pattern: batched inputs (``contract.split``/``pack``) and answer parsing.

    (``@trace.model`` reads the source of every class member: keep members functions.)
    """

    @trace.bundle()
    def finish(self, answer):
        """Extract the final answer in the format the task's guide expects."""
        return self.contract.parse(answer)

    @trace.bundle()
    def pack_outputs(self, task_input, runs, *answers):
        """Assemble the task's output from the answer to each item of the input batch."""
        return self.contract.pack(task_input, list(answers), runs)

    def forward(self, x: Any) -> Any:
        c, x = self.contract, getattr(x, "data", x)
        if c.split is None:
            return self.finish(self.answer(c.render(x)))
        answers, runs = [], []
        for item in c.split(x):
            with run_stats() as stats:
                answers.append(self.finish(self.answer(c.render(item))))
            runs.append(dict(stats))
        return self.pack_outputs(x, runs, *answers)


@trace.model
class SingleLLM(_Pattern):
    """One LLM call answers the task; evidence from the task's tools, if any, is appended."""

    def __init__(self, llm: Any, contract: TaskContract) -> None:
        self.llm, self.contract = llm, contract
        self.system_prompt = trace.node(contract.instruction, trainable=True, name="system_prompt",
                                        description="System prompt of the single LLM call that answers the task.")

    @trace.bundle()
    def call(self, system_prompt, text):
        """Answer the task with one LLM call; the task's tools are queried with the task text."""
        evidence = gather(self.contract.tools, [text])
        return chat(self.llm, system_prompt, text + (f"\n\nEvidence:\n{evidence}" if evidence else ""))

    def answer(self, text: str) -> Any:
        return self.call(self.system_prompt, text)


class _Roles(_Pattern):
    """Planner, tools, solver and reviewer as traced steps (shared by harness and langgraph3)."""

    def __init__(self, llm: Any, contract: TaskContract) -> None:
        self.llm, self.contract = llm, contract
        self.planner_prompt = trace.node(PLANNER, trainable=True, name="planner_prompt",
                                         description="System prompt of the planner; its lines also query the tools.")
        self.solver_prompt = trace.node(contract.instruction, trainable=True, name="solver_prompt",
                                        description="System prompt of the solver, which answers from plan and evidence.")
        self.reviewer_prompt = trace.node(REVIEWER, trainable=True, name="reviewer_prompt",
                                          description="System prompt of the reviewer, which returns the final answer.")

    @trace.bundle()
    def plan(self, planner_prompt, text):
        """Planner: break the task into short steps, one per line."""
        return chat(self.llm, planner_prompt, text)

    @trace.bundle()
    def research(self, text, plan):
        """Tools: query the task's tools with the task and each plan step (no LLM)."""
        return gather(self.contract.tools, [text, *_plan_queries(plan)])

    @trace.bundle()
    def solve(self, solver_prompt, text, plan, evidence):
        """Solver: answer the task from the plan and the evidence."""
        return chat(self.llm, solver_prompt,
                    f"{text}\n\nPlan:\n{plan}" + (f"\n\nEvidence:\n{evidence}" if evidence else ""))

    @trace.bundle()
    def review(self, reviewer_prompt, text, draft):
        """Reviewer: check the draft against the task and return the final answer."""
        return chat(self.llm, reviewer_prompt, f"{text}\n\nDraft:\n{draft}")


@trace.model
class Harness(_Roles):
    """plan -> research -> solve -> review, chained in Python."""

    def answer(self, text: str) -> Any:
        plan = self.plan(self.planner_prompt, text)
        draft = self.solve(self.solver_prompt, text, plan, self.research(text, plan))
        return self.review(self.reviewer_prompt, text, draft)


@functools.lru_cache(maxsize=1)
def _graph() -> Any:
    """The compiled LangGraph, shared by every instance: nodes read the agent from the state."""
    from langgraph.graph import END, START, StateGraph

    def planner(s):
        a = s["agent"]
        return {**s, "plan": a.plan(a.planner_prompt, s["text"])}

    def research(s):
        return {**s, "evidence": s["agent"].research(s["text"], s["plan"])}

    def solver(s):
        a = s["agent"]
        return {**s, "draft": a.solve(a.solver_prompt, s["text"], s["plan"], s["evidence"])}

    def reviewer(s):
        a = s["agent"]
        return {**s, "final": a.review(a.reviewer_prompt, s["text"], s["draft"])}

    graph = StateGraph(dict)
    for name, fn in (("planner", planner), ("research", research), ("solver", solver), ("reviewer", reviewer)):
        graph.add_node(name, fn)
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "research")
    graph.add_edge("research", "solver")
    graph.add_edge("solver", "reviewer")
    graph.add_edge("reviewer", END)
    return graph.compile()


@trace.model
class LangGraph3(_Roles):
    """The harness roles orchestrated by a compiled LangGraph StateGraph (needs ``langgraph``)."""

    def answer(self, text: str) -> Any:
        return _graph().invoke({"agent": self, "text": text})["final"]
