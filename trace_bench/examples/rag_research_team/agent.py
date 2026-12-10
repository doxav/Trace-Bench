"""The research team: planner -> specialists -> writer -> reviewer.

Fixed chain (one of the mini-project's three architectures). One LLM plays the
three LLM roles; the specialists are the kit's search tools, so what they
return is deterministic and the writer can only cite what was retrieved.

The four steps are plain functions (``plan_step`` ... ``review_step``) taking
``(llm, prompt, ...)``. The same functions serve three ways of optimising the
team, so they can be compared without rewriting the agent:

* ``ResearchTeam`` below, an ``@trace.model`` whose steps are ``@trace.bundle``
  methods: Trace sees every intermediate value (``trace_strategy="fine"``) or
  only the whole pipeline as one opaque call (``trace_strategy="coarse"``);
* a LangGraph graph whose nodes call the same functions with templates
  (OpenTrace ``instrument_graph``), as in OpenTrace's LangGraph demo;
* a plain harness: ``run_pipeline(llm, prompts, corpus, question)``.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from opto import trace

PROMPTS: Dict[str, str] = {
    "planner_prompt": (
        "You coordinate a research team with three specialists: articles (scientific surveys), "
        "patents (European patents) and references (the surveys' bibliographies). "
        "Decide which specialists to ask and with which search query."
    ),
    "writer_prompt": "You write a short research note that answers the question from the observations, with citation tags.",
    "reviewer_prompt": "You proofread the research note.",
}

PROMPT_DESCRIPTIONS = {
    "planner_prompt": "System prompt of the planner, which chooses the specialists and their queries.",
    "writer_prompt": "System prompt of the writer, which drafts the note from the specialists' observations only.",
    "reviewer_prompt": "System prompt of the reviewer, which returns the final note.",
}


def chat(llm: Any, system: str, user: str) -> str:
    """One LLM call; accepts OpenTrace LLMs, DummyLLM and plain callables."""
    response = llm(messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    try:
        return response.choices[0].message.content or ""
    except AttributeError:
        return str(response)


# ---------------------------------------------------------------------------
# The four steps (framework-free)
# ---------------------------------------------------------------------------

def plan_step(llm: Any, prompt: str, question: str) -> Dict[str, Any]:
    user = (
        f"Question: {question}\n"
        "Tools: search(specialist, query) for articles, patents or references; "
        "most_cited(survey) for the references specialist.\n"
        'Return the plan as JSON: {"steps": [{"specialist": ..., "tool": "search" or "most_cited", '
        '"query": ... or "survey": ...}]}'
    )
    text = chat(llm, prompt, user)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        steps = json.loads(match.group(0))["steps"] if match else []
    except (ValueError, KeyError, TypeError):
        steps = []
    steps = [s for s in steps if isinstance(s, dict) and s.get("specialist") in ("articles", "patents", "references")]
    return {"steps": steps or [{"specialist": "articles", "tool": "search", "query": question}]}


def search_step(corpus: Any, plan: Dict[str, Any], top_k: Any) -> List[Dict[str, str]]:
    k = max(1, min(5, int(top_k))) if str(top_k).strip().lstrip("-").isdigit() else 2
    observations, seen = [], set()
    for step in plan.get("steps", [])[:6]:
        if step.get("tool") == "most_cited":
            found = corpus.most_cited(str(step.get("survey") or step.get("query") or ""), k)
        else:
            found = corpus.search(step["specialist"], str(step.get("query") or ""), k)
        for obs in found:
            if obs["cite"] not in seen:
                seen.add(obs["cite"])
                observations.append(obs)
    return observations[:12]


def format_observations(observations: List[Dict[str, str]]) -> str:
    return "\n".join(f"{o['cite']} {o['text'][:600]}" for o in observations) or "(no observation)"


def write_step(llm: Any, prompt: str, question: str, observations: List[Dict[str, str]]) -> str:
    user = (f"Question: {question}\n\nObservations (each line starts with its citation tag):\n"
            f"{format_observations(observations)}\n\nWrite the note.")
    return chat(llm, prompt, user).strip()


def review_step(llm: Any, prompt: str, note: str, observations: List[Dict[str, str]]) -> str:
    user = (f"Observations:\n{format_observations(observations)}\n\nDraft note:\n{note}\n\n"
            "Return the final note only.")
    return chat(llm, prompt, user).strip() or note


def run_pipeline(llm: Any, prompts: Dict[str, str], corpus: Any, question: str, top_k: int = 2) -> Dict[str, Any]:
    """Plain harness (no Trace): returns every intermediate value."""
    plan = plan_step(llm, prompts["planner_prompt"], question)
    observations = search_step(corpus, plan, top_k)
    draft = write_step(llm, prompts["writer_prompt"], question, observations)
    note = review_step(llm, prompts["reviewer_prompt"], draft, observations)
    return {"plan": plan, "observations": observations, "draft": draft, "note": note}


# ---------------------------------------------------------------------------
# Trace model
# ---------------------------------------------------------------------------

@trace.model
class ResearchTeam:
    """Trainable parameters: three prompts and ``top_k`` (passages per query).

    ``llm`` is a public attribute: Trace-Bench's stub mode replaces it with the
    task's offline stand-in. ``freeze_observations`` records the specialists'
    observations once, so later runs replay them (cheap writer-only search).
    """

    def __init__(self, corpus: Any, llm: Any = None, prompts: Optional[Dict[str, str]] = None,
                 top_k: int = 2, trace_strategy: str = "fine") -> None:
        if trace_strategy not in ("fine", "coarse"):
            raise ValueError("trace_strategy must be 'fine' or 'coarse'")
        prompts = {**PROMPTS, **(prompts or {})}
        self.corpus = corpus
        self.llm = llm
        self.trace_strategy = trace_strategy
        self.replay: Dict[str, List[Dict[str, str]]] = {}
        self.planner_prompt = trace.node(prompts["planner_prompt"], trainable=True, name="planner_prompt",
                                         description=PROMPT_DESCRIPTIONS["planner_prompt"])
        self.writer_prompt = trace.node(prompts["writer_prompt"], trainable=True, name="writer_prompt",
                                        description=PROMPT_DESCRIPTIONS["writer_prompt"])
        self.reviewer_prompt = trace.node(prompts["reviewer_prompt"], trainable=True, name="reviewer_prompt",
                                          description=PROMPT_DESCRIPTIONS["reviewer_prompt"])
        self.top_k = trace.node(top_k, trainable=True, name="top_k",
                                description="Passages returned per specialist query, an integer from 1 to 5.")

    # Fine-grained trace: one bundle per step, every intermediate value visible.
    @trace.bundle()
    def plan(self, planner_prompt, question):
        """Planner: choose specialists and search queries for the question."""
        return plan_step(self.llm, planner_prompt, question)

    @trace.bundle()
    def search(self, plan, top_k):
        """Specialists: run the planned tool calls and return passages with their citation tags."""
        return search_step(self.corpus, plan, top_k)

    @trace.bundle()
    def write(self, writer_prompt, question, observations):
        """Writer: draft the note from the observations only, citing their tags."""
        return write_step(self.llm, writer_prompt, question, observations)

    @trace.bundle()
    def review(self, reviewer_prompt, note, observations):
        """Reviewer: check the draft against the observations and return the final note."""
        return review_step(self.llm, reviewer_prompt, note, observations)

    # Coarse trace: the whole team is one opaque operation.
    @trace.bundle()
    def pipeline(self, planner_prompt, writer_prompt, reviewer_prompt, top_k, question):
        """Research team: plan, search, write and review a note for the question."""
        return run_pipeline(self.llm, {"planner_prompt": planner_prompt, "writer_prompt": writer_prompt,
                                       "reviewer_prompt": reviewer_prompt}, self.corpus, question, top_k)["note"]

    def forward(self, question: Any):
        question = getattr(question, "data", question)
        if self.trace_strategy == "coarse":
            return self.pipeline(self.planner_prompt, self.writer_prompt, self.reviewer_prompt, self.top_k, question)
        if question in self.replay:
            observations = trace.node(self.replay[question], name="replayed_observations")
        else:
            observations = self.search(self.plan(self.planner_prompt, question), self.top_k)
        note = self.write(self.writer_prompt, question, observations)
        return self.review(self.reviewer_prompt, note, observations)

    def freeze_observations(self, questions: List[str]) -> None:
        """Record the specialists' observations for these questions (context replay)."""
        for q in questions:
            plan = plan_step(self.llm, self.planner_prompt.data, q)
            self.replay[q] = search_step(self.corpus, plan, self.top_k.data)

    def prompts(self) -> Dict[str, Any]:
        return {"planner_prompt": self.planner_prompt.data, "writer_prompt": self.writer_prompt.data,
                "reviewer_prompt": self.reviewer_prompt.data, "top_k": self.top_k.data}
