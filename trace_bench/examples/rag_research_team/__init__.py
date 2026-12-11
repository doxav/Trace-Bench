"""internal:rag_research_team - the RAG mini-project's research team as a Trace-Bench task.

A planner, three search specialists (articles, patents, references), a writer and
a reviewer answer cross-corpus research questions with a cited note. 18 cases
(6 train / 6 validate / 6 test) come with expected sources and facts checked
against the documents. See ``agent.py`` (the team), ``metrics.py`` (scoring),
``sim.py`` (offline stand-ins) and ``corpus.py`` (data and tools).

eval_kwargs:

* ``data_dir``: the kit's ``data/`` folder (default: ``TRACE_BENCH_RAG_DATA``
  or a cached clone of the kit at a pinned commit);
* ``top_k`` (2), ``trace_strategy`` (``fine`` | ``coarse``), ``prompts`` (dict);
* ``objective_mode``: ``scalar`` (default), ``weighted`` or ``pareto`` over
  the guide's metrics (``objective_weights``, ``objective_minimize``);
* ``replay_observations``: record the specialists' observations once and
  replay them (writer-focused search, as the assignment recommends);
* ``include_test``: the test split is sealed (empty) by default; open it
  once, after the configuration is frozen.

In ``mode: stub`` the runner uses the task's own offline stand-ins
(``stub_llm``, ``stub_optimizer_llm``, ``stub_proposer``), so optimisation
is visible without any API key.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from trace_bench.llm import with_openrouter_reasoning

from .agent import PROMPTS, ResearchTeam, run_pipeline
from .corpus import load_corpus
from .metrics import METRICS, NoteGuide, score_note
from .sim import AgentStub, OptimizerStub, make_dummy_llm, propose_edit

CASES_FILE = Path(__file__).with_name("cases.json")
OBJECTIVE = (
    "Improve the research team so that its note states every expected fact in a sentence that cites "
    "a document of the corpus with the exact tag format, without inventing citations, and stays short."
)

__all__ = ["build_trace_problem", "load_cases", "ResearchTeam", "NoteGuide", "PROMPTS", "run_pipeline",
           "score_note", "stub_proposer", "objective_config"]


def load_cases(split: Optional[str] = None) -> List[Dict[str, Any]]:
    cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))["cases"]
    return [c for c in cases if split is None or c["split"] == split]


def _dataset(cases: List[Dict[str, Any]]) -> Dict[str, List[Any]]:
    return {"inputs": [c["question"] for c in cases], "infos": cases}


def stub_proposer(candidate: Any, *args: Any, **kwargs: Any) -> Any:
    """GEPA / optimize_anything proposer stand-in: one rule-based edit from the feedback it is given."""
    texts: List[str] = []

    def collect(x: Any) -> None:
        if isinstance(x, str):
            texts.append(x)
        elif isinstance(x, dict):
            for v in x.values():
                collect(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                collect(v)

    collect(args)
    collect(kwargs)
    if not isinstance(candidate, dict):
        return candidate
    params = {k: (int(v) if isinstance(v, str) and v.strip().isdigit() else v) for k, v in candidate.items()}
    edit = propose_edit(params, "\n".join(texts))
    return {**candidate, **{k: (str(v) if isinstance(candidate.get(k), str) else v) for k, v in edit.items()}}


DEFAULT_WEIGHTS = {"supported_coverage": 1.0, "citation_validity": 0.5, "words": 0.002}


def task_contract(corpus: Any):
    """Generic architectures write the note from the specialists' searches, used as tools."""
    from trace_bench.architectures import TaskContract

    def search(kind: str):
        return lambda query: "\n".join(f"{o['cite']} {' '.join(o['text'].split())[:400]}"
                                        for o in corpus.search(kind, query, 2))

    return TaskContract(instruction=PROMPTS["writer_prompt"], parse=str.strip,
                        tools={kind: search(kind) for kind in ("articles", "patents", "references")},
                        description="cited research note; tools: the three specialists' searches")


def objective_config(mode: str = "scalar", weights: Optional[Dict[str, float]] = None,
                     minimize: Optional[List[str]] = None):
    """``None`` for the scalar score, else an ObjectiveConfig over the guide's metrics."""
    if mode == "scalar":
        return None
    from opto.trainer.objectives import ObjectiveConfig

    return ObjectiveConfig(mode=mode, weights=dict(weights or DEFAULT_WEIGHTS),
                           minimize=frozenset(minimize if minimize is not None else ["words"]))


def build_trace_problem(
    data_dir: Optional[str] = None,
    top_k: int = 2,
    trace_strategy: str = "fine",
    prompts: Optional[Dict[str, str]] = None,
    objective_mode: str = "scalar",
    objective_weights: Optional[Dict[str, float]] = None,
    objective_minimize: Optional[List[str]] = None,
    replay_observations: bool = False,
    include_test: bool = False,
    agent_model: Optional[str] = None,
    **_ignored: Any,
) -> Dict[str, Any]:
    corpus = load_corpus(data_dir)
    from opto.utils.llm import LLM

    if agent_model:
        llm = LLM(backend="LiteLLM", model=agent_model)
    else:
        try:
            llm = LLM()
        except Exception:  # no backend configured: stub mode still works
            llm = None
    if llm is not None:
        llm = with_openrouter_reasoning(llm, agent_model or getattr(llm, "model_name", "") or "", "none")
    team = ResearchTeam(corpus, llm=llm, prompts=prompts, top_k=int(top_k), trace_strategy=trace_strategy)
    train, val, test = load_cases("train"), load_cases("validate"), load_cases("test")
    if replay_observations:
        stub = make_dummy_llm(AgentStub())
        team.llm, real = stub, team.llm
        team.freeze_observations([c["question"] for c in train + val])
        team.llm = real
    bundle: Dict[str, Any] = {
        "param": team,
        "guide": NoteGuide(corpus),
        "train_dataset": _dataset(train),
        "validate_dataset": _dataset(val),
        "test_dataset": _dataset(test if include_test else []),
        "optimizer_kwargs": {"objective": OBJECTIVE, "memory_size": 5},
        "metadata": {"benchmark": "internal", "entry": "ResearchTeam", "corpus_commit": "ecdac90",
                     "metrics": list(METRICS)},
        "stub_llm": make_dummy_llm(AgentStub()),
        "stub_optimizer_llm": make_dummy_llm(OptimizerStub()),
        "stub_proposer": stub_proposer,
        "task_contract": task_contract(corpus),
    }
    cfg = objective_config(objective_mode, objective_weights, objective_minimize)
    if cfg is not None:
        bundle["objective_config"] = cfg
    return bundle
