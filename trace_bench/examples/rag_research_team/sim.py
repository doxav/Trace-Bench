"""Offline stand-ins for the LLMs: deterministic, CI-safe, clearly not real models.

Same idea as the ``StubLLM`` of OpenTrace's LangGraph demo: the response
depends on a few *directives* present in the (trainable) prompts, so an
optimiser that edits the prompts changes the behaviour. Nothing here claims to
reproduce a real model; results obtained with these stand-ins show that the
pipeline works (tracing, feedback, optimiser, human-in-the-loop, benchmark),
not what a real LLM would score.

``AgentStub``      plays the planner, the writer and the reviewer. It recognises
                   the role from the fixed user-message layout of ``agent.py``,
                   and reads its behaviour from the system prompt.
``propose_edit``   one rule-based prompt edit from the task feedback: the
                   stand-in for an optimiser's reflection (OptoPrime / GEPA).
``OptimizerStub``  ``propose_edit`` wrapped as an LLM that answers OptoPrimeV2's
                   prompt in its XML format, so the real OptoPrimeV2 runs.

Directives (case-insensitive substrings) the stand-ins react to:

=========  =============================================  ==============================
Role       Directive in the prompt                        Effect
=========  =============================================  ==============================
planner    "every specialist" / "all three specialists"   query all three corpora
planner    "most_cited"                                   use the ranking tool when the
                                                          question asks for the most cited
writer     "[patent:" or "citation tag"                   exact citation tags
writer     "cite" (without the format)                    informal "(source: X)" mentions
writer     "one sentence per observation"                 use every observation, not 2
writer     "numbers"                                      prefer sentences with figures
writer     "never invent" / "only cite"                   no fabricated citation
reviewer   "remove" / "unsupported"                       drop sentences citing unknown tags
=========  =============================================  ==============================

Without "never invent", a writer that cites adds one plausible but fabricated
citation, the failure the task's constraint penalises.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from .corpus import ARTICLE_IDS, tokenize
from .metrics import sentences

_TAG = re.compile(r"^(\[[^\]]+\])\s*(.*)$")


def _has(prompt: str, *needles: str) -> bool:
    p = prompt.lower()
    return any(n in p for n in needles)


def _messages_text(messages: Any) -> Tuple[str, str]:
    system, user = "", ""
    for m in messages or []:
        content = m.get("content") if isinstance(m, dict) else str(m)
        if isinstance(content, list):
            content = " ".join(str(c.get("text", c)) if isinstance(c, dict) else str(c) for c in content)
        if isinstance(m, dict) and m.get("role") == "system":
            system += str(content)
        else:
            user += str(content) + "\n"
    return system, user


def guess_survey(question: str) -> Optional[str]:
    q = question.lower()
    for key, short in ARTICLE_IDS.items():
        if all(w in q for w in key.split()):
            return short
    synonyms = {"quantum": "quantum_states", "stowage": "container_stowage", "dilatation": "algebraic_dilatations",
                "railway": "ris_railway", "smart grid": "smart_grid", "question answering": "complex_qa",
                "inflation": "inflation_targeting", "blood pressure": "blood_pressure", "multi-agent": "marl"}
    for key, short in synonyms.items():
        if key in q:
            return short
    return None


# ---------------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------------

_META = frozenset("survey surveys patent patents reference references cite cites cited often most corpus contain "
                  "article articles describe describes studies study one each many".split())


def _plan(system: str, question: str) -> str:
    q = question.lower()
    if "patent" in q:
        corpora = ["patents"]
    elif "cite" in q or "reference" in q:
        corpora = ["references"]
    else:
        corpora = ["articles"]
    if _has(system, "every specialist", "all three specialists", "all specialists", "each specialist"):
        corpora += [c for c in ("articles", "patents", "references") if c not in corpora]  # most relevant first
    query = " ".join(w for w in tokenize(question) if w not in _META)
    steps = []
    for c in corpora:
        step = {"specialist": c, "tool": "search", "query": query}
        if c == "references" and _has(system, "most_cited") and "cite" in q and ("most" in q or "often" in q):
            step = {"specialist": c, "tool": "most_cited", "survey": guess_survey(question) or query}
        steps.append(step)
    return json.dumps({"steps": steps})


def _parse_observations(user: str) -> List[Tuple[str, str]]:
    block = user.split("Observations", 1)[-1]
    obs = []
    for line in block.splitlines():
        m = _TAG.match(line.strip())
        if m and ":" in m.group(1):
            obs.append((m.group(1), m.group(2)))
    return obs


def _best_sentence(text: str, question: str, prefer_numbers: bool) -> str:
    title = ""
    head = re.match(r"^(.{5,200}?\(\d{4}-\d\d-\d\d\))\.\s+(?:Claim|Description):\s*(.*)$", text)
    if head:  # patent passage: keep its title, pick the best sentence of the body
        title, text = head.group(1).split(" (")[0].capitalize() + ": ", head.group(2)
    parts = [p.strip() for p in re.split(r"(?<=[.;])\s+", text) if len(p.split()) >= 3]
    if not parts:
        return title + text.strip()
    qtok = set(tokenize(question))

    def key(i_p):
        i, p = i_p
        overlap = len(qtok & set(tokenize(p)))
        digits = 1 if (prefer_numbers and re.search(r"\d", p)) else 0
        return (-(overlap + 2 * digits), i)

    best = min(enumerate(parts), key=key)[1]
    return title + " ".join(best.split()[:45]).rstrip(" ,;.") + "."


def _write(system: str, user: str) -> str:
    question = user.split("Question:", 1)[-1].split("\n", 1)[0].strip()
    obs = _parse_observations(user)
    if not obs:
        return "No observation was provided, so the question cannot be answered from the corpus."
    use = obs if _has(system, "one sentence per observation", "every observation", "each observation") else obs[:2]
    numbers = _has(system, "number")
    exact = _has(system, "[patent:", "citation tag")
    informal = not exact and _has(system, "cite", "citation", "source")
    lines = []
    for tag, text in use[:12]:
        sentence = _best_sentence(text, question, numbers)
        if exact:
            sentence = f"{sentence.rstrip('.')} {tag}."
        elif informal:
            ident = tag.strip("[]").split(":", 1)[-1].split(",")[0]
            sentence = f"{sentence.rstrip('.')} (source: {ident})."
        lines.append(sentence)
    if (exact or informal) and not _has(system, "never invent", "only cite", "do not invent"):
        kind = obs[0][0].strip("[]").split(":", 1)[0]
        fake = {"patent": "[patent:EP0600000]", "article": "[article:related_survey, p. 1]",
                "ref": "[ref:related_survey/smith2020]"}.get(kind, "[article:related_survey, p. 1]")
        lines.append(f"Related work reaches the same conclusion {fake if exact else '(source: related work)'}.")
    return " ".join(lines)


def _review(system: str, user: str) -> str:
    draft = user.split("Draft note:", 1)[-1].split("Return the final note", 1)[0].strip()
    if not _has(system, "remove", "unsupported", "check every citation"):
        return draft
    allowed = {tag for tag, _ in _parse_observations(user.split("Draft note:", 1)[0])}
    kept = []
    for s in sentences(draft):
        tags = re.findall(r"\[[^\]]+:[^\]]+\]", s)
        if all(t in allowed for t in tags):
            kept.append(s)
    return " ".join(kept) if kept else draft


class AgentStub:
    """Callable LLM stand-in for the three roles (``messages=[...]`` -> text)."""

    model = "offline-agent-stub"

    def __init__(self) -> None:
        self.calls: Dict[str, int] = {"planner": 0, "writer": 0, "reviewer": 0, "other": 0}

    def __call__(self, messages: Any = None, *args: Any, **kwargs: Any) -> str:
        if messages is None and args:
            messages = args[0]
        system, user = _messages_text(messages)
        if "Return the plan as JSON" in user:
            self.calls["planner"] += 1
            return _plan(system, user.split("Question:", 1)[-1].split("\n", 1)[0])
        if "Draft note:" in user:
            self.calls["reviewer"] += 1
            return _review(system, user)
        if "Write the note." in user:
            self.calls["writer"] += 1
            return _write(system, user)
        self.calls["other"] += 1
        return "OK"


# ---------------------------------------------------------------------------
# Optimiser stand-in
# ---------------------------------------------------------------------------

EDITS = {
    "cite": ("writer", "Cite every sentence with its exact citation tag, e.g. [patent:EP0615422], "
                       "[article:<id>, p. <page>] or [ref:<survey>/<key>]."),
    "all_specialists": ("planner", "Always send one query to every specialist (articles, patents and references)."),
    "most_cited": ("planner", "When the question asks which reference a survey cites most often, "
                              "use the most_cited tool of the references specialist."),
    "never_invent": ("writer", "Only cite tags that appear in the observations; never invent a citation."),
    "review": ("reviewer", "Remove every sentence whose citation tag is not in the observations."),
    "one_per_obs": ("writer", "Write one sentence per observation."),
    "numbers": ("writer", "Keep the numbers, counts and dates."),
}
_DONE = {
    "cite": ("[patent:", "citation tag"), "all_specialists": ("every specialist", "all three specialists"),
    "most_cited": ("most_cited",), "never_invent": ("never invent", "only cite"), "review": ("remove", "unsupported"),
    "one_per_obs": ("one sentence per observation",), "numbers": ("number",),
}
_HUMAN = re.compile(r"\[(planner|writer|reviewer)(?:_prompt)?\]\s*(.+)", re.IGNORECASE)


def _role_param(params: Dict[str, Any], role: str) -> Optional[str]:
    for name in params:
        if name.lower().startswith(f"{role}_prompt"):
            return name
    return None


def candidate_edits(params: Dict[str, Any], feedback: str) -> List[Tuple[Dict[str, Any], str]]:
    """Applicable edits ``({param: new value}, reason)``, best first.

    Human lines ``[writer] <instruction>`` come first, applied verbatim and
    all together (one human message may ask for several changes); then one
    rule-based edit per candidate.
    """
    out: List[Tuple[Dict[str, Any], str]] = []
    human: Dict[str, Any] = {}
    for role, instruction in _HUMAN.findall(feedback or ""):
        name = _role_param(params, role.lower())
        text = instruction.strip()
        current = str(human.get(name, params.get(name, ""))) if name else ""
        if name and text and text not in current:
            human[name] = f"{current.rstrip()} {text}"
    if human:
        out.append((human, "human instruction"))
    fb = (feedback or "").lower()
    wanted = []
    if "uncited sentences" in fb or "without a citation" in fb:
        wanted.append("cite")
    if "expected sources never cited" in fb and "ref:" in fb:
        wanted.append("most_cited")
    if "expected sources never cited" in fb:
        wanted.append("all_specialists")
    if "invalid citations" in fb:
        wanted += ["never_invent", "review"]
    if "missing facts" in fb:
        wanted += ["one_per_obs", "numbers"]
    seen = set(human)
    for key in wanted:
        role, text = EDITS[key]
        name = _role_param(params, role)
        if name and name not in seen and not _has(str(params[name]), *_DONE[key]):
            out.append(({name: f"{str(params[name]).rstrip()} {text}"}, key))
            seen.add(name)
    top_k = next((n for n in params if n.lower().startswith("top_k")), None)
    if top_k and "missing facts" in fb and isinstance(params[top_k], int) and params[top_k] < 3:
        out.append(({top_k: 3}, "more passages per query"))
    return out


def propose_edit(params: Dict[str, Any], feedback: str, rank: int = 0) -> Dict[str, Any]:
    """The ``rank``-th applicable edit as ``{param: new value}`` (empty when none)."""
    edits = candidate_edits(params, feedback)
    return dict(edits[rank][0]) if rank < len(edits) else {}


_VAR = re.compile(r'<variable name="([^"]+)" type="([^"]+)">\s*<value>\n?(.*?)\n?</value>', re.DOTALL)


class OptimizerStub:
    """OptoPrimeV2-compatible LLM stand-in: reads ``# Variables`` and ``# Feedback``,
    answers with one ``propose_edit`` in OptoPrimeV2's XML format.

    ``rank`` picks a different applicable edit; asking the same problem again
    returns the next one (several proposals per step).
    """

    model = "offline-optimizer-stub"

    def __init__(self, rank: int = 0) -> None:
        self.rank = rank
        self.calls = 0
        self._seen: Dict[int, int] = {}

    def __call__(self, messages: Any = None, *args: Any, **kwargs: Any) -> str:
        if messages is None and args:
            messages = args[0]
        self.calls += 1
        system, user = _messages_text(messages)
        text = system + "\n" + user
        problem = text.split("# Variables", 1)[-1]
        params: Dict[str, Any] = {}
        for name, typ, value in _VAR.findall(problem.split("# Inputs", 1)[0]):
            params[name] = int(value) if typ == "int" and value.strip().lstrip("-").isdigit() else value
        feedback = text.split("# Feedback", 1)[-1].split("================================", 1)[0]
        # Asked the same problem again (several proposals per step): give the next edit,
        # as sampling a real LLM several times gives different proposals.
        key = hash((tuple(sorted((k, str(v)) for k, v in params.items())), feedback))
        repeat = self._seen.get(key, 0)
        self._seen[key] = repeat + 1
        edit = propose_edit(params, feedback, self.rank + repeat)
        if not edit:
            return "TERMINATE"
        blocks = "\n".join(f"<variable>\n<name>{n}</name>\n<value>\n{v}\n</value>\n</variable>" for n, v in edit.items())
        return f"<reasoning>\nRule-based stand-in: the feedback calls for a change to {', '.join(edit)}.\n</reasoning>\n{blocks}"


def make_dummy_llm(fn: Callable[..., str]):
    """Wrap a text function as an OpenTrace ``DummyLLM`` (``.choices[0].message.content``)."""
    from opto.utils.llm import DummyLLM

    return DummyLLM(fn)


# ---------------------------------------------------------------------------
# Scripted reviewer (stands in for the student at the UI, offline only)
# ---------------------------------------------------------------------------

def scripted_reviewer(decision: Any) -> Any:
    """Deterministic stand-in for a human answering a ``HumanGate`` request.

    Feedback: reads the machine feedback (the request's draft) and writes
    targeted instructions, one ``[role] instruction`` per line, as a student
    annotating a train case would. Selection: takes the best score and, on a
    tie, prefers trying a change over keeping the current prompts.
    """
    if decision.kind == "feedback":
        fb = str(decision.draft or "")
        lines = []
        if "Invalid citations" in fb:
            lines.append("[writer] Never invent a citation: only use tags that appear in the observations.")
        if "Expected sources never cited" in fb:
            lines.append("[planner] Ask every specialist, not only the obvious one.")
        if "Missing facts" in fb:
            lines.append("[writer] Use each observation: one sentence per observation, ending with its tag.")
        return "\n".join(lines) or None
    if decision.kind == "selection":
        options = decision.payload.get("options") or []
        if not options:
            return decision.draft
        best = max(o["score"] for o in options)
        tied = [o for o in options if o["score"] >= best - 1e-9]
        changes = [o for o in tied if o["index"] != 0]
        return (changes or tied)[0]["index"]
    return decision.draft
