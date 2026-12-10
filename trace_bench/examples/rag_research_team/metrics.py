"""Scoring a research note: citations, fact coverage, sources, cost.

Deterministic proxies, documented as such. They are not ground truth: a fact
present in a cited sentence is not proof that the citation supports it, and a
paraphrase without the expected words is missed. Read the final notes against
the sources (the notebook shows them side by side).

Main criterion (the task's scalar score): *supported fact coverage*, the share
of expected facts stated in a sentence that carries a citation to a document of
the corpus. Constraint: no invalid citation (a tag in the right format that
points to no document); each one halves the score.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from opto.trainer.guide import Guide

CITATION = re.compile(r"\[(article|patent|brevet|ref|réf)\s*:\s*([^\]]+)\]", re.IGNORECASE)
_KIND = {"brevet": "patent", "réf": "ref"}
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[\x00])")


def normalize(text: str) -> str:
    text = CITATION.sub(" ", str(text)).lower()
    return " " + re.sub(r"[^a-z0-9]+", " ", text).strip() + " "


def mentions(text_norm: str, alias: str) -> bool:
    """Whole-word, case- and punctuation-insensitive phrase match."""
    a = normalize(alias).strip()
    return bool(a) and f" {a} " in text_norm


def citations(text: str) -> List[Tuple[str, str]]:
    return [(_KIND.get(k.lower(), k.lower()), v.strip()) for k, v in CITATION.findall(str(text))]


def source_key(kind: str, ident: str) -> str:
    ident = ident.strip()
    if kind == "article":
        ident = ident.split(",")[0].strip()
    if kind == "patent":
        ident = ident.replace(" ", "").upper()
    return f"{kind}:{ident}"


def sentences(note: str) -> List[str]:
    """Sentences of a note, one per line item; a citation such as ``[article:x, p. 3]`` never splits."""
    parts = []
    for line in str(note).splitlines():
        line = line.strip(" -*\t")
        if not line:
            continue
        tags: List[str] = []
        masked = re.sub(r"\[[^\]]*\]", lambda m: tags.append(m.group(0)) or f"\x00{len(tags) - 1}\x00", line)
        for s in _SENT.split(masked):
            s = re.sub(r"\x00(\d+)\x00", lambda m: tags[int(m.group(1))], s).strip()
            if s:
                parts.append(s)
    return parts


def score_note(note: str, case: Dict[str, Any], corpus: Any) -> Dict[str, Any]:
    """All measurements for one note. ``corpus.valid_citation(kind, id)`` decides validity."""
    sents = sentences(note)
    cited_sents, uncited, invalid, cited_sources = [], [], [], set()
    for s in sents:
        cs = citations(s)
        if not cs:
            uncited.append(s)
            continue
        ok = [c for c in cs if corpus.valid_citation(*c)]
        invalid += [f"[{k}:{v}]" for k, v in cs if (k, v) not in ok]
        if ok:
            cited_sents.append(s)
            cited_sources |= {source_key(*c) for c in ok}
    all_norm, cited_norm = normalize(note), normalize(" ".join(cited_sents))
    facts = case.get("facts") or []
    present = [f for f in facts if any(mentions(all_norm, a) for a in f["any"])]
    supported = [f for f in present if any(mentions(cited_norm, a) for a in f["any"])]
    expected = [source_key(*s.split(":", 1)) for s in case.get("sources") or []]
    n_cit = sum(len(citations(s)) for s in sents)
    coverage = len(supported) / len(facts) if facts else 0.0
    return {
        "score": coverage * (0.5 ** len(invalid)),
        "supported_coverage": coverage,
        "fact_coverage": len(present) / len(facts) if facts else 0.0,
        "citation_validity": (n_cit - len(invalid)) / n_cit if n_cit else 0.0,
        "cited_ratio": (len(sents) - len(uncited)) / len(sents) if sents else 0.0,
        "source_recall": sum(e in cited_sources for e in expected) / len(expected) if expected else 0.0,
        "words": float(len(str(note).split())),
        "invalid_citations": invalid,
        "missing_facts": [f["text"] for f in facts if f not in present],
        "unsupported_facts": [f["text"] for f in present if f not in supported],
        "missing_sources": [e for e in expected if e not in cited_sources],
        "uncited_sentences": len(uncited),
        "n_sentences": len(sents),
    }


def feedback_text(m: Dict[str, Any], n_facts: int) -> str:
    """Actionable, task-level feedback for an optimiser or a human reviewer."""
    lines = [f"Score {m['score']:.2f}: {round(m['supported_coverage'] * n_facts)}/{n_facts} expected facts stated "
             f"in a cited sentence" + (f"; halved {len(m['invalid_citations'])} time(s) for invalid citations." if m["invalid_citations"] else ".")]
    if m["missing_facts"]:
        lines.append("Missing facts: " + "; ".join(m["missing_facts"]) + ".")
    if m["unsupported_facts"]:
        lines.append("Facts stated without a citation: " + "; ".join(m["unsupported_facts"]) + ".")
    if m["missing_sources"]:
        lines.append("Expected sources never cited: " + ", ".join(m["missing_sources"]) + ".")
    if m["uncited_sentences"]:
        lines.append(f"Uncited sentences: {m['uncited_sentences']} of {m['n_sentences']} "
                     "(citations must use [article:<id>, p. <page>], [patent:<number>] or [ref:<survey>/<key>]).")
    if m["invalid_citations"]:
        lines.append("Invalid citations (no such document): " + ", ".join(m["invalid_citations"]) + ".")
    if len(lines) == 1:
        lines.append("All expected facts are stated with valid citations.")
    return "\n".join(lines)


METRICS = ("supported_coverage", "fact_coverage", "citation_validity", "cited_ratio", "source_recall", "words")


class NoteGuide(Guide):
    """Trace-Bench guide: ``(score, feedback)`` and ``get_score_dict`` for multi-objective trainers."""

    def __init__(self, corpus: Any) -> None:
        super().__init__()
        self.corpus = corpus

    def _measure(self, response: Any, info: Dict[str, Any]) -> Dict[str, Any]:
        return score_note(getattr(response, "data", response), info, self.corpus)

    def get_feedback(self, task: Any, response: Any, info: Dict[str, Any], **kwargs: Any):
        m = self._measure(response, info)
        return m["score"], feedback_text(m, len(info.get("facts") or []))

    def get_score_dict(self, task: Any, response: Any, info: Dict[str, Any], **kwargs: Any) -> Dict[str, float]:
        m = self._measure(response, info)
        return {k: float(m[k]) for k in METRICS}


def verify_cases(cases: Sequence[Dict[str, Any]], corpus: Any) -> List[str]:
    """Problems with the cases: unknown sources, or a fact no source mentions."""
    problems = []
    for case in cases:
        texts = []
        for src in case["sources"]:
            kind, ident = src.split(":", 1)
            if not corpus.valid_citation(kind, ident):
                problems.append(f"{case['id']}: unknown source {src}")
                continue
            texts.append(corpus.document_text(kind, ident))
        norm = normalize(" ".join(texts))
        for f in case["facts"]:
            if not any(mentions(norm, a) for a in f["any"]):
                problems.append(f"{case['id']}: no source mentions any of {f['any']}")
    return problems
