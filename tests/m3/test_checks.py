"""Split overlap, candidate validators and metric sanity: planted cases + every task."""
from __future__ import annotations

from dataclasses import dataclass

import pytest

from trace_bench.checks import (
    check_split_overlap,
    detect_answer_leakage,
    detect_parse_residue,
    fingerprint,
    metric_sanity_check,
    reference_texts,
    validate_candidate,
)
from trace_bench.runner import _snapshot_model_state

from . import _sweep

np = pytest.importorskip("numpy")


@dataclass
class _Task:
    question: str
    context: str = ""
    answer: str = ""


# ------------------------------------------------------------------ fingerprints / overlap
def test_fingerprint_normalisation_and_odd_types():
    assert fingerprint("What  is X?\n") == fingerprint("what is x?")
    assert fingerprint({"b": 1, "a": [1, 2]}) == fingerprint({"a": [1, 2], "b": 1})
    assert fingerprint(_Task("Q", "c")) == fingerprint(_Task("q ", "C"))
    assert fingerprint(np.array([1, 2])) == fingerprint([1, 2])
    assert fingerprint(float("nan")) == fingerprint(float("nan"))
    for odd in (None, b"x", {1, 2}, object, lambda: 0, {"k": {"deep": [{"x": None}]}}):
        assert isinstance(fingerprint(odd), str)


def test_planted_overlap_and_duplicates():
    tr = ["What is 2+2?", "Capital of France?", "dup", "dup"]
    bundle = {"train_dataset": {"inputs": tr, "infos": [0] * 4},
              "validate_dataset": {"inputs": ["other"], "infos": [0]},
              "test_dataset": {"inputs": ["capital of  FRANCE?", "new"], "infos": [0, 0]}}
    r = check_split_overlap(bundle)
    assert r["ok"] is False and r["overlaps"] == {"train/test": {"count": 1, "pairs": [[1, 0]]}}
    assert r["duplicates"] == {"train": 1} and r["sizes"] == {"train": 4, "validate": 1, "test": 2}
    # key= restricts identity to the question of a structured input
    b2 = {"train_dataset": {"inputs": [_Task("Q1", "ctx A")], "infos": [0]},
          "test_dataset": {"inputs": [_Task("Q1", "ctx B")], "infos": [0]}}
    assert check_split_overlap(b2)["ok"] is True
    assert check_split_overlap(b2, key=lambda t: t.question)["ok"] is False
    assert check_split_overlap({})["ok"] is True


# ------------------------------------------------------------------ candidate validators
def test_parse_residue_student_case():
    """The G1 case: another parameter's key leaked into a prompt."""
    init = {"WRITER_PROMPT0": "Write an answer.", "REVIEWER_PROMPT0": "Review it."}
    cand = {"WRITER_PROMPT0": 'Write a precise answer.", "REVIEWER_PROMPT0": "Check facts',
            "REVIEWER_PROMPT0": "Review it."}
    issues = detect_parse_residue(init, cand)
    assert issues == [{"check": "parse_residue", "param": "WRITER_PROMPT0", "tokens": ["REVIEWER_PROMPT0"]}]


def test_parse_residue_optimizer_keys_and_no_false_positive():
    init = {"p:0": 'Return JSON like {"answer": ...}.'}  # legit JSON in the initial prompt
    same_kind = {"p:0": 'Return JSON like {"answer": ...}. Be brief.'}
    leaked = {"p:0": 'Be brief. "suggestion": {"p": "x"}'}
    assert detect_parse_residue(init, same_kind) == []
    assert detect_parse_residue(init, leaked)[0]["tokens"] == ["suggestion"]
    assert detect_parse_residue({"x": 1}, {"x": 2, "y": None}) == []


def test_answer_leakage_long_and_short():
    init = {"p": "Answer the question."}
    refs = ["The Treaty of Westphalia", "1900", "1901", "1902", "yes"]
    long_leak = {"p": "Answer the question. Hint: the treaty of westphalia is often right."}
    one_short = {"p": "Answer the question. Years look like 1900."}
    many_short = {"p": "Answer the question. Likely answers: 1900, 1901 or 1902."}
    assert detect_answer_leakage(init, long_leak, refs)[0]["long_answers"] == ["the treaty of westphalia"]
    assert detect_answer_leakage(init, one_short, refs) == []  # one short coincidence is not leakage
    assert detect_answer_leakage(init, many_short, refs)[0]["short_answers"] == ["1900", "1901", "1902"]
    assert detect_answer_leakage({"p": "yes 1900 1901 1902"}, {"p": "yes 1900 1901 1902"}, refs) == []  # not new


def test_reference_texts_shapes():
    assert reference_texts("Paris") == ["Paris"]
    assert reference_texts(42) == ["42"]
    assert reference_texts({"answer": "a", "aliases": ["a", "b"]}) == ["a", "b"]
    assert reference_texts(_Task("q", answer="z")) == ["z"]
    assert reference_texts(None) == [] and reference_texts(True) == []


# ------------------------------------------------------------------ metric sanity
class _ExactGuide:
    def __call__(self, task, response, info):
        return float(str(response).strip().lower() == str(info).lower()), ""


class _LexicalCoverageGuide:
    """G5-style: share of reference tokens found in the response, threshold 0.6."""

    def __call__(self, task, response, info):
        ref = set(str(info).lower().split())
        got = set(str(response).lower().split())
        cov = len(ref & got) / max(1, len(ref))
        return float(cov >= 0.6), ""


class _CrashOnEmpty(_ExactGuide):
    def __call__(self, task, response, info):
        if not response:
            raise ValueError("empty response")
        return super().__call__(task, response, info)


def _qa_bundle(guide):
    qs = [f"Which river crosses city {i} in the north region?" for i in range(5)]
    refs = [f"river {i} north region" for i in range(5)]
    return {"guide": guide, "train_dataset": {"inputs": qs, "infos": refs}}


def test_exact_match_passes_lexical_coverage_is_flagged():
    ok = metric_sanity_check(_qa_bundle(_ExactGuide()))
    assert ok["ok"] and ok["reference_mean"] == 1.0 and not ok["inconclusive"]
    bad = metric_sanity_check(_qa_bundle(_LexicalCoverageGuide()))
    assert bad["flagged"] == ["echo_input"] and bad["probes"]["echo_input"]["relative_to_reference"] == 1.0


def test_guide_errors_are_reported_not_raised():
    r = metric_sanity_check(_qa_bundle(_CrashOnEmpty()))
    assert r["probes"]["empty"]["n"] == 0 and "ValueError" in r["errors"]["empty"][0] and r["ok"]


def test_no_reference_is_inconclusive():
    b = {"guide": _ExactGuide(), "train_dataset": {"inputs": ["x"], "infos": [None]}}
    r = metric_sanity_check(b)
    assert r["inconclusive"] and r["ok"] and r["n_reference"] == 0


# ------------------------------------------------------------------ every task
@pytest.mark.parametrize("task_id", _sweep.task_ids())
def test_checks_on_every_task(task_id):
    """No false positive on real tasks: splits disjoint, the initial state is a
    valid candidate of itself, metric check runs and flags nothing."""
    bundle = _sweep.load_bundle(task_id)
    if bundle is None:
        pytest.skip("task not loadable offline")
    ov = check_split_overlap(bundle)
    assert ov["ok"], ov
    snap = _snapshot_model_state(bundle["param"])
    assert validate_candidate(bundle, snap, snap) == []
    with _sweep.time_limit(300):
        ms = metric_sanity_check(bundle, n=3)
    assert ms["ok"], ms
    assert set(ms["probes"]) == {"empty", "dont_know", "echo_input"}


# ------------------------------------------------------------------ runner + CLI integration
def test_runner_stores_checks_and_cli(tmp_path, capsys):
    import json
    import os
    from pathlib import Path

    from trace_bench.cli import main
    from trace_bench.config import RunConfig
    from trace_bench.runner import BenchRunner

    os.chdir(Path(__file__).resolve().parents[2])
    cfg = RunConfig.from_dict({"runs_dir": str(tmp_path), "mode": "stub", "seeds": [1],
                               "tasks": [{"id": "internal:numeric_param"}], "trainers": [{"id": "NoOpTrainer"}]})
    s = BenchRunner(cfg).run()
    job = next((tmp_path / s.run_id / "jobs").iterdir())
    ev = json.loads((job / "artifacts" / "evaluation.json").read_text())
    assert ev["checks"]["split_overlap"]["ok"] is True and ev["checks"]["candidate_warnings"] == []
    assert json.loads((job / "job_meta.json").read_text())["warnings"] == []

    out = tmp_path / "report.json"
    rc = main(["check", "--task", "internal:numeric_param", "--task", "internal:code_param",
               "--json", str(out), "--strict"])
    assert rc == 0
    rep = json.loads(out.read_text())
    assert set(rep) == {"internal:numeric_param", "internal:code_param"}
    assert rep["internal:code_param"]["metric_sanity"]["ok"] is True
    assert "[ok] internal:numeric_param split" in capsys.readouterr().out
    assert main(["check", "--task", "internal:does_not_exist", "--strict"]) == 1
    assert main(["check", "--task", "internal:numeric_param", "--checks", "bogus"]) == 2
