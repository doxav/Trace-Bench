"""Shared offline sweep over Trace-Bench task bundles for generic-behaviour tests.

``iter_bundles()`` yields ``(task_id, bundle)`` for every task that loads
offline in this environment:

* every discoverable ``llm4ad:``, ``internal:``, ``trace_examples:`` task
  whose optional dependencies are installed;
* every ``hf:`` task, with the HuggingFace download replaced by deterministic
  synthetic rows (same task module, guide, agent and split logic; only the
  rows are fake). This keeps the QA-shaped tasks in the sweep when the hub is
  unreachable.

Scope: ``TRACE_BENCH_SWEEP=all`` sweeps every task; the default is a fast
representative subset (all internal/trace_examples/MO tasks, a few llm4ad
tasks, one hf task per task_type).
"""
from __future__ import annotations

import os
import re
import signal
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Tuple

os.environ.setdefault("TRACE_BENCH_RAG_DOWNLOAD", "0")  # sweeps never fetch task data
TASKS_ROOT = "benchmarks/LLM4AD/benchmark_tasks"
_SLOW = {"llm4ad:optimization/bp_2d_construct", "llm4ad:optimization/bp_1d_construct",
         "llm4ad:optimization/pymoo_moead", "llm4ad:optimization/tsp_gls_2O"}
_FAST_LLM4AD = {"llm4ad:optimization/knapsack_construct", "llm4ad:science_discovery/oscillator1",
                "llm4ad:circle_packing", "llm4ad:machine_learning/acrobot"}


def sweep_all() -> bool:
    return os.environ.get("TRACE_BENCH_SWEEP", "").lower() == "all"


def _synthetic_hf_tasks(cfg: Dict[str, Any], split: str, n: int):
    from benchmarks.hf_qa.common import HFQATask

    ttype = cfg.get("task_type", cfg.get("agent_class", "hfqa"))
    out = []
    for i in range(n):
        q = f"[{split}] In which year was landmark number {i} of town {i % 7} opened?"
        ctx = f"Landmark {i} of town {i % 7} opened in {1900 + i}. It is near river R{i}."
        ans = str(1900 + i)
        meta: Dict[str, Any] = {"aliases": [ans]}
        if ttype == "mcqa":
            meta.update(gold_label="A", gold_text=ans)
            ans = "A"
        if ttype == "code_exec":
            meta.update(entry_point=f"f{i}", setup="", test=f"assert f{i}() == {i}")
            q = f"[{split}] Write a function f{i}() returning {i}."
            ans, ctx = f"f{i}", ""
        if ttype == "gsm8k":
            q, ans = f"[{split}] What is {i} + {i + 1}?", str(2 * i + 1)
        out.append(HFQATask(question=q, context=ctx, answer=ans, meta=meta))
    return out


@contextmanager
def offline_hf():
    """Patch the HF loader so ``hf:`` bundles build from synthetic rows."""
    import importlib

    from trace_bench.registry import ensure_hf_qa_importable

    ensure_hf_qa_importable()
    # The registry imports the loader as a top-level module; tests may import
    # it as a package module. Patch every copy.
    mods = []
    for name in ("hf_qa_loader", "benchmarks.hf_qa.hf_qa_loader"):
        try:
            mods.append(importlib.import_module(name))
        except Exception:
            pass
    saved = [(m, m._load_hf_data, m._DATASETS_AVAILABLE) for m in mods]
    for m in mods:
        m._load_hf_data = _synthetic_hf_tasks
        m._DATASETS_AVAILABLE = True
    try:
        yield
    finally:
        for m, load, avail in saved:
            m._load_hf_data, m._DATASETS_AVAILABLE = load, avail


class _Timeout(Exception):
    pass


@contextmanager
def time_limit(seconds: int):
    def _h(*_a):
        raise _Timeout()

    old = signal.signal(signal.SIGALRM, _h)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def task_ids() -> List[str]:
    from trace_bench.registry import discover_tasks

    ids = [t.id for t in discover_tasks(TASKS_ROOT) if not t.id.startswith(("veribench", "terminal_bench"))]
    if sweep_all():
        return [t for t in ids if t != "llm4ad:optimization/tsp_gls_2O"]
    keep, seen_types = [], set()
    for t in ids:
        if t.startswith(("internal:", "trace_examples:")) or t in _FAST_LLM4AD:
            keep.append(t)
        elif t.startswith("hf:"):
            base = t.split(":", 1)[1].split("/", 1)[0]
            if base not in seen_types:
                seen_types.add(base)
                keep.append(t)
    return keep


def _heal_gym_alias() -> None:
    """Undo a fake ``gym``/``gymnasium`` left in sys.modules by another test.

    tests/m2/test_gym_alias.py installs a bare ModuleType as ``gymnasium``;
    ``_ensure_gym_alias`` then aliases it to ``gym`` outside monkeypatch's
    bookkeeping, so later tests see a ``gym`` without ``make``.
    """
    import sys

    for name in ("gym", "gymnasium"):
        mod = sys.modules.get(name)
        if mod is not None and not hasattr(mod, "make"):
            del sys.modules[name]


def load_bundle(task_id: str, eval_kwargs: Dict[str, Any] | None = None):
    """Load and stub one bundle; returns None when it cannot load offline."""
    _heal_gym_alias()
    from trace_bench.registry import load_task_bundle
    from trace_bench.runner import _stub_bundle

    kwargs = dict(eval_kwargs or {})
    if task_id.startswith("hf:"):
        kwargs.setdefault("num_train", 3)
        kwargs.setdefault("num_validate", 2)
        kwargs.setdefault("num_test", 2)
    try:
        with offline_hf(), time_limit(60):
            b = load_task_bundle(task_id, TASKS_ROOT, eval_kwargs=kwargs)
    except (ImportError, ModuleNotFoundError, _Timeout, NotImplementedError, FileNotFoundError):
        return None  # FileNotFoundError: task data not available offline (e.g. internal:rag_research_team)
    except Exception as exc:  # dependency/runtime problems unrelated to the tested code
        if "ProxyError" in type(exc).__name__ or "DependencyNotInstalled" in type(exc).__name__:
            return None
        raise
    _stub_bundle(b, "stub")
    return b


def iter_bundles() -> Iterator[Tuple[str, Dict[str, Any]]]:
    for tid in task_ids():
        b = load_bundle(tid)
        if b is not None:
            yield tid, b


def first_example(bundle) -> Tuple[Any, Any]:
    ds = bundle["train_dataset"]
    infos = ds.get("infos") or ds.get("info") or [None]
    return ds["inputs"][0], infos[0]


_TIMING = re.compile(r"\b\d+(?:\.\d+)?(?:e-?\d+)?\s?(?:s|ms|sec|seconds)\b")


def normalize_feedback(text: Any) -> str:
    """Feedback with wall-clock timings removed (they differ between calls)."""
    return _TIMING.sub("<t>", str(text))
