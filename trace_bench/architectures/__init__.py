"""Swap a task's agent for a generic architecture, where the task allows it.

``eval_kwargs: {architecture: single_llm | harness | langgraph3}`` (default
``native``) is handled by :func:`trace_bench.registry.load_task_bundle`: the
task builds its bundle as usual, never sees the key, and the agent is replaced
by the pattern built from the task's contract (see ``contract.py``). Guide,
datasets and objective stay the task's own, so architectures are compared on
the same data and metric.

:func:`applicable_architectures` says, for one bundle, which architectures
apply and why the others do not; :func:`task_applicability`,
:func:`expand_task_entries` and :func:`applicability_markdown` serve the UI.
"""
from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from .contract import TaskContract, as_text, infer_contract, last_answer
from .patterns import Harness, LangGraph3, SingleLLM

__all__ = [
    "NATIVE", "ARCHITECTURES", "TaskContract", "Applicability", "as_text", "last_answer", "infer_contract",
    "architecture_names", "register_architecture", "applicable_architectures", "apply_architecture",
    "task_applicability", "expand_task_entries", "applicability_markdown",
]

NATIVE = "native"
ARCHITECTURES: Dict[str, type] = {"single_llm": SingleLLM, "harness": Harness, "langgraph3": LangGraph3}
_REQUIRES: Dict[str, Tuple[str, ...]] = {"langgraph3": ("langgraph",)}  # optional packages per architecture
# Offline stand-ins written for the native agent; they do not describe a generic architecture.
_NATIVE_ONLY_KEYS = ("stub_llm", "stub_optimizer_llm", "stub_proposer")


@dataclass(frozen=True)
class Applicability:
    ok: bool
    reason: str = ""
    source: str = ""  # "native" | "declared" | "inferred"
    contract: Optional[TaskContract] = field(default=None, repr=False, compare=False)


def architecture_names() -> List[str]:
    return [NATIVE, *ARCHITECTURES]


def register_architecture(name: str, cls: type, requires: Tuple[str, ...] = ()) -> None:
    """Add an architecture: ``cls(llm, contract)`` must be a Trace model (``parameters()``, ``__call__``);
    ``requires`` names optional packages it imports."""
    if not name or name == NATIVE:
        raise ValueError("architecture name must be non-empty and not 'native'")
    ARCHITECTURES[name] = cls
    _REQUIRES[name] = tuple(requires)


def _missing(name: str) -> str:
    absent = [m for m in _REQUIRES.get(name, ()) if importlib.util.find_spec(m) is None]
    return f"requires the {', '.join(absent)} package (pip install {' '.join(absent)})" if absent else ""


def applicable_architectures(bundle: Dict[str, Any]) -> Dict[str, Applicability]:
    """For each architecture name: whether it applies to this task bundle, and why not."""
    out = {NATIVE: Applicability(True, "", "native")}
    contract, source_or_reason = infer_contract(bundle)
    for name in ARCHITECTURES:
        if contract is None:
            out[name] = Applicability(False, source_or_reason)
        elif _missing(name):
            out[name] = Applicability(False, _missing(name))
        else:
            out[name] = Applicability(True, "", source_or_reason, contract)
    return out


def apply_architecture(bundle: Dict[str, Any], name: Optional[str]) -> Dict[str, Any]:
    """A new bundle whose ``param`` is architecture ``name``; everything else is the task's."""
    if name in (None, "", NATIVE):
        return bundle
    if name not in ARCHITECTURES:
        raise ValueError(f"unknown architecture {name!r}; choose from {architecture_names()}")
    verdict = applicable_architectures(bundle)[name]
    if not verdict.ok:
        raise ValueError(f"architecture {name!r} is not applicable to this task: {verdict.reason}")
    contract = verdict.contract
    llm = contract.llm if contract.llm is not None else getattr(bundle["param"], "llm", None)
    out = {k: v for k, v in bundle.items() if k not in _NATIVE_ONLY_KEYS}
    out["param"] = ARCHITECTURES[name](llm, contract)
    out["metadata"] = {**(bundle.get("metadata") or {}), "architecture": name, "architecture_contract": verdict.source}
    return out


# --------------------------------------------------------------------------- UI helpers

_TASK_CACHE: Dict[Tuple[str, str, str], Dict[str, Applicability]] = {}


def task_applicability(task_id: str, tasks_root: Any, eval_kwargs: Optional[Dict[str, Any]] = None) -> Dict[str, Applicability]:
    """Applicability for a task id (its native bundle is loaded once per process)."""
    kwargs = {k: v for k, v in (eval_kwargs or {}).items() if k != "architecture"}
    key = (task_id, str(tasks_root), json.dumps(kwargs, sort_keys=True, default=str))
    if key not in _TASK_CACHE:
        from trace_bench.registry import load_task_bundle

        try:
            _TASK_CACHE[key] = applicable_architectures(load_task_bundle(task_id, tasks_root, kwargs))
        except Exception as exc:  # the UI shows the reason; nothing else to do here
            reason = f"task does not load: {type(exc).__name__}: {exc}"[:300]
            _TASK_CACHE[key] = {n: Applicability(False, reason) for n in architecture_names()}
    return _TASK_CACHE[key]


def expand_task_entries(
    tasks: Iterable[Any],
    architectures: Iterable[str],
    lookup: Optional[Callable[[str], Dict[str, Applicability]]] = None,
    tasks_root: Any = ".",
) -> Tuple[List[Dict[str, Any]], List[Tuple[str, str, str]]]:
    """Config task entries for every (task, architecture) that applies, and the skipped ones with their reason.

    ``tasks``: ids or ``{"id", "eval_kwargs"}`` entries. No architecture chosen means native.
    """
    chosen = list(architectures) or [NATIVE]
    entries: List[Dict[str, Any]] = []
    skipped: List[Tuple[str, str, str]] = []
    for task in tasks:
        task_id = task["id"] if isinstance(task, dict) else str(task)
        base = dict(task.get("eval_kwargs") or {}) if isinstance(task, dict) else {}
        verdicts = lookup(task_id) if lookup else task_applicability(task_id, tasks_root, base)
        for name in chosen:
            verdict = (verdicts or {}).get(name)
            if name != NATIVE and (verdict is None or not verdict.ok):
                skipped.append((task_id, name, verdict.reason if verdict else "unknown architecture"))
                continue
            kwargs = base if name == NATIVE else {**base, "architecture": name}
            entries.append({"id": task_id, **({"eval_kwargs": kwargs} if kwargs else {})})
    return entries, skipped


def applicability_markdown(table: Dict[str, Dict[str, Applicability]]) -> str:
    """Markdown table: one row per task, one column per architecture (✓, or ✗ [n]); reasons listed below."""
    names = architecture_names()
    reasons: List[str] = []
    lines = ["| task | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for task_id, verdicts in table.items():
        cells = []
        for name in names:
            v = verdicts.get(name)
            if v is None:
                cells.append("?")
            elif v.ok:
                cells.append("✓" if v.source in ("", "native") else f"✓ ({v.source})")
            else:
                if v.reason not in reasons:
                    reasons.append(v.reason)
                cells.append(f"✗ [{reasons.index(v.reason) + 1}]")
        lines.append(f"| {task_id} | " + " | ".join(cells) + " |")
    lines += [""] + [f"[{i}] {r}" for i, r in enumerate(reasons, 1)]
    return "\n".join(lines).rstrip()
