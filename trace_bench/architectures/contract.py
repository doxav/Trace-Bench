"""What a task offers to an architecture other than its own agent, and how it is inferred.

A *task contract* says how to turn one task input into text for an LLM, how to
turn the final text back into what the task's guide scores, which tools give
evidence, and, for tasks whose inputs are batches (DEA), how to split a batch
and pack the per-item answers. A task may declare it as
``bundle["task_contract"]`` (a :class:`TaskContract`, or a string giving the
reason why only its native agent applies); otherwise it is inferred, very
conservatively, from the native agent and the data.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

__all__ = ["TaskContract", "as_text", "last_answer", "infer_contract"]

_ANSWER = re.compile(r"^\s*answer\s*:\s*(.*)$", re.IGNORECASE | re.MULTILINE)


def as_text(x: Any) -> str:
    """Render a task input as the text an LLM reads."""
    x = getattr(x, "data", x)
    if isinstance(x, str):
        return x
    question = getattr(x, "question", None)
    if isinstance(question, str):
        context = getattr(x, "context", None)
        return (f"Context:\n{context}\n\n" if context else "") + f"Question: {question}"
    if isinstance(x, (dict, list, tuple)):
        return json.dumps(x, ensure_ascii=False, sort_keys=True, default=str)
    return "" if x is None else str(x)


def last_answer(text: Any) -> str:
    """The content of the last non-empty ``Answer:`` line, else the whole text stripped."""
    text = str(text)
    found = [a.strip() for a in _ANSWER.findall(text)]
    return next((a for a in reversed(found) if a), text.strip())


@dataclass
class TaskContract:
    """How a generic architecture reads a task and returns what its guide scores.

    ``split`` and ``pack`` go together: ``split(input) -> items``, then
    ``pack(input, answers, runs)`` where ``runs[i]`` holds ``llm_calls``,
    ``seconds`` and ``usage`` for item ``i``. ``llm`` is the client to use
    (default: the native agent's ``llm``).
    """

    instruction: str
    render: Callable[[Any], str] = as_text
    parse: Callable[[str], Any] = last_answer
    tools: Dict[str, Callable[[str], str]] = field(default_factory=dict)
    split: Optional[Callable[[Any], List[Any]]] = None
    pack: Optional[Callable[[Any, List[Any], List[Dict[str, Any]]], Any]] = None
    llm: Any = None
    description: str = ""

    def __post_init__(self) -> None:
        if (self.split is None) != (self.pack is None):
            raise ValueError("TaskContract: split and pack must be given together")
        if not isinstance(self.instruction, str):
            raise TypeError("TaskContract: instruction must be a string")


def _is_code(p: Any) -> bool:
    name = str(getattr(p, "name", "") or "")
    return name.startswith("__code") or str(p.data).lstrip().startswith(("def ", "class ", "import ", "from "))


def _is_textual(x: Any) -> bool:
    x = getattr(x, "data", x)
    return isinstance(x, str) or isinstance(getattr(x, "question", None), str)


def infer_contract(bundle: Dict[str, Any]) -> Tuple[Optional[TaskContract], str]:
    """``(contract, "declared" | "inferred")``, or ``(None, reason)`` when only the native agent applies."""
    declared = bundle.get("task_contract")
    if isinstance(declared, TaskContract):
        return declared, "declared"
    if isinstance(declared, str) and declared:
        return None, declared
    param = bundle.get("param")
    if not callable(getattr(param, "parameters", None)):
        return None, "the trainable parameter is the solution itself: there is no agent to replace"
    if not hasattr(param, "llm"):
        return None, ("no runtime LLM (param.llm): the agent's parameters are its solution, "
                      "nothing for an LLM architecture to replace")
    texts = [p for p in param.parameters()
             if getattr(p, "trainable", False) and isinstance(p.data, str) and not _is_code(p)]
    if not texts:
        return None, "no trainable text parameter to start the instruction from"
    inputs = (bundle.get("train_dataset") or {}).get("inputs") or []
    if not inputs or not _is_textual(inputs[0]):
        kind = type(getattr(inputs[0], "data", inputs[0])).__name__ if inputs else "no input"
        return None, f"inputs are not text ({kind}); the task can declare a task_contract"
    name = str(texts[0].name).split(":", 1)[0]
    return TaskContract(instruction=texts[0].data, description=f"inferred from {type(param).__name__}.{name}"), "inferred"
