from __future__ import annotations

from functools import partial
from typing import Any, Callable, Literal


DEFAULT_OPENROUTER_MODEL = "openrouter/qwen/qwen4-35b-a3b"


def openai_compatible_model_name(model: str) -> str:
    """Return the model identifier expected by OpenAI-compatible clients."""
    if not isinstance(model, str):
        raise TypeError("model must be a string.")
    if model.startswith("openrouter/"):
        return model.split("/", 1)[1]
    return model


def openrouter_reasoning_kwargs(model: str, effort: Literal["none", "high"]) -> dict[str, Any]:
    """Build OpenRouter's request body for a role; leave other providers alone."""
    if effort not in ("none", "high"):
        raise ValueError("Expected reasoning effort 'none' or 'high'")
    return {"extra_body": {"reasoning": {"effort": effort}}} if model.startswith("openrouter/") else {}


def with_openrouter_reasoning(llm: Callable[..., Any], model: str, effort: Literal["none", "high"]) -> Callable[..., Any]:
    """Bind the reasoning effort to this client without changing process-wide defaults."""
    kwargs = openrouter_reasoning_kwargs(model, effort)
    return partial(llm, **kwargs) if kwargs else llm
