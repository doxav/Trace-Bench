"""Generate a candidate without exposing reference fields to the agent."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .task import Options

from opto import trace

from .runtime import load_skeleton, resolve_root

OPENROUTER = "https://openrouter.ai/api/v1"


def _with_sources(root: Path, row: dict[str, Any], budget: int) -> str:
    """Append bounded text excerpts from sources inside the checkout."""
    prompt = row["request_prompt"]
    sources = json.loads(row.get("source_paths_json") or "[]")
    if not isinstance(sources, list):
        raise TypeError("source_paths_json must encode a list")
    if not sources:
        return prompt
    # Deterministic, equal character allowance for each supplied text file.
    per_file = budget // len(sources)
    if not per_file:
        raise ValueError("max_source_chars must allow every source")
    for i, rel in enumerate(sources, 1):
        path = (root / rel).resolve()
        if not path.is_relative_to(root) or path.suffix.lower() not in {
            ".md",
            ".txt",
            ".tex",
        }:
            raise ValueError(
                "OpenRouter sources must be text files inside the DEA checkout"
            )
        with path.open(encoding="utf-8") as stream:
            prompt += f"\n\n[{i}] {stream.read(per_file)}"
    return prompt


def _openrouter(
    root: Path,
    row: dict[str, Any],
    params: dict[str, Any],
    options: Options,
) -> tuple[str, float, dict[str, Any]]:
    """Generate a completion and retain its timing and usage."""
    import requests

    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("Set OPENROUTER_API_KEY before a real OpenRouter run")
    model = row["openwebui_pipe_model"].removeprefix("openrouter/")
    messages = []
    if row["openwebui_system_prompt"]:
        messages.append({"role": "system", "content": row["openwebui_system_prompt"]})
    messages.append(
        {"role": "user", "content": _with_sources(root, row, options.max_source_chars)}
    )
    body = {
        "model": model,
        "messages": messages,
        "temperature": params["generation_temperature"],
        "top_p": params["generation_top_p"],
        "max_tokens": params["generation_max_tokens"],
    }
    if params.get("stop_sequences"):
        body["stop"] = params["stop_sequences"]
    start = time.monotonic()
    response = requests.post(
        f"{OPENROUTER}/chat/completions",
        json=body,
        timeout=options.timeout_seconds,
        headers={"Authorization": f"Bearer {key}"},
    )
    response.raise_for_status()
    payload = response.json()
    choices = payload.get("choices") or []
    if not choices or choices[0].get("error"):
        raise RuntimeError("OpenRouter returned no successful completion")
    answer = choices[0]["message"].get("content") or ""
    usage = payload.get("usage") or {}
    return answer, time.monotonic() - start, {"trace": {"rounds": [{}], "usage": usage}}


def _generate(
    root: Path,
    row: dict[str, Any],
    prompt: str,
    params: dict[str, Any],
    options: Options,
) -> dict[str, Any]:
    """Apply the trainable parameters and dispatch the generation request."""
    dea = load_skeleton(root)
    model = options.target_model_id or os.getenv("TRACE_LITELLM_MODEL", "")
    if not model:
        raise ValueError("Set target_model_id or llm.model")
    if options.optimize_target == "tool":
        params = dea.sanitize_tool_params(params)
        row, warnings = dea.merge_tool_params_into_row(
            row,
            params,
            target_model_id=model,
            strict_exposed_keys=options.strict_exposed_tool_params,
        )
        if warnings:
            row["trace_tool_param_warnings"] = " | ".join(warnings)
        row["openwebui_target_kind"] = "tool"
    else:
        params = dea.sanitize_model_params(params)
        params["generation_max_tokens"] = min(
            params["generation_max_tokens"], options.max_generation_tokens
        )
        row = dea.apply_model_params_to_row(
            row,
            prompt,
            params,
            target_model_id=model,
            prompt_mode=options.model_prompt_mode,
            keep_existing_tool_fields=options.model_keep_existing_tool_fields,
        )
    row["openwebui_include_trace"] = str(options.include_bridge_trace).lower()
    if options.optimization_method == "step3_promptfoo":
        return dea.prepare_batch_rows([row], row_transformer=dict)[0]
    if options.generation_backend == "bridge":
        answer, elapsed, raw = dea.bridge_generate(
            row, options.bridge_url, options.timeout_seconds
        )
    else:
        answer, elapsed, raw = _openrouter(root, row, params, options)
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("Empty generated candidate")
    # Never put raw tool responses, headers or private reasoning in the Trace graph.
    info = raw.get("trace") or {}
    usage = info.get("usage") or {}
    summary = {
        "rounds": [{} for _ in info.get("rounds") or []],
        "tool_calls": [{} for _ in info.get("tool_calls") or []],
        "usage": {
            k: usage[k]
            for k in ("prompt_tokens", "completion_tokens", "total_tokens", "cost")
            if isinstance(usage.get(k), (int, float))
        },
    }
    return {
        "row": row,
        "candidate_answer": answer.strip(),
        "latency_s": elapsed,
        "raw_response": {"trace": summary},
    }


@trace.model
class DocumentAgent:
    """Optimize strings, never generated Python or a grading function."""

    def __init__(self, options: Options) -> None:
        """Create trainable nodes for the selected target."""
        self.options = options
        self.system_prompt = options.initial_system_prompt
        if options.optimize_target == "tool":
            params = options.initial_tool_params or {
                "algorithm": "kohaku",
                "target_length": "long",
            }
        else:
            params = options.initial_model_params or {
                "generation_temperature": 0,
                "generation_max_tokens": 384,
            }
            if options.model_prompt_mode != "none":
                self.system_prompt = trace.node(
                    self.system_prompt, name="system_prompt", trainable=True
                )
        self.param_json = json.dumps(params, sort_keys=True)
        if options.optimize_target == "tool" or options.train_model_params:
            self.param_json = trace.node(
                self.param_json, name="generation_params", trainable=True
            )

    @trace.bundle()
    def generate(
        self, batch: str, system_prompt: str, param_json: str
    ) -> dict[str, Any]:
        """Write a document for each source using the specified prompt and JSON parameters."""
        rows = json.loads(batch)
        if self.options.mode == "stub":
            return {
                "outputs": [
                    {
                        "row": r,
                        "candidate_answer": r["request_prompt"].split("\n")[-1],
                        "latency_s": 0.0,
                        "raw_response": {},
                    }
                    for r in rows
                ]
            }
        if self.options.mode != "real":
            raise ValueError("Expected explicit real mode")
        if self.options.generation_backend == "openrouter" and not os.getenv(
            "OPENROUTER_API_KEY"
        ):
            raise RuntimeError("Missing OPENROUTER_API_KEY")
        params = json.loads(param_json)
        if not isinstance(params, dict):
            raise TypeError("generation_params must be a JSON object")
        root = resolve_root(self.options.repo_root, auto_clone=self.options.auto_clone)
        return {
            "outputs": [
                _generate(root, r, system_prompt, params, self.options) for r in rows
            ]
        }

    def __call__(self, batch: str) -> trace.Node:
        """Run the traced generation bundle with the current parameters."""
        return self.generate(batch, self.system_prompt, self.param_json)


class OpenRouterChat:
    """OpenAI-style chat client for generic architectures (``trace_bench.architectures``) on DEA."""

    def __init__(self, options: Options) -> None:
        self.options = options

    def __call__(self, messages: list[dict[str, str]], **_: Any) -> dict[str, Any]:
        import requests

        key = os.getenv("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("Set OPENROUTER_API_KEY before a real OpenRouter run")
        model = self.options.target_model_id or os.getenv("TRACE_LITELLM_MODEL", "")
        if not model:
            raise ValueError("Set target_model_id or llm.model")
        params = self.options.initial_model_params
        body = {
            "model": model.removeprefix("openrouter/"),
            "messages": messages,
            "temperature": params.get("generation_temperature", 0),
            "max_tokens": min(int(params.get("generation_max_tokens", 384)), self.options.max_generation_tokens),
        }
        response = requests.post(
            f"{OPENROUTER}/chat/completions",
            json=body,
            timeout=self.options.timeout_seconds,
            headers={"Authorization": f"Bearer {key}"},
        )
        response.raise_for_status()
        return response.json()


def task_contract(options: Options) -> Any:
    """How a generic architecture writes DEA documents, or why only the native agent can."""
    if options.optimize_target == "tool":
        return "tool target: the trainable is the bridge tool configuration, which only the native agent drives"
    if options.generation_backend != "openrouter":
        return "generation goes through the OpenWebUI bridge, which only the native agent drives"
    from trace_bench.architectures import TaskContract

    def render(row: dict[str, Any]) -> str:
        """The request and, in real mode, bounded excerpts of its sources."""
        if options.mode != "real":
            return row["request_prompt"]
        root = resolve_root(options.repo_root, auto_clone=options.auto_clone)
        return _with_sources(root, row, options.max_source_chars)

    def pack(batch: str, answers: list[Any], runs: list[dict[str, Any]]) -> dict[str, Any]:
        """The native agent's output format, with each item's calls, time and usage."""
        return {
            "outputs": [
                {
                    "row": row,
                    "candidate_answer": str(answer).strip(),
                    "latency_s": run["seconds"],
                    "raw_response": {"trace": {"rounds": [{} for _ in range(run["llm_calls"])],
                                               "tool_calls": [], "usage": dict(run["usage"])}},
                }
                for row, answer, run in zip(json.loads(batch), answers, runs)
            ]
        }

    return TaskContract(
        instruction=options.initial_system_prompt,
        render=render,
        split=json.loads,
        pack=pack,
        llm=OpenRouterChat(options),
        description="one document per row of the batch; same output format as the native agent",
    )
