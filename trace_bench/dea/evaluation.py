"""Adapt DEA's batch scores to scalar and vector OpenTrace guides."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .task import Options

from opto.trainer.guide import Guide
from opto.trainer.objectives import ObjectiveConfig, score_dict_to_scalar, to_score_dict

from . import promptfoo
from .generation import OPENROUTER
from .runtime import load_skeleton, resolve_root


def _lexical_check(outputs: list[dict[str, Any]]) -> tuple[dict[str, float], str]:
    """A deterministic wiring check only. Do not label this score DEA."""

    def words(text: str) -> set[str]:
        """Extract lowercase word tokens for the stub score."""
        return set(re.findall(r"\w+", text.lower()))

    scores = []
    for item in outputs:
        target = words(item["row"].get("gold_summary") or "")
        candidate = words(item["candidate_answer"])
        scores.append(len(candidate & target) / max(1, len(target | candidate)))
    return (
        {
            "score": sum(scores) / len(scores),
            "llm_calls": 0,
            "tool_calls": 0,
            "llm_calls_score": 1,
            "tool_calls_score": 1,
            "execution_duration_s": 0,
            "execution_duration_score": 1,
        },
        "Offline stub: token overlap only.",
    )


def prepare_reference(
    root: Path, row: dict[str, Any], directory: Path, index: int
) -> None:
    """Re-embed targets when the selected encoder differs from the stored one."""
    model = os.getenv("DEA_EMBEDDING_MODEL")
    solution = row.pop("_solution", None)
    source = row.get("dea_solution_path") or row.get("solution_path")
    if solution is None:
        if not source or not model:
            return
        solution = json.loads((root / source).read_text(encoding="utf-8"))
        slot = "1" if model == "text-embedding-ada-002" else "2"
        cached = solution.get(f"embedding{slot}_model")
        if cached == model or (
            cached == "nomic-embed-text-v1" and model == "nomic-ai/nomic-embed-text-v1"
        ):
            return
        if f"plan_embedding_{slot}" not in solution and not str(
            solution.get("target_file_path", "")
        ).endswith(".json"):
            return
        # DEA checks the presence of vectors but not their encoder. Never edit
        # an upstream solution or select an unrelated cached target by path.
        solution.pop("target_file_path", None)
        for part in [
            solution,
            *solution.get("plan", []),
            *solution.get("resources", []),
        ]:
            for key in list(part):
                if key.endswith(("_embedding_1", "_embedding_2")):
                    part.pop(key)
    path = directory / f"reference-{index}.json"
    path.write_text(json.dumps(solution, ensure_ascii=False), encoding="utf-8")
    row["dea_solution_path"] = str(path)


def _score_real(
    options: Options,
    outputs: list[dict[str, Any]],
    directory: Path,
) -> tuple[dict[str, float], str]:
    """Score generated documents and combine quality and runtime metrics."""
    root = resolve_root(options.repo_root, auto_clone=options.auto_clone)
    dea = load_skeleton(root)
    method = options.optimization_method
    start = time.monotonic()
    if method != "direct_llm_judge":
        for index, item in enumerate(outputs):
            prepare_reference(root, item["row"], directory, index)
    if method.startswith("direct_dea"):
        judge = method == "direct_dea_judge"
        scores, feedback = dea.aggregate_dea_batch(outputs, use_dea_judge=judge)
        if scores.get("dea_status_ok") != 1 or "dea_status=empty" in feedback:
            raise RuntimeError(
                f"DEA scoring failed. Check embeddings and references. {feedback}"
            )
        if judge and scores.get("dea_judge_ran") != 1:
            raise RuntimeError(f"DEA judge unavailable. {feedback}")
    elif method == "direct_llm_judge":
        client = dea.OpenAICompatJudgeClient(
            base_url=options.judge_base_url or OPENROUTER,
            api_key=os.environ.get(options.judge_api_key_env, ""),
            model=options.judge_model,
            timeout=options.timeout_seconds,
            extra_body=options.judge_extra_body,
        )
        scores, feedback = dea.aggregate_llm_judge_batch(
            outputs,
            client=client,
            judge_system_prompt=options.judge_system_prompt
            or dea.DEFAULT_LLM_JUDGE_SYSTEM_PROMPT,
            judge_prompt_template=options.judge_prompt_template
            or dea.DEFAULT_LLM_JUDGE_PROMPT,
        )
    else:
        scores, feedback = promptfoo.evaluate(dea, options, outputs, directory)
    scores.update(dea.trace_metrics(outputs))
    scores.pop("reasoning_chars", None)  # Private reasoning is never collected.
    duration = time.monotonic() - start
    if method != "step3_promptfoo":  # Live generation is timed inside Promptfoo.
        duration += sum(i["latency_s"] for i in outputs)
    scores = dea.merge_step_runtime_metrics(scores, duration)
    usage = [item["raw_response"].get("trace", {}).get("usage", {}) for item in outputs]
    for key in ("prompt_tokens", "completion_tokens", "total_tokens", "cost"):
        if all(key in u for u in usage):
            scores[key] = sum(u[key] for u in usage) / len(usage)
    return scores, feedback


class DocumentGuide(Guide):
    def __init__(self, options: Options, objective: ObjectiveConfig) -> None:
        """Bind the guide to the task options and objective."""
        self.options = options
        self.objective = objective
        self.directory: Path | None = None

    def set_trace_bench_context(
        self, *, mode: str, artifacts_dir: str | Path | None = None, **context: Any
    ) -> None:
        """Set the execution mode and artifact directory for this job."""
        if mode not in {"stub", "real"}:
            raise ValueError("Expected stub or real mode")
        self.options.mode = mode
        self.directory = (
            Path(artifacts_dir).resolve() / "dea" if artifacts_dir else None
        )

    def _assess(
        self,
        response: Any,
        reference: list[dict[str, Any]] | None,
    ) -> tuple[float, str, dict[str, float]]:
        """Score the rollout once and persist the candidate and scores."""
        if not reference:
            raise ValueError("DEA scoring requires a reference for each candidate")
        response = getattr(response, "data", response)
        # PrioritySearch asks for both feedback and a vector on the very same
        # rollout, sometimes via a different guide copy. Bill only once.
        if "_assessment" in response:
            return response["_assessment"]
        outputs = []
        if len(response["outputs"]) != len(reference):
            raise ValueError("DEA batch/reference length mismatch")
        for item, ref in zip(response["outputs"], reference):
            if ref["task_id"] != item["row"]["task_id"]:
                raise ValueError("DEA candidate/reference id mismatch")
            row = {**ref, **item["row"], "candidate_answer": item["candidate_answer"]}
            row.pop("_split")
            outputs.append({**item, "row": row})
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            if self.directory:
                directory = self.directory / f"{time.time_ns()}-{uuid4().hex[:8]}"
                directory.mkdir(parents=True)
            if self.options.mode == "stub":
                scores, feedback = _lexical_check(outputs)
            else:
                scores, feedback = _score_real(self.options, outputs, directory)
            metrics = to_score_dict(scores)
            scalar = score_dict_to_scalar(metrics, self.objective)
            if self.directory:
                report = {
                    "mode": self.options.mode,
                    "split": reference[0]["_split"],
                    "method": self.options.optimization_method,
                    "task_ids": [r["task_id"] for r in reference],
                    "metrics": metrics,
                    "scalar": scalar,
                    "feedback": feedback,
                    "embedding_model": os.getenv("DEA_EMBEDDING_MODEL"),
                    "model": outputs[0]["row"].get("openwebui_pipe_model"),
                }
                (directory / "metrics.json").write_text(
                    json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8",
                )
                for i, item in enumerate(outputs):
                    if item["candidate_answer"]:
                        name = "candidate.md" if i == 0 else f"candidate-{i}.md"
                        (directory / name).write_text(
                            item["candidate_answer"], encoding="utf-8"
                        )
        response["_assessment"] = (scalar, feedback, metrics)
        return response["_assessment"]

    def get_feedback(
        self,
        query: str,
        response: Any,
        reference: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> tuple[float, str]:
        """Return the scalar objective and its feedback."""
        scalar, feedback, _ = self._assess(response, reference)
        return scalar, feedback

    def get_score_dict(
        self,
        query: str,
        response: Any,
        reference: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Return a copy of the objective metrics."""
        return dict(self._assess(response, reference)[2])
