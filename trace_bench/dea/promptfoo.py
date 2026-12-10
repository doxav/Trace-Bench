"""Run one trusted Promptfoo configuration against exactly the current batch."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .task import Options

import yaml


def _batch_config(config: Path, directory: Path) -> Path:
    """Keep DEA's assertions and bridge without running the whole exported CSV."""
    base = config.parent
    content = config.read_text(encoding="utf-8").replace(
        "file://./", base.as_uri() + "/"
    )
    payload = yaml.safe_load(content)
    payload.pop("tests", None)
    cli = payload.get("commandLineOptions", {})
    if (base / ".env").is_file():
        cli["envPath"] = [str(base / ".env")]
    else:
        cli.pop("envPath", None)
    local = directory / config.name
    local.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return local


def _live_response(item: dict[str, Any], record: dict[str, Any]) -> None:
    """Map the output of DEA's promptfoo_response.js to its native counters."""
    response = record.get("response") or {}
    answer = response.get("output")
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("Promptfoo returned an empty candidate")
    item["candidate_answer"] = answer
    item["latency_s"] = float(record.get("latencyMs") or 0) / 1000
    counts = response.get("tokenUsage") or {}
    metadata = response.get("metadata") or {}
    usage = {
        k + "_tokens": counts[k]
        for k in ("prompt", "completion", "total")
        if k in counts
    }
    if "cost" in response:
        usage["cost"] = response["cost"]
    item["raw_response"] = {
        "trace": {
            "rounds": [{}] * int(counts.get("numRequests") or 0),
            "tool_calls": [{}] * int(metadata.get("toolCallCount") or 0),
            "usage": usage,
        }
    }


def evaluate(
    dea: ModuleType,
    options: Options,
    outputs: list[dict[str, Any]],
    directory: Path,
) -> tuple[dict[str, float], str]:
    """Run Promptfoo for one batch and return its metrics and feedback."""
    live = options.optimization_method == "step3_promptfoo"
    stage = "step3" if live else "step2"
    base = Path(dea.__file__).parent
    config = (
        Path(options.promptfoo_config).resolve()
        if options.promptfoo_config
        else base / f"{options.task_id}.{stage}.dea.yaml"
    )
    if not config.is_file():
        raise FileNotFoundError(f"Missing promptfoo_config: {config}")
    cwd = options.promptfoo_workdir or config.parent
    if not options.promptfoo_config:
        config = _batch_config(config, directory)
    csv_path = directory / (
        "step3_live_rows.csv" if live else "step2_candidate_rows.csv"
    )
    result = directory / "promptfoo_result.json"
    dea.write_csv_rows(csv_path, [out["row"] for out in outputs])
    env = {**os.environ, "PROMPTFOO_DISABLE_TELEMETRY": "1"}
    env.setdefault("PROMPTFOO_PYTHON", sys.executable)
    started = time.monotonic()
    proc = subprocess.run(
        [
            "promptfoo",
            "eval",
            "-c",
            str(config),
            "-t",
            str(csv_path),
            "--output",
            str(result),
            "--no-progress-bar",
            "--no-cache",
        ],
        cwd=cwd,
        env=env,
        check=False,
        timeout=options.timeout_seconds,
        capture_output=True,
        text=True,
    )
    elapsed = time.monotonic() - started
    # Exit 100 denotes failed assertions, a valid outcome for weak candidates.
    if proc.returncode not in (0, 100) or not result.is_file():
        raise RuntimeError(
            f"Promptfoo failed (exit {proc.returncode}). Check {config.name} and the CLI."
        )
    payload = json.loads(result.read_text(encoding="utf-8"))
    records = payload.get("results")
    if isinstance(records, dict):
        records = records.get("results")
    if not isinstance(records, list) or len(records) != len(outputs):
        raise ValueError(
            "Promptfoo must produce one result per input. Use a single provider and prompt."
        )
    by_id = {item["row"]["task_id"]: item for item in outputs}
    scored = []
    feedback = []
    for record in records:
        uid = str(record.get("vars", {}).get("task_id", ""))
        if uid not in by_id:
            raise ValueError("Unexpected or duplicate Promptfoo task_id")
        item = by_id.pop(uid)
        if record.get("failureReason") == 2 or record.get("score") is None:
            raise RuntimeError(f"Promptfoo evaluation failed for {uid}")
        # Do not average nested componentResults into the top-level score again.
        values = dict(record.get("namedScores") or {})
        if values.get("dea_status_ok", 1) != 1:
            raise RuntimeError(f"Promptfoo reported a DEA error for {uid}")
        values.update(
            score=float(record["score"]),
            promptfoo_score=float(record["score"]),
            promptfoo_pass=float(bool(record.get("success", record.get("pass")))),
        )
        scored.append(values)
        reason = (record.get("gradingResult") or {}).get("reason") or record.get(
            "reason", ""
        )
        feedback.append(f"{uid} score={values['score']:.3f} {str(reason)[:400]}")
        if live:
            _live_response(item, record)
    scores = dea.mean_dict(scored)
    scores.update(
        promptfoo_duration_s=elapsed, promptfoo_duration_score=1 / (1 + elapsed)
    )
    return scores, "\n".join(feedback[:3])
