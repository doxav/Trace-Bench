"""Separate generation inputs from reference documents before tracing."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator

if TYPE_CHECKING:
    from .task import Options

from .runtime import resolve_root

# DEA's exported 'context' may contain the entire target document.
_PUBLIC = {
    "task_id",
    "dataset",
    "title",
    "abstract",
    "instruction",
    "request_prompt",
    "source_paths_json",
    "source_titles_json",
    "kb_ids_json",
    "tool_parameters_json",
    "algorithm",
    "structure",
    "target_length",
    "summarizer_model_id",
    "openwebui_tool_ids_json",
    "openwebui_extra_instructions",
    "source_document_mode",
}


def demo_rows() -> Iterator[dict[str, Any]]:
    """Yield the self-contained demo documents and their references."""
    examples = [
        (
            "Water use",
            "Meter readings",
            "City records",
            "Water use fell by 12% in May. The city repaired 36 leaks in April.",
            "The city repaired 36 leaks in April. In May water use fell by 12%.",
        ),
        (
            "Library visits",
            "Gate count",
            "Library records",
            "The library counted 960 visits in June and 800 in May. Weekend hours increased in June.",
            "In June the library extended weekend hours and recorded 960 visits, up from 800 in May.",
        ),
        (
            "Bus service",
            "Timetable",
            "Transit records",
            "Route 7 added two evening trips in March. Its final bus now leaves at 22:15.",
            "In March, Route 7 added two evening trips. Its last bus now departs at 22:15.",
        ),
    ]
    for i, (title, section, source, facts, reference) in enumerate(examples):
        yield {
            "task_id": f"demo-{i}",
            "dataset": "demo",
            "title": title,
            "request_prompt": (
                f"Write a short Markdown report titled '{title}'. Use ## {section} and "
                f"## References. Cite [1] and preserve facts without inferring causality.\n"
                f"[1] {source}. {facts}"
            ),
            "gold_summary": reference,
            "_solution": {
                "id": f"demo-{i}",
                "title": title,
                "context": facts,
                "plan": [
                    {"section": section, "content": reference, "resources_used": [1]}
                ],
                "resources": [{"resource_id": 1, "resource_description": source}],
            },
        }


def _read_rows(
    task_id: str, input_csv: str | Path | None, options: Options
) -> Iterator[dict[str, Any]]:
    """Read the selected CSV, or yield the built-in demonstration rows."""
    if input_csv:
        path = Path(input_csv).expanduser().resolve()
    elif task_id == "demo":
        yield from demo_rows()
        return
    elif task_id == "custom":
        raise ValueError("dea:custom requires input_csv")
    else:
        root = resolve_root(options.repo_root, auto_clone=options.auto_clone)
        stage = (
            "step3"
            if options.optimization_method == "step3_promptfoo"
            else "step2_input"
        )
        path = (
            root
            / "scripts/promptfoo_openwebui_eval/datasets"
            / task_id
            / f"{stage}.csv"
        )
    csv.field_size_limit(max(csv.field_size_limit(), 64 * 1024 * 1024))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def datasets(
    task_id: str,
    options: Options,
    *,
    input_csv: str | Path | None,
    num_train: int,
    num_validate: int,
    num_test: int,
    batch_size: int,
) -> dict[str, dict[str, list[Any]]]:
    """Build disjoint splits with reference fields excluded from agent inputs."""
    sizes = {"train": num_train, "validate": num_validate, "test": num_test}
    for key, size in sizes.items():
        if type(size) is not int or size < (0 if key == "test" else 1):
            raise ValueError(f"Invalid num_{key}")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    rows = _read_rows(task_id, input_csv, options)
    seen = set()
    result = {}
    try:
        for split, size in sizes.items():
            if not size:
                continue
            step = batch_size if split == "train" else 1
            data = {"inputs": [], "infos": []}
            for start in range(0, size, step):
                public, refs = [], []
                for _ in range(min(step, size - start)):
                    row = next(rows, None)
                    if row is None:
                        raise ValueError(
                            f"Need {sum(sizes.values())} distinct rows, got {len(seen)}"
                        )
                    uid = (row.get("task_id") or row.get("id") or "").strip()
                    if not uid or uid in seen:
                        raise ValueError(f"Missing or duplicate task_id: {uid!r}")
                    seen.add(uid)
                    if (
                        task_id not in {"demo", "custom"}
                        and row.get("dataset", task_id) != task_id
                    ):
                        raise ValueError(f"Row {uid} is not from {task_id}")
                    prompt = next(
                        (
                            row.get(k)
                            for k in (
                                "request_prompt",
                                "prompt",
                                "question",
                                "query",
                                "input",
                                "instruction",
                                "title",
                            )
                            if (row.get(k) or "").strip()
                        ),
                        None,
                    )
                    if not prompt:
                        raise ValueError(f"Missing request_prompt for {uid}")
                    row.update(task_id=uid, request_prompt=prompt, _split=split)
                    refs.append(row)
                    public.append({k: v for k, v in row.items() if k in _PUBLIC})
                # A hashable input works with trainers indexing their memory by task.
                data["inputs"].append(
                    json.dumps(public, ensure_ascii=False, sort_keys=True)
                )
                data["infos"].append(refs)
            result[f"{split}_dataset"] = data
    finally:
        rows.close()
    return result
