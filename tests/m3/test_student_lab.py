"""Assignment workflow invariants at the provider boundary and the saved pair state."""

from __future__ import annotations

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from opto.trace.errors import ExecutionError

from trace_bench.hitl import HumanGate
from trace_bench.student_lab import TRACES, StudentLab
from trace_bench.usage import BudgetExceeded

TASK = "dea:demo"


def test_reconnect_branch_review_and_freeze(tmp_path: Path) -> None:
    lab = StudentLab(tmp_path)
    base = lab.run(TASK, "single_llm")
    gate = HumanGate(responder=lambda request: "Cite the source." if request.kind == "feedback" else 1)
    first = lab.run(
        TASK,
        "harness",
        parent=base["id"],
        method="feedback search",
        targets=["memory"],
        hypothesis="Citations help.",
        trace="native",
        feedback="every_step",
        selection="each_step",
        gate=gate,
    )
    assert first["maximum"] == first["actual"] == {"optimizer": 1, "rag": 9}
    assert first["human_feedback"]["source"] == first["chosen_by"] == "human"
    assert first["state"]["memory"]
    again = StudentLab(tmp_path)
    for p in (first, base):
        child = again.run(TASK, p["architecture"], parent=p["id"], hypothesis="Measure the restored state")
        assert child["state"] == p["state"] and child["parent"] == p["id"]
    result = again.run(TASK, "harness", parent=first["id"], freeze=True)
    assert result["maximum"] == result["actual"] == {"test": 4}
    assert [v["case"] for v in result["baseline"]] == [v["case"] for v in result["scores"]] == ["demo-2"]
    assert result["scores"][0]["calls"] == 3
    with pytest.raises(ValueError, match="already frozen"):
        lab.run(TASK, "single_llm", parent=base["id"], freeze=True)
    report = json.loads(lab.export().read_text())
    assert len(report["trials"]) == 5 and report["budget"]["test"]["remaining"] == 20
    assert report["trials"][1]["optimizer_requests"] == lab.requests(first["id"])


@pytest.mark.parametrize("trace", TRACES)
def test_graph_reaches_optimizer_verbatim(tmp_path: Path, trace: str) -> None:
    lab = StudentLab(tmp_path)
    base = lab.run(TASK, "single_llm")
    step = lab.run(
        TASK,
        "single_llm",
        parent=base["id"],
        hypothesis="Compare representations",
        trace=trace,
        method="score search",
    )
    request = json.loads(lab.requests(step["id"])[0][-1]["content"])
    sample = request["observations"][0]
    assert "feedback" not in sample and sample["graph"] == step["training"][0][0]["graph"]
    assert set(sample["graph"]) == (set() if trace == "off" else set(trace.split("+")))
    assert all(sample["graph"].values())
    from trace_bench.ui.student_tab import _diagram

    rendered = _diagram(json.dumps(sample["graph"]))
    assert any(label in rendered for label in ("Trace off", "<svg", "<pre"))


def test_native_optimizer_and_modes(tmp_path: Path) -> None:
    lab = StudentLab(tmp_path)
    lab.run(TASK, "single_llm")
    kwargs = {
        "parent": 1,
        "hypothesis": "Improve the system prompt",
        "method": "OptoPrimeV2",
        "targets": ["system_prompt"],
    }
    with pytest.raises(ValueError, match="requires the native"):
        lab.run(TASK, "single_llm", **kwargs)
    result = lab.run(TASK, "single_llm", trace="native", **kwargs)
    assert len(lab.requests(result["id"])[0]) == 3
    assert result["actual"] == {"rag": 1, "optimizer": 1}
    assert result["validation_from"] == 1


def test_failed_dispatch_debited_and_limits_checked_before_sending(tmp_path: Path) -> None:
    received = []

    def fail(**kwargs: Any) -> None:
        """Simulate a transport timeout after the quota has been reserved."""
        received.append(kwargs)
        raise TimeoutError("test")

    lab = StudentLab(tmp_path, rag=5, reserve=4, rag_output=99, transport=fail)
    with pytest.raises(ExecutionError):
        lab.run(TASK, "single_llm")
    assert len(received) == 1 and received[0]["extra_body"]["reasoning"]["effort"] == "none"
    assert received[0]["max_tokens"] == 99 and lab.trials()[0]["actual"] == {"rag": 1}
    with pytest.raises(BudgetExceeded):
        lab.run(TASK, "single_llm")
    assert lab.balance()["test"]["remaining"] == 4 and len(received) == 1
    with pytest.raises(ValueError, match="different"):
        StudentLab(tmp_path)
    short = StudentLab(tmp_path / "short", rag_input=1, transport=fail)
    with pytest.raises(ExecutionError):
        short.run(TASK, "single_llm")
    assert short.trials()[0]["actual"] == {} and len(received) == 1


def test_atomic_reservations(tmp_path: Path) -> None:
    lab = StudentLab(tmp_path, optimizer=1)
    with lab.db() as db:
        db.execute("insert into trials values (1,?)", (json.dumps({"maximum": {"optimizer": 1}}),))

    def attempt(_: int) -> bool:
        """Try to reserve the only optimizer attempt from independent connections."""
        try:
            lab._call(
                1,
                "optimizer",
                [{"role": "system", "content": "Test"}, {"role": "user", "content": '{"targets":{}}'}],
            )
        except BudgetExceeded:
            return False
        return True

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(attempt, range(16))) == 1


def test_private_holdout_and_ui(tmp_path: Path) -> None:
    pytest.importorskip("gradio")
    from trace_bench.ui.student_tab import student_ui

    source = tmp_path / "private.csv"
    with source.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["task_id", "request_prompt", "gold_summary"])
        writer.writeheader()
        for i in range(9):
            writer.writerow(
                {"task_id": str(i), "request_prompt": f"Write note {i}", "gold_summary": f"private {i}"}
            )
    lab = StudentLab(tmp_path / "pair", dea_csv=source)
    base = lab.run("dea:custom", "single_llm")
    assert [r["case"] for r in base["scores"]] == ["3", "4", "5"]
    assert "test_dataset" not in lab.bundle("dea:custom")
    cfg = student_ui(lab).config
    labels = [c["props"].get("label") for c in cfg["components"]]
    assert {
        "Graph sent to optimizer",
        "Parent · best validation trial selected on load",
        "Batch length",
        "Trainable state",
        "Request human feedback",
        "Graphs transmitted to the optimizer",
    } <= set(labels)
    with source.open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="dataset changed"):
        lab.run("dea:custom", "single_llm", parent=base["id"], freeze=True)


def test_common_baseline_is_measured_once_across_pairs(tmp_path: Path) -> None:
    instructor = StudentLab(tmp_path / "instructor")
    with pytest.raises(ValueError, match="Prepare only"):
        instructor.seed_pair(tmp_path / "pair")
    instructor.run(TASK, "single_llm")
    frozen = instructor.run(TASK, "single_llm", parent=1, freeze=True)
    assert frozen["scores"] == frozen["baseline"] and frozen["actual"] == {"test": 1}
    instructor.seed_pair(tmp_path / "pair")
    with pytest.raises(FileExistsError):
        instructor.seed_pair(tmp_path / "pair")
    pair = StudentLab(tmp_path / "pair")
    assert len(pair.trials()) == 1 and pair.balance() == instructor.balance()
    child = pair.run(TASK, "harness", parent=1, hypothesis="Try three roles")
    result = pair.run(TASK, "harness", parent=child["id"], freeze=True)
    assert result["baseline"] == frozen["baseline"] and result["actual"] == {"test": 3}


def test_memory_and_solver_transfer_to_harness(tmp_path: Path) -> None:
    lab = StudentLab(tmp_path)
    lab.run(TASK, "single_llm")
    learned = lab.run(
        TASK,
        "single_llm",
        parent=1,
        hypothesis="Remember the citations",
        method="feedback search",
        selection="each_step",
        gate=HumanGate(responder=lambda request: 1),
    )
    fork = lab.run(TASK, "harness", parent=learned["id"], hypothesis="Add planning and review to memory.")
    assert fork["state"]["memory"] == learned["state"]["memory"] != ""
    assert fork["state"]["solver_prompt"] == learned["state"]["system_prompt"]
    assert fork["restored_from_parent"] == {"memory": "memory", "solver_prompt": "system_prompt"}


def test_interrupted_worker_and_provider_receipt(tmp_path: Path) -> None:
    from types import SimpleNamespace

    sent = []

    def reply(**kwargs: Any) -> Any:
        """Return provider-reported token usage without making a network request."""
        sent.append(kwargs)
        return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=21, completion_tokens=8, cost=0.001))

    lab = StudentLab(tmp_path, transport=reply)
    with lab.db() as db:
        db.execute(
            "insert into trials values (1,?)",
            (json.dumps({"id": 1, "status": "started", "maximum": {"optimizer": 1}}),),
        )
    lab._call(1, "optimizer", [{"role": "user", "content": "Propose a change."}])
    assert sent[0]["extra_body"]["reasoning"] == {"effort": "high"}
    recovered = StudentLab(tmp_path)
    row = json.loads(recovered.export().read_text())["trials"][0]
    assert row["status"] == "interrupted" and row["actual"] == {"optimizer": 1}
    assert row["provider_usage"][0]["usage"]["prompt_tokens"] == 21
