"""Offline contract tests, including actual Trace models, optimizers and runner."""

import csv
import json

import pytest

from trace_bench.config import RunConfig, TaskConfig, load_config
from trace_bench.registry import load_task_bundle
from trace_bench.runner import BenchRunner, _apply_model_state, _snapshot_model_state


def bundle(name="demo", **options):
    return load_task_bundle("dea:" + name, ".", options)


def evaluate(b, split="train_dataset"):
    ds = b[split]
    x, ref = ds["inputs"][0], ds["infos"][0]
    node = b["param"](x)
    score, feedback = b["guide"](x, node.data, ref)
    vector = b["guide"].get_score_dict(x, node, ref)
    return score, feedback, vector


def test_stub_is_offline_and_carries_no_gold_into_trace(monkeypatch, tmp_path):
    monkeypatch.setenv("DEA_REPO_ROOT", str(tmp_path / "invalid"))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    b = bundle()
    assert b["metadata"]["benchmark"] == "dea"
    assert b["param"].parameters()
    assert b["optimizer_kwargs"]["objective"]
    ds = [b[k] for k in ("train_dataset", "validate_dataset", "test_dataset")]
    ids = [s["infos"][0][0]["task_id"] for s in ds]
    assert len(set(ids)) == 3
    assert all("gold_summary" not in s["inputs"][0] for s in ds)
    score, feedback, vector = evaluate(b)
    assert score == vector["score"]
    assert 0 < score <= 1 and "stub" in feedback.lower()
    assert "dea_composite" not in vector


def test_csv_handles_large_fields_splits_and_uneven_train_batches(tmp_path):
    path = tmp_path / "input.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["task_id", "request_prompt", "gold_summary", "context", "extra"])
        for i in range(6):
            writer.writerow([str(i), "x" * 160000, "SECRET", "SECRET", "preserved"])
    b = bundle("custom", input_csv=str(path), num_train=3, num_validate=2, num_test=1, batch_size=2)
    train = b["train_dataset"]
    assert [len(batch) for batch in train["infos"]] == [2, 1]
    assert len(b["validate_dataset"]["inputs"]) == 2
    assert b["test_dataset"]["infos"][0][0]["task_id"] == "5"
    assert train["infos"][0][0]["extra"] == "preserved"
    assert "SECRET" not in str(train["inputs"])
    assert len(json.loads(train["inputs"][0])[0]["request_prompt"]) == 160000


@pytest.mark.parametrize(
    "opts,match",
    [
        ({"batch_size": 0}, "batch_size"),
        ({"num_train": 0}, "num_train"),
        ({"num_train": 2}, "rows"),
        ({"optimization_method": "typo"}, "optimization_method"),
        ({"optimize_target": "tool", "generation_backend": "openrouter"}, "tool"),
        ({"generation_backend": "openrouter", "optimization_method": "step3_promptfoo"}, "step3"),
        ({"objective_mode": "weighted", "weights": {"score": -1}}, "weight"),
        ({"objective_mode": "weighted", "weights": {"score": float("nan")}}, "weight"),
    ],
)
def test_invalid_options_fail_before_io(opts, match):
    with pytest.raises(ValueError, match=match):
        bundle(**opts)


def test_protect_splits(tmp_path):
    path = tmp_path / "custom.csv"
    path.write_text("task_id,prompt\nsame,first\nsame,second\nother,third\n")
    with pytest.raises(ValueError, match="duplicate"):
        bundle("custom", input_csv=str(path))


def test_weighted_feedback_and_pareto_return_a_scalar_and_raw_metrics():
    for mode in ("weighted", "pareto"):
        b = bundle(
            objective_mode=mode, weights={"score": 2, "llm_calls": 0.2}, minimize=["llm_calls"]
        )
        score, _, metrics = evaluate(b)
        assert score == pytest.approx(2 * metrics["score"] - 0.2 * metrics["llm_calls"])
        assert b["objective_config"].mode == mode
        assert b["objective_config"].minimize == {"llm_calls"}


def test_fresh_trainables_per_job_and_restore_best_before_testing():
    runner = BenchRunner(RunConfig())
    t = TaskConfig(id="dea:demo")
    _, a, _ = runner._get_bundle(t)
    initial = _snapshot_model_state(a["param"])
    a["param"].parameters()[0]._set("a learned prompt")
    _, b, _ = runner._get_bundle(t)
    assert a["guide"] is not b["guide"]
    assert b["param"].parameters()[0].data != "a learned prompt"
    _apply_model_state(a["param"], initial)
    assert a["param"].parameters()[0].data == initial["parameters"][0]["value"]


def test_runner_reports_failed_evaluations(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cfg = load_config("configs/dea_openrouter.yaml")
    cfg.trainers = cfg.trainers[:1]
    cfg.job_timeout = 0
    cfg.runs_dir = str(tmp_path)
    summary = BenchRunner(cfg).run()
    with (tmp_path / summary.run_id / "results.csv").open() as f:
        (row,) = csv.DictReader(f)
    assert row["status"] == "failed"
    assert not row["score_test"]


@pytest.mark.parametrize("timeout", [0, 90])
def test_smoke_matrix_with_held_out_scores_and_artifacts(tmp_path, timeout):
    cfg = load_config("configs/dea_smoke.yaml")
    cfg.runs_dir = str(tmp_path)
    cfg.job_timeout = timeout
    run = BenchRunner(cfg).run()
    path = tmp_path / run.run_id
    with (path / "results.csv").open() as f:
        results = list(csv.DictReader(f))
    assert {r["trainer_id"] for r in results} == {"NoOpTrainer", "PrioritySearch"}
    assert len(results) == 2
    for r in results:
        assert r["status"] == "ok", r.get("feedback")
        assert float(r["score_val_initial"]) == float(results[0]["score_val_initial"])
        assert 0 <= float(r["score_test"]) <= 1
        artifacts = path / "jobs" / r["job_id"] / "artifacts"
        assert (artifacts / "best_state.yaml").exists()
        metrics = list(artifacts.glob("dea/*/metrics.json"))
        assert len(metrics) >= 4
        assert all(json.loads(f.read_text())["mode"] == "stub" for f in metrics)
        assert sum(json.loads(f.read_text())["split"] == "test" for f in metrics) == 1
    cfg.resume = "auto"
    cfg.run_id = run.run_id
    before = list(path.glob("jobs/*/artifacts/dea/*/metrics.json"))
    BenchRunner(cfg).run()
    assert list(path.glob("jobs/*/artifacts/dea/*/metrics.json")) == before


def test_misspelled_mode_never_enables_real_calls(monkeypatch, tmp_path):
    from trace_bench.dea import generation

    monkeypatch.setattr(
        generation, "resolve_root", lambda *a, **k: pytest.fail("unexpected network")
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "do-not-use")
    cfg = load_config("configs/dea_openrouter.yaml")
    cfg.runs_dir = str(tmp_path)
    cfg.mode, cfg.job_timeout = "stbu", 0
    with pytest.raises(ValueError, match="mode"):
        BenchRunner(cfg).run()


def test_explicit_opt_in_for_network_and_tool_defaults():
    with pytest.raises(ValueError, match="auto_clone"):
        bundle(auto_clone="false")
    with pytest.raises(ValueError, match="bridge_url"):
        bundle(
            "multilexsum",
            generation_backend="bridge",
            optimization_method="step3_promptfoo",
            bridge_url="http://localhost:8777/generate",
        )
    assert len(bundle(train_model_params=True)["param"].parameters()) == 2


def test_openrouter_run_never_routes_an_existing_openai_key_to_another_service(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-original")
    monkeypatch.setenv("OPENROUTER_API_KEY", "other-service")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setattr(BenchRunner, "_run_job", lambda *a, **k: pytest.fail("unexpected launch"))
    cfg = load_config("configs/dea_openrouter.yaml")
    cfg.tasks = [TaskConfig(id="dea:demo")]
    cfg.trainers = []
    cfg.runs_dir = str(tmp_path)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        BenchRunner(cfg).run()
    import os

    assert os.environ["OPENAI_BASE_URL"] == "https://api.openai.com/v1"
