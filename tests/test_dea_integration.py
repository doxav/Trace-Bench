"""Use the real pinned DEA sources. No provider calls unless explicitly enabled."""

import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from trace_bench.config import load_config
from trace_bench.llm import DEFAULT_OPENROUTER_MODEL
from trace_bench.registry import load_task_bundle
from trace_bench.runner import BenchRunner


@pytest.fixture
def dea(monkeypatch, tmp_path):
    root = os.environ.get("DEA_TEST_ROOT")
    if not root:
        pytest.skip("set DEA_TEST_ROOT to a complete DEA checkout")
    from trace_bench.dea.runtime import load_skeleton

    monkeypatch.setenv("DEA_REPO_ROOT", root)
    monkeypatch.setenv("OPENROUTER_API_KEY", "unit-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "unit-secret")
    monkeypatch.setenv("TRACE_LITELLM_MODEL", DEFAULT_OPENROUTER_MODEL)
    monkeypatch.setenv("DEA_EMBEDDING_BACKEND", "hf")
    monkeypatch.setenv("DEA_EMBEDDING_MODEL", "local-test")
    monkeypatch.chdir(tmp_path)
    return load_skeleton(Path(root))


def run_one(tmp_path, **options):
    b = load_task_bundle("dea:demo", ".", options)
    g = b["guide"]
    g.set_trace_bench_context(mode="real", artifacts_dir=str(tmp_path))
    x = b["train_dataset"]["inputs"][0]
    info = b["train_dataset"]["infos"][0]
    output = b["param"](x)
    scalar, feedback = g(x, output.data, info)
    vector = g.get_score_dict(x, output, info)
    assert scalar == vector["score"] and feedback
    (metrics,) = (tmp_path / "dea").glob("*/metrics.json")
    assert "unit-secret" not in metrics.read_text()
    assert json.loads(metrics.read_text())["metrics"] == vector
    return vector


def fake_generation(monkeypatch):
    import requests

    bodies = []

    def post(url, *, json, headers, timeout):
        assert url == "https://openrouter.ai/api/v1/chat/completions"
        assert headers["Authorization"] == "Bearer unit-secret"
        assert json["model"] == DEFAULT_OPENROUTER_MODEL.removeprefix("openrouter/")
        assert 0 < json["max_tokens"] <= 384
        assert "gold_summary" not in str(json)
        bodies.append(json)
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {
                "choices": [
                    {"message": {"content": "# Report\n\n## Findings\nWater use fell by 12%."}}
                ],
                "usage": {"prompt_tokens": 41, "completion_tokens": 10, "total_tokens": 51},
            },
        )

    monkeypatch.setattr(requests, "post", post)
    return bodies


def test_real_dea_environment_with_in_memory_embeddings(dea, tmp_path, monkeypatch):
    from common.env.IR_CPS_TechSynthesis import env

    class Encoder:
        def embed_query(self, text):
            return [1.0, float("water" in text.lower()), float(len(text) % 7)]

    monkeypatch.setattr(env.DocumentStructure, "embedding_model_cls", Encoder())
    monkeypatch.setattr(env.DocumentStructure, "embedding_model_cls_name", "local-test")
    bodies = fake_generation(monkeypatch)
    metrics = run_one(tmp_path, initial_model_params={"generation_max_tokens": 384})
    assert len(bodies) == 1
    assert metrics["dea_status_ok"] == 1
    assert 0 < metrics["dea_composite"] <= 1
    assert metrics["llm_calls"] == 1
    assert metrics["total_tokens"] == 51


def test_failed_native_embeddings_are_not_valid_scores(dea, tmp_path, monkeypatch):
    from common import doc_eval

    monkeypatch.setattr(doc_eval, "DEA_evaluation", lambda *a, **kw: {"status": "error"})
    fake_generation(monkeypatch)
    with pytest.raises(RuntimeError, match="DEA"):
        run_one(tmp_path)


def test_judge_flag_tool_target_and_no_second_evaluation(dea, tmp_path, monkeypatch):
    calls = []

    def bridge(row, url, timeout_seconds):
        assert row["algorithm"] == "raptor"
        assert "gold_summary" not in row and "context" not in row
        return "A summary.", 0.5, {"trace": {"rounds": [{}], "tool_calls": [{}]}}

    def evaluate(outputs, *, use_dea_judge):
        calls.append(use_dea_judge)
        return {"score": 0.72, "dea_status_ok": 1, "dea_judge_ran": 1}, "ok"

    monkeypatch.setattr(dea, "bridge_generate", bridge)
    monkeypatch.setattr(dea, "aggregate_dea_batch", evaluate)
    metrics = run_one(
        tmp_path,
        generation_backend="bridge",
        optimize_target="tool",
        target_model_id="summarizer---raptor",
        initial_tool_params={"algorithm": "raptor"},
        optimization_method="direct_dea_judge",
    )
    assert metrics["score"] == 0.72 and calls == [True]


def test_direct_judge_is_separate_from_generator(dea, tmp_path, monkeypatch):
    calls = fake_generation(monkeypatch)

    def complete(self, **kwargs):
        assert self.model == "test-judge"
        assert "Water use" in kwargs["user_prompt"]
        return '{"score": 0.7, "metrics": {"accuracy": 0.8}, "feedback": "Check units."}'

    monkeypatch.setattr(dea.OpenAICompatJudgeClient, "complete", complete)
    scores = run_one(tmp_path, optimization_method="direct_llm_judge", judge_model="test-judge")
    assert len(calls) == 1 and scores["judge_score"] == 0.7 and scores["accuracy"] == 0.8


@pytest.mark.parametrize("step", [2, 3])
def test_promptfoo_preparation_and_parsing(dea, tmp_path, monkeypatch, step):
    calls = []
    config = tmp_path / "check.yaml"
    config.write_text("providers: [echo]")
    monkeypatch.setattr(dea, "bridge_generate", lambda *a, **kw: ("Generated.", 0.2, {}))

    def fake_run(command, **kwargs):
        calls.append(command)
        parts = command
        with Path(parts[parts.index("-t") + 1]).open() as f:
            (row,) = csv.DictReader(f)
        assert row.get("candidate_answer", "") == ("Generated." if step == 2 else "")
        assert row["request_prompt"]
        result = {
            "vars": {"task_id": row["task_id"]},
            "success": False,
            "score": 0.83,
            "namedScores": {"content": 0.52},
            "gradingResult": {"score": 0.0, "pass": False},
        }
        if step == 3:
            result["response"] = {
                "output": "Live answer.",
                "tokenUsage": {"numRequests": 2, "total": 43},
                "metadata": {"toolCallCount": 1},
                "cost": 0.001,
            }
        Path(parts[parts.index("--output") + 1]).write_text(
            json.dumps({"results": {"results": [result]}})
        )
        return SimpleNamespace(returncode=100)

    monkeypatch.setattr("trace_bench.dea.promptfoo.subprocess.run", fake_run)
    metrics = run_one(
        tmp_path,
        optimization_method=f"step{step}_promptfoo",
        generation_backend="bridge",
        target_model_id="test-pipe",
        promptfoo_config=str(config),
    )
    assert len(calls) == 1 and metrics["promptfoo_score"] == 0.83
    assert metrics["promptfoo_pass"] == 0 and metrics["content"] == 0.52
    if step == 3:
        assert metrics["llm_calls"] == 2 and metrics["tool_calls"] == 1
        assert metrics["total_tokens"] == 43 and metrics["cost"] == 0.001


@pytest.mark.parametrize("name", ["bigsurvey", "multilexsum", "arxiv", "latex", "patent"])
def test_upstream_dataset_layout(dea, name):
    b = load_task_bundle("dea:" + name, ".")
    root = Path(os.environ["DEA_REPO_ROOT"])
    for split in ("train_dataset", "validate_dataset", "test_dataset"):
        row = b[split]["infos"][0][0]
        assert (root / row["dea_solution_path"]).is_file()
        assert row["dataset"] == name
        assert "gold_summary" not in b[split]["inputs"][0]


@pytest.mark.skipif(
    os.getenv("DEA_RUN_OPENROUTER") != "1", reason="paid live test, opt in explicitly"
)
def test_live_openrouter_matrix(tmp_path):
    assert os.getenv("OPENROUTER_API_KEY"), "missing OPENROUTER_API_KEY"
    cfg = load_config("configs/dea_openrouter.yaml")
    cfg.runs_dir = str(tmp_path)
    summary = BenchRunner(cfg).run()
    path = tmp_path / summary.run_id
    with (path / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    for row in rows:
        assert row["status"] == "ok", row["feedback"]
        assert row["score_test"]
        files = list((path / "jobs" / row["job_id"]).glob("artifacts/dea/*/metrics.json"))
        assert files
        assert all(json.loads(p.read_text())["metrics"]["dea_status_ok"] == 1 for p in files)


def test_no_mixing_embedding_spaces(dea, tmp_path, monkeypatch):
    from trace_bench.dea.evaluation import prepare_reference

    original = {
        "embedding2_model": "unrelated",
        "plan_embedding_2": [1, 2],
        "target_file_path": "cached.json",
        "plan": [{"section": "one", "content": "text"}],
    }
    source = tmp_path / "original.json"
    source.write_text(json.dumps(original))
    row = {"dea_solution_path": str(source)}
    prepare_reference(Path(dea.repo_root()), row, tmp_path, 0)
    fresh = json.loads(Path(row["dea_solution_path"]).read_text())
    assert "plan_embedding_2" not in fresh and "target_file_path" not in fresh
    assert fresh["plan"] == original["plan"]
    assert json.loads(source.read_text()) == original


def test_optimizer_proposal_reaches_generation_and_test_only_once(dea, tmp_path, monkeypatch):
    """A scripted optimizer and candidate let us assert exact state and example flows."""
    import litellm
    import requests

    optimized = "Report source units."
    calls = []
    prompts = []

    def propose(model, messages, **kwargs):
        prompts.append(messages[-1]["content"])
        msg = json.dumps({"suggestion": {"system_prompt": optimized}})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=msg))])

    def generate(url, json, **kwargs):
        system, user = json["messages"]
        calls.append((system["content"], user["content"]))
        answer = "good" if system["content"] == optimized else "initial"
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {
                "choices": [{"message": {"content": answer}}],
            },
        )

    def grade(outputs, **kwargs):
        score = 0.8 if outputs[0]["candidate_answer"] == "good" else 0.2
        return {"score": score, "dea_status_ok": 1}, "Include the original units."

    monkeypatch.setattr(litellm, "completion", propose)
    monkeypatch.setattr(requests, "post", generate)
    monkeypatch.setattr(dea, "aggregate_dea_batch", grade)
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/dea_openrouter.yaml")
    cfg.runs_dir, cfg.job_timeout = str(tmp_path), 0
    cfg.trainers = cfg.trainers[1:]
    run = BenchRunner(cfg).run()
    folder = tmp_path / run.run_id
    with (folder / "results.csv").open() as f:
        (row,) = csv.DictReader(f)
    assert row["status"] == "ok", row["feedback"]
    assert prompts and "Include the original units." in prompts[0]
    assert "Route 7" not in str(prompts) and "unit-secret" not in str(prompts)
    assert [p for p, q in calls if "Route 7" in q] == [optimized]
    assert float(row["score_val_initial"]) == 0.2
    assert float(row["score_val_final"]) == float(row["score_test"]) == 0.8
    assert not any(b"unit-secret" in p.read_bytes() for p in folder.rglob("*") if p.is_file())


def test_stock_promptfoo_uses_only_this_batch_without_dotenv(dea, tmp_path, monkeypatch):
    import yaml

    from trace_bench.dea import promptfoo
    from trace_bench.dea.task import Options

    base = tmp_path / "upstream"
    base.mkdir()
    config = base / "multilexsum.step2.dea.yaml"
    original = """commandLineOptions: {envPath: [.env]}
tests: file://./datasets/multilexsum/step2_output.csv
providers: [echo]
defaultTest:
  assert:
    - type: python
      value: file://./assertions/dea_metrics.py
"""
    config.write_text(original)
    monkeypatch.setattr(dea, "__file__", str(base / "entry.py"))

    def inspect(cmd, **kwargs):
        path = Path(cmd[cmd.index("-c") + 1])
        payload = yaml.safe_load(path.read_text())
        assert path.parent == tmp_path
        assert "tests" not in payload
        assert "envPath" not in payload.get("commandLineOptions", {})
        assert (
            payload["defaultTest"]["assert"][0]["value"]
            == (base / "assertions/dea_metrics.py").as_uri()
        )
        record = {
            "vars": {"task_id": "example"},
            "score": 0.52,
            "success": False,
            "failureReason": 1,
            "namedScores": {"dea_status_ok": 1},
        }
        Path(cmd[cmd.index("--output") + 1]).write_text(json.dumps({"results": [record]}))
        return SimpleNamespace(returncode=100)

    monkeypatch.setattr(promptfoo.subprocess, "run", inspect)
    opts = Options(task_id="multilexsum", optimization_method="step2_promptfoo")
    scores, _ = promptfoo.evaluate(dea, opts, [{"row": {"task_id": "example"}}], tmp_path)
    assert scores["promptfoo_score"] == 0.52
    assert config.read_text() == original


@pytest.mark.skipif(not os.getenv("DEA_TEST_ENCODER"), reason="optional local SentenceTransformer")
@pytest.mark.parametrize("name", ["multilexsum", "bigsurvey", "arxiv", "latex", "patent"])
def test_native_encoder_with_upstream_data(dea, name, tmp_path, monkeypatch):
    """Real DEA and sentence embeddings. The only simulated step is generation."""
    monkeypatch.setenv("DEA_EMBEDDING_MODEL", os.environ["DEA_TEST_ENCODER"])
    calls = fake_generation(monkeypatch)
    b = load_task_bundle("dea:" + name, ".", {"max_generation_tokens": 384})
    guide = b["guide"]
    guide.set_trace_bench_context(mode="real", artifacts_dir=tmp_path)
    data = b["train_dataset"]
    x, ref = data["inputs"][0], data["infos"][0]
    output = b["param"](x)
    metrics = guide.get_score_dict(x, output, ref)
    assert len(calls) == 1
    assert metrics["dea_status_ok"] == 1
    assert 0 <= metrics["dea_composite"] <= 1
