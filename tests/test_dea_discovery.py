"""DEA must be discoverable without the checkout, network access or LLM keys."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from trace_bench import cli, registry
from trace_bench.ui import app


def test_dea_opt_in_discovery_and_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "trace_bench.dea.task", None)
    monkeypatch.setenv("DEA_REPO_ROOT", str(tmp_path / "missing"))
    assert "dea" not in registry._parse_bench(None)
    specs = registry.discover_tasks(tmp_path, bench="internal+dea")
    ids = {s.id for s in specs if s.suite == "dea"}
    assert ids == {
        "dea:demo",
        "dea:arxiv",
        "dea:latex",
        "dea:bigsurvey",
        "dea:multilexsum",
        "dea:patent",
        "dea:custom",
    }
    assert any(s.suite == "internal" for s in specs)
    assert cli.main(["list-tasks", "--bench", "dea", "--root", str(tmp_path)]) == 0
    assert set(capsys.readouterr().out.splitlines()) == ids


def test_dea_cli_validate_does_not_silently_skip_the_task(tmp_path, monkeypatch, capsys):
    config = tmp_path / "config.yaml"
    config.write_text("tasks: ['dea:demo']\ntrainers: [PrioritySearch]\n", encoding="utf-8")
    monkeypatch.setattr(
        cli, "discover_trainers", lambda: [registry.TrainerSpec("PrioritySearch", "opto", True)]
    )
    load = Mock(side_effect=ValueError("invalid DEA configuration"))
    monkeypatch.setattr(cli, "load_task_bundle", load)
    assert cli.cmd_validate(str(config), str(tmp_path), bench="dea") == 1
    assert "invalid DEA configuration" in capsys.readouterr().out
    load.assert_called_once()


def test_dea_registry_routes_options_and_keeps_dataset_identity(tmp_path, monkeypatch):
    bundle = {
        "param": object(),
        "guide": object(),
        "train_dataset": {},
        "optimizer_kwargs": {},
        "metadata": {},
    }
    build = Mock(return_value=bundle)
    monkeypatch.setitem(
        sys.modules, "trace_bench.dea.task", SimpleNamespace(build_trace_problem=build)
    )
    options = {"optimization_method": "direct_dea", "batch_size": 3}
    assert registry.load_task_bundle("dea:multilexsum", tmp_path, options) is bundle
    build.assert_called_once_with(task_id="multilexsum", **options)
    assert "task_id" not in options
    with pytest.raises(ValueError, match="task_id"):
        registry.load_task_bundle("dea:demo", tmp_path, {"task_id": "patent"})
    with pytest.raises(ValueError, match="dea:typo"):
        registry.load_task_module("dea:typo", tmp_path)


def test_dea_ui_editor_forwards_eval_kwargs_and_keeps_key_server_side(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-secret")
    monkeypatch.setattr(app, "_import_gradio", lambda: None)
    base, key, model, _ = app._provider_ui_state("openrouter", "", "")
    assert key == ""
    assert "dea:demo" in app._discover_tasks_safe(str(tmp_path), "dea")
    editor = app._compose_editor_config(
        "real", ["dea:multilexsum"], ["PrioritySearch"], "openrouter", base, model, False
    )
    assert "test-secret" not in editor
    config = yaml.safe_load(editor)
    options = {"optimization_method": "direct_dea", "batch_size": 2}
    config["tasks"][0]["eval_kwargs"] = options
    run = Mock(return_value=("ok", "run-id"))
    monkeypatch.setattr(app, "_run_config", run)
    assert app._unified_run(str(tmp_path), ".", yaml.safe_dump(config), None, "", "editor") == (
        "ok",
        "run-id",
    )
    task = run.call_args.args[0].tasks[0]
    assert task.id == "dea:multilexsum"
    assert task.eval_kwargs == options


def test_ui_openrouter_never_copies_openai_credentials(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "for-openai-only")
    monkeypatch.setattr(app, "_colab_secret", lambda _: "")
    _, key, _ = app._provider_defaults("openrouter")
    assert not key
