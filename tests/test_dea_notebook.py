"""Exercise the executable parts of the DEA Colab example without API traffic."""

import json
import os
import subprocess
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "10_dea_openrouter.ipynb"


def _cells():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    return {cell["id"]: cell for cell in notebook["cells"] if cell["cell_type"] == "code"}


def _execute(*ids, **scope):
    cells = _cells()
    for name in ids:
        exec("".join(cells[name]["source"]), scope)  # noqa: S102 - test our own notebook
    return scope


def test_dea_notebook_preserves_live_results_and_is_executable() -> None:
    """Check the saved execution alongside the portable cell sources."""
    cells = _cells()
    for name, cell in cells.items():
        assert isinstance(cell["execution_count"], int)
        assert all(output["output_type"] != "error" for output in cell["outputs"])
        assert "sk-or-" not in json.dumps(cell["outputs"])
        source = "".join(cell["source"])
        compile(source, name, "exec")
        assert "sk-or-" not in source and "--share" not in source
    live_results = json.dumps(cells["real"]["outputs"])
    assert "openrouter/qwen/qwen4-35b-a3b" in live_results
    assert all(trainer in live_results for trainer in ("NoOpTrainer", "PrioritySearch"))
    assert "serve_kernel_port_as_iframe" in "".join(cells["interface"]["source"])


def test_dea_notebook_reuses_patched_checkout(tmp_path, monkeypatch):
    repo = tmp_path / "existing"
    marker = repo / "trace_bench" / "dea" / "task.py"
    marker.parent.mkdir(parents=True)
    marker.touch()
    (repo / "notebooks").mkdir()
    monkeypatch.chdir(repo / "notebooks")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("unexpected git call"))
    assert _execute("options", "checkout")["ROOT"] == repo


def test_dea_notebook_default_has_no_provider_key(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENROUTER_API_KEY", "inherited")
    monkeypatch.setenv("OPENAI_API_KEY", "other")
    scope = _execute("options", "credentials", ROOT=tmp_path)
    assert scope["REAL_CLI"] is False and scope["REAL_UI"] is False
    assert not {"OPENROUTER_API_KEY", "OPENAI_API_KEY"} & scope["child_env"](False).keys()
    assert os.environ["OPENAI_API_KEY"] == "other"
    with pytest.raises(RuntimeError):
        scope["child_env"](True)


def test_dea_notebook_refuses_failed_jobs_even_when_cli_exits_zero(tmp_path):
    folder = tmp_path / "my run"
    folder.mkdir()
    output = f"Run dir: {folder}\nResults: {folder / 'results.csv'}\n"
    read = _execute("options", "commands", ROOT=tmp_path)["read_results"]
    csv_file = folder / "results.csv"
    csv_file.write_text("task_id,status\ndea:demo,failed\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="missing or incomplete"):
        read(output)
    csv_file.write_text("task_id,status\ndea:demo,ok\n", encoding="utf-8")
    run, rows = read(output)
    assert run == folder and rows == [{"task_id": "dea:demo", "status": "ok"}]


def test_dea_notebook_real_credentials_are_explicit_and_redacted(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-api-key")
    scope = _execute("options")
    scope.update(REAL_UI=True, COLAB=False)
    scope = _execute("credentials", "commands", **scope)
    assert scope["child_env"](True)["OPENROUTER_API_KEY"] == "test-api-key"
    assert scope["child_env"](True)["OPENAI_API_BASE"] == "https://openrouter.ai/api/v1"
    assert "OPENROUTER_API_KEY" not in scope["child_env"](False)
    assert "test-api-key" not in scope["redact"]("Problem with test-api-key")


def test_dea_notebook_refuses_stub_metrics_in_real_run(tmp_path):
    scope = _execute("options", "commands")
    metrics = tmp_path / "metrics.json"
    metrics.write_text('{"mode": "stub", "metrics": {"score": 1}}')
    with pytest.raises(RuntimeError, match="DEA"):
        scope["check_dea"]([metrics])
    metrics.write_text('{"mode": "real", "split": "validate", "metrics": {"dea_status_ok": 1}}')
    test = tmp_path / "test.json"
    test.write_text('{"mode": "real", "split": "test", "metrics": {"dea_status_ok": 1}}')
    assert scope["check_dea"]([metrics, test]) == test


def test_dea_notebook_applies_supplied_patch_offline(tmp_path, monkeypatch):
    """Run the fresh-Colab path with local Git and no remote or API calls."""
    monkeypatch.chdir(tmp_path)
    upstream = tmp_path / "upstream"
    subprocess.run(["git", "init", "-q", str(upstream)], check=True)
    git = ["git", "-C", str(upstream), "-c", "user.email=test@example.org", "-c", "user.name=Test"]
    subprocess.run(git + ["commit", "--allow-empty", "-qm", "base"], check=True)
    rev = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
    path = Path("trace_bench/dea/task.py")
    (upstream / path.parent).mkdir(parents=True)
    (upstream / path).write_text("# new adapter\n", encoding="utf-8")
    subprocess.run(git + ["add", str(path)], check=True)
    patch = subprocess.check_output(git + ["diff", "--cached"])
    opts = _execute("options")
    (tmp_path / opts["PATCH"]).write_bytes(patch)
    opts.update(TB_REV=rev, COLAB=False)
    original = subprocess.run

    def local_run(cmd, **kwargs):
        if "fetch" in cmd:
            assert cmd[-2:] == ["https://github.com/doxav/Trace-Bench.git", rev]
            cmd = [*cmd[:-2], str(upstream), rev]
        return original(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "run", local_run)
    result = _execute("checkout", **opts)
    assert (result["ROOT"] / path).read_text() == "# new adapter\n"


def test_dea_notebook_dataset_dropdown_keeps_both_real_modes_opt_in():
    options = "".join(_cells()["options"]["source"])
    default = _execute("options")
    assert default["DATASET"] == "demo"
    assert default["LIVE"] == "configs/dea_openrouter.yaml"
    chosen = {}
    exec(options.replace('DATASET = "demo"', 'DATASET = "multilexsum"'), chosen)  # noqa: S102
    assert chosen["LIVE"] == "configs/dea_multilexsum.yaml"
    assert chosen["SMOKE"] == default["SMOKE"] == "configs/dea_smoke.yaml"
    assert chosen["REAL_CLI"] is False and chosen["REAL_UI"] is False
