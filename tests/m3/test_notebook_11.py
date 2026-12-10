"""notebooks/11_information_retrieval_with_HITL.ipynb runs end to end offline (stub mode, scripted reviewer).

Skips when the RAG corpus is not available offline (set TRACE_BENCH_RAG_DATA) or nbclient is missing.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = REPO_ROOT / "notebooks" / "11_information_retrieval_with_HITL.ipynb"


def test_notebook_11_runs_offline(tmp_path, monkeypatch):
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    pytest.importorskip("ipykernel")
    from trace_bench.examples.rag_research_team.corpus import load_corpus

    try:
        load_corpus(download=False)
    except FileNotFoundError:
        pytest.skip("RAG corpus not available offline (set TRACE_BENCH_RAG_DATA)")
    for key, value in {"TB_MODE": "stub", "TB_HUMAN": "scripted", "TB_LAUNCH_UI": "0", "TB_MAKE_VIDEO": "0",
                       "TB_RUNS_DIR": str(tmp_path / "runs"), "GRADIO_ANALYTICS_ENABLED": "False"}.items():
        monkeypatch.setenv(key, value)
    nb = nbformat.read(NOTEBOOK, as_version=4)
    nbclient.NotebookClient(nb, timeout=900, kernel_name="python3",
                            resources={"metadata": {"path": str(NOTEBOOK.parent)}}).execute()
    res = json.loads((tmp_path / "runs" / "results.json").read_text())
    assert res["mode"] == "stub" and res["splits"] == {"train": 6, "validate": 6, "test": 6}
    assert res["benchmark"]["jobs"] == 18 and len(res["test"]["per_case"]) == 6
    assert res["sessions"]["human"]["decisions"]["requests"] > 0
    assert res["sessions"]["auto"]["decisions"]["requests"] == 0
    for name in ("slide1_sessions.png", "slide2_benchmark.png", "slide3_test.png"):
        assert (tmp_path / "runs" / "figures" / name).stat().st_size > 10_000
