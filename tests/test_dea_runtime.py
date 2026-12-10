"""Exercise DEA bootstrap on real local Git objects, even on offline CI."""

import importlib.util
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType

import pytest

from trace_bench.dea import runtime


def _checkout(root):
    bundle = root / "scripts" / "promptfoo_openwebui_eval"
    (bundle / "lib").mkdir(parents=True)
    (root / "common").mkdir()
    (root / "config.py").touch()
    (root / "output").mkdir()
    (root / "output/example.json").write_text("{}")
    (root / "__init__.py").touch()
    (root / "common/doc_eval.py").write_text("value = 40\n")
    (bundle / "lib/__init__.py").touch()
    (bundle / "lib/bundle_common.py").write_text("offset = 2\n")
    (bundle / "trace_openwebui_dea_skeleton.py").write_text(
        "from lib.bundle_common import offset\n"
        "def evaluate():\n"
        "    from common.doc_eval import value\n"
        "    return value + offset\n"
    )
    return root


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    for key in ("DEA_REPO_ROOT", "DEA_REPO_PATH"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    monkeypatch.setattr(runtime, "DEA_URL", str(tmp_path / "missing-repo"))
    original = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: None if name == "document_embedding_analysis" else original(name),
    )


def test_explicit_and_environment_roots_win_over_network(tmp_path, monkeypatch):
    root = _checkout(tmp_path / "dea")
    monkeypatch.setenv("DEA_REPO_ROOT", str(root))
    assert runtime.resolve_root(auto_clone=False) == root
    other = _checkout(tmp_path / "other")
    assert runtime.resolve_root(other) == other
    with pytest.raises(FileNotFoundError, match="DEA"):
        runtime.resolve_root(tmp_path / "bad")


def test_complete_importable_package_needs_no_checkout(tmp_path, monkeypatch):
    root = _checkout(tmp_path / "document_embedding_analysis")
    spec = importlib.util.spec_from_file_location(
        "document_embedding_analysis", root / "__init__.py"
    )
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: spec)
    assert runtime.resolve_root(auto_clone=False) == root
    # Some wheels only contain common/, without the standalone evaluation code.
    (root / "common/doc_eval.py").unlink()
    with pytest.raises(FileNotFoundError, match="DEA_REPO_ROOT"):
        runtime.resolve_root(auto_clone=False)


def test_offline_cache_miss_does_not_start_git(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("Git was invoked"))
    with pytest.raises(FileNotFoundError, match="DEA_REPO_ROOT"):
        runtime.resolve_root(auto_clone=False)


def _git(root, *args):
    return subprocess.check_output(
        ["git", "-c", "user.email=test@example.org", "-c", "user.name=test", *args],
        cwd=root,
        text=True,
    ).strip()


def test_concurrent_cold_cache_uses_pinned_revision_and_works_offline(tmp_path, monkeypatch):
    source = _checkout(tmp_path / "upstream")
    (source / "data").mkdir()
    (source / "data/large.txt").write_text("skip this")
    _git(source, "init", "-q")
    _git(source, "add", ".")
    _git(source, "commit", "-qm", "first")
    revision = _git(source, "rev-parse", "HEAD")
    (source / "common/doc_eval.py").write_text("value = 777\n")
    _git(source, "commit", "-qam", "newer head")
    monkeypatch.setattr(runtime, "DEA_URL", str(source))
    monkeypatch.setattr(runtime, "DEA_REV", revision)

    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(lambda _: runtime.resolve_root(), range(4)))
    root = paths[0]
    assert len(set(paths)) == 1
    assert _git(root, "rev-parse", "HEAD") == revision
    assert (root / "common/doc_eval.py").read_text() == "value = 40\n"
    assert not (root / "data/large.txt").exists()
    assert (root / "output/example.json").exists()
    source.rename(tmp_path / "offline")
    assert runtime.resolve_root(auto_clone=False) == root
    (root / "common/doc_eval.py").unlink()
    with pytest.raises(RuntimeError, match="cache"):
        runtime.resolve_root()


def test_failed_fetch_does_not_publish_broken_checkout():
    with pytest.raises(RuntimeError, match="DEA_REPO_ROOT"):
        runtime.resolve_root()
    with pytest.raises(FileNotFoundError):
        runtime.resolve_root(auto_clone=False)


@pytest.fixture
def isolated_imports(monkeypatch):
    # An earlier integration test may already have loaded a real checkout.
    paths = [
        p
        for p in sys.path
        if not any(
            (Path(p) / name).is_file()
            for name in (
                "common/doc_eval.py",
                "lib/bundle_common.py",
                "config.py",
            )
        )
    ]
    monkeypatch.setattr(sys, "path", paths)
    names = {
        "common",
        "common.doc_eval",
        "lib",
        "lib.bundle_common",
        "config",
        runtime._MODULE_NAME,
    }
    names.update(key for key in sys.modules if key.startswith(("common.", "lib.")))
    for name in names:
        monkeypatch.setitem(sys.modules, name, None)
        del sys.modules[name]
    monkeypatch.setenv("DEA_REPO_ROOT", "")


def test_skeleton_lazy_imports_and_single_root(tmp_path, isolated_imports):
    from trace_bench.registry import load_task_module

    # Loading HF-QA first must leave DEA's top-level common namespace available.
    assert load_task_module("hf:gsm8k", ".").__name__ == "benchmarks.hf_qa.hf_qa_loader"
    root = _checkout(tmp_path / "checkout")
    module = runtime.load_skeleton(root)
    assert module.evaluate() == 42
    assert os.environ["DEA_REPO_ROOT"] == str(root)
    del os.environ["DEA_REPO_ROOT"]
    assert runtime.load_skeleton(root) is module
    assert os.environ["DEA_REPO_ROOT"] == str(root)
    with pytest.raises(RuntimeError, match="process"):
        runtime.load_skeleton(_checkout(tmp_path / "other"))


@pytest.mark.parametrize("name", ["lib", "common", "common.doc_eval", "config"])
def test_foreign_modules_cannot_silently_override_dea(tmp_path, isolated_imports, name):
    foreign = ModuleType(name)
    foreign.__file__ = str(tmp_path / "unrelated.py")
    sys.modules[name] = foreign
    with pytest.raises(RuntimeError, match=name):
        runtime.load_skeleton(_checkout(tmp_path / "checkout"))
    assert sys.modules[name] is foreign


def test_failed_import_can_be_retried_with_a_different_checkout(tmp_path, isolated_imports):
    root = _checkout(tmp_path / "broken")
    script = root / "scripts/promptfoo_openwebui_eval/trace_openwebui_dea_skeleton.py"
    script.write_text(script.read_text() + "raise ImportError('missing dependency')\n")
    before = sys.path.copy()
    with pytest.raises(ImportError, match="missing dependency"):
        runtime.load_skeleton(root)
    assert sys.path == before
    assert runtime.load_skeleton(_checkout(tmp_path / "fixed")).evaluate() == 42
