"""Resolve the optional DEA source tree at first use, never at discovery time."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from types import ModuleType

DEA_URL = "https://github.com/doxav/document_embedding_analysis.git"
DEA_REV = "c1ad9dc8c26347e173b2f240ea7f55b4e7e5f657"
_BUNDLE = Path("scripts/promptfoo_openwebui_eval")
_SCRIPT = _BUNDLE / "trace_openwebui_dea_skeleton.py"
_MODULE_NAME = "trace_bench.dea._skeleton"
_LOCK = RLock()


def _complete(root: Path) -> bool:
    """Check that the upstream evaluator and its core modules exist."""
    return all(
        (root / p).is_file()
        for p in (
            _SCRIPT,
            _BUNDLE / "lib/bundle_common.py",
            "common/doc_eval.py",
        )
    )


def _git(directory: Path, *args: str) -> str:
    """Run bounded, noninteractive Git commands for the DEA cache."""
    try:
        return subprocess.run(
            ["git", *args],
            cwd=directory,
            check=True,
            capture_output=True,
            text=True,
            timeout=240,
            env=dict(os.environ, GIT_TERMINAL_PROMPT="0"),
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(
            f"DEA Git {args[0]} failed. Check Git and network access or set "
            "DEA_REPO_ROOT to a local checkout."
        ) from exc


def _populate_cache(target: Path) -> None:
    """Fetch the pinned sources and publish the completed checkout atomically."""
    # Each process builds a private checkout. Publish atomically only when
    # ready, so another worker can never import a half-downloaded module.
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        root = Path(tmp) / "source"
        root.mkdir()
        _git(root, "init", "-q")
        _git(root, "remote", "add", "origin", DEA_URL)
        _git(
            root,
            "sparse-checkout",
            "set",
            "--cone",
            "common",
            "output",
            _BUNDLE.as_posix(),
        )
        _git(
            root,
            "fetch",
            "--depth=1",
            "--filter=blob:none",
            "--no-tags",
            "origin",
            DEA_REV,
        )
        _git(root, "checkout", "--detach", DEA_REV)
        if not _complete(root):
            raise RuntimeError(
                "Incomplete DEA checkout. Set DEA_REPO_ROOT to a full checkout."
            )
        try:
            root.rename(target)
        except OSError:
            if not target.is_dir():  # Otherwise another process won the race.
                raise


def resolve_root(
    repo_root: str | Path | None = None, *, auto_clone: bool = True
) -> Path:
    """Prefer an explicit path or installed sources, then a revision-specific cache."""
    selected = repo_root or os.getenv("DEA_REPO_ROOT") or os.getenv("DEA_REPO_PATH")
    if selected:
        root = Path(selected).expanduser().resolve()
        if not _complete(root):
            raise FileNotFoundError(
                f"Incomplete DEA checkout at {root}. Check DEA_REPO_ROOT."
            )
        return root

    spec = importlib.util.find_spec("document_embedding_analysis")
    if spec and spec.origin:
        root = Path(spec.origin).resolve().parent
        if _complete(root):
            return root

    cache = Path(os.getenv("XDG_CACHE_HOME") or "~/.cache").expanduser().resolve()
    target = cache / "trace-bench" / "dea" / DEA_REV
    with _LOCK:
        if not target.exists():
            if not auto_clone:
                raise FileNotFoundError(
                    "No DEA installation or cache. Set DEA_REPO_ROOT."
                )
            _populate_cache(target)
        if not _complete(target) or _git(target, "rev-parse", "HEAD") != DEA_REV:
            raise RuntimeError(
                f"Invalid DEA cache at {target}. Remove it or set DEA_REPO_ROOT."
            )
    return target


def _check_imports(root: Path) -> None:
    """Detect incompatible stand-alone packages before DEA imports them."""
    # The standalone script uses absolute imports, including lazy imports
    # in the scorer. Never let an unrelated package supply their code.
    config = sys.modules.get("config")
    if config is not None:
        source = getattr(config, "__file__", None)
    else:
        spec = importlib.util.find_spec("config")
        source = spec.origin if spec else None
    if source and Path(source).resolve() != root / "config.py":
        raise RuntimeError("config conflicts with DEA. Start a fresh process.")
    for name, expected in (
        ("common", root / "common"),
        ("lib", root / _BUNDLE / "lib"),
    ):
        for key, module in sys.modules.copy().items():
            if key == name or key.startswith(name + "."):
                file = getattr(module, "__file__", None)
                if file and not Path(file).resolve().is_relative_to(expected):
                    raise RuntimeError(
                        f"{key} conflicts with DEA. Start a fresh process."
                    )
        spec = importlib.util.find_spec(name)
        paths = list(spec.submodule_search_locations or ()) if spec else []
        if not paths or Path(paths[0]).resolve() != expected:
            raise RuntimeError(f"{name} conflicts with DEA. Start a fresh process.")


def load_skeleton(root: Path) -> ModuleType:
    """Bind one DEA source tree per process, including Promptfoo child processes."""
    root = root.resolve()
    script = root / _SCRIPT
    with _LOCK:
        module = sys.modules.get(_MODULE_NAME)
        if module is not None:
            if Path(module.__file__).resolve() != script:
                raise RuntimeError("Changing DEA checkouts requires a fresh process.")
            os.environ["DEA_REPO_ROOT"] = str(root)
            return module

        # DEA's standalone script prepends cwd and scripts/ to sys.path.
        # Keep only the two directories needed for its lazy imports.
        original = sys.path[:]
        for directory in (script.parent, root):
            path = str(directory)
            if path in sys.path:
                sys.path.remove(path)
            sys.path.insert(0, path)
        required = sys.path[:]
        loaded = set(sys.modules)
        try:
            _check_imports(root)
            spec = importlib.util.spec_from_file_location(_MODULE_NAME, script)
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot load DEA from {script}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[_MODULE_NAME] = module
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(_MODULE_NAME, None)
            # A missing opto dependency can fail after lib was imported.
            for name in set(sys.modules) - loaded:
                if name.partition(".")[0] in {"lib", "common", "config"}:
                    path = getattr(sys.modules.get(name), "__file__", None)
                    if path and Path(path).resolve().is_relative_to(root):
                        sys.modules.pop(name, None)
            sys.path[:] = original
            raise
        sys.path[:] = required
        os.environ["DEA_REPO_ROOT"] = str(root)
        return module
