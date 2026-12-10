"""GEPA-style ``optimize_anything`` as a Trace-Bench trainer, on any task.

WHY THIS EXISTS
---------------
Two implementations of the ``optimize_anything`` API exist:

* OpenTrace ``opto.features.optimize_anything`` (branch ``experimental``):
  proposals come from a Trace optimiser (OptoPrimeV2 / OptoPrime) through
  ``TraceOptimizerBackend``; the best candidate is chosen on ``dataset``
  and ``valset`` is only scored once at the end;
* the ``gepa`` package (``pip install gepa``): reflective LLM proposals,
  Pareto candidate selection on ``valset``, multi-objective tracking from
  ``side_info["scores"]``.

Trace-Bench's ``GEPA-Base`` / ``GEPA-UCB`` / ``GEPA-Beam`` aliases point to
``opto.features.gepa``, which exists on some OpenTrace branches only (not
``main``, not ``experimental``, not the PyPI release); elsewhere they resolve
to ``ParetobasedPS``. This trainer gives every task a GEPA path that does not
depend on that module and records which backend ran.

How a task becomes a candidate: every trainable parameter of the bundle's
model is one text component (``{name: str(value)}``; non-string values are
JSON-encoded and decoded back to their original type). ``params=[...]``
restricts optimisation to some of them; the others stay frozen. The
evaluator sets the candidate, runs the task's agent, and calls the task's
guide; the guide's feedback goes to ``side_info["feedback"]`` and, when the
guide reports several metrics, ``get_score_dict`` goes to
``side_info["scores"]`` (lower-is-better metrics from the bundle's
``ObjectiveConfig.minimize`` are negated, as GEPA expects higher-is-better).

YAML::

    trainers:
      - id: OptimizeAnythingTrainer
        params_variants:
          - backend: auto          # auto | opentrace | gepa
            max_metric_calls: 40
            params: [meta_instructions]   # optional subset
"""
from __future__ import annotations

import importlib
import json
import math
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    from opto.trainer.algorithms.algorithm import Trainer as _TrainerBase
except Exception:  # pragma: no cover
    _TrainerBase = object  # type: ignore[assignment,misc]

__all__ = ["OptimizeAnythingTrainer", "available_backends", "candidate_from_model"]

_BACKEND_MODULES = {
    "opentrace": "opto.features.optimize_anything",
    "gepa": "gepa.optimize_anything",
}


def available_backends() -> List[str]:
    out = []
    for name, mod in _BACKEND_MODULES.items():
        try:
            m = importlib.import_module(mod)
            if callable(getattr(m, "optimize_anything", None)):
                out.append(name)
        except Exception:
            continue
    return out


def _param_key(p: Any, i: int) -> str:
    name = getattr(p, "name", None) or getattr(p, "py_name", None) or f"param{i}"
    return str(name)


def _short(name: str) -> str:
    return name.split(":", 1)[0]


def _encode(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value)


def _decode(original: Any, text: Any) -> Any:
    if isinstance(original, str):
        return str(text)
    from trace_bench.trainers._external_utils import coerce_like

    value = json.loads(text) if isinstance(text, str) else text
    return coerce_like(original, value)


def candidate_from_model(model: Any, params: Optional[Sequence[str]] = None) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """``({name: text}, {name: node})`` for the trainable parameters selected by ``params``.

    ``params`` entries match a full node name (``meta_instructions:0``) or its
    base (``meta_instructions``). Unknown names raise ``ValueError``.
    """
    from trace_bench.trainers._external_utils import collect_trainable_parameters

    nodes = collect_trainable_parameters(model)
    by_name = {_param_key(p, i): p for i, p in enumerate(nodes)}
    if params:
        wanted = [str(x) for x in params]
        chosen = {k: v for k, v in by_name.items() if k in wanted or _short(k) in wanted}
        missing = [w for w in wanted if not any(k == w or _short(k) == w for k in by_name)]
        if missing:
            raise ValueError(f"unknown parameter(s) {missing}; trainable: {sorted(by_name)}")
        by_name = chosen
    return {k: _encode(p.data) for k, p in by_name.items()}, by_name


def _set(node: Any, value: Any) -> None:
    setter = getattr(node, "_set", None)
    if callable(setter):
        setter(value)
    else:
        node._data = value


def _identity_proposer(candidate, *args, **kwargs):
    """Offline/stub proposer: returns the candidate unchanged (no LLM call)."""
    return dict(candidate) if isinstance(candidate, dict) else candidate


class OptimizeAnythingTrainer(_TrainerBase):  # type: ignore[misc]
    """Run ``optimize_anything`` (OpenTrace experimental or ``gepa``) on a task bundle."""

    USES_TRACE_OPTIMIZER = False
    EXTERNAL_REQUIRES: List[str] = []  # OpenTrace experimental, or `pip install gepa`

    def __init__(self, agent: Any, optimizer: Any = None, logger: Any = None, **kwargs: Any) -> None:
        try:
            super().__init__(agent, logger=logger, **kwargs)
        except (TypeError, AssertionError):
            # opto's Trainer only accepts trace.Module agents; many tasks expose
            # a bare ParameterNode, which this trainer handles itself.
            pass
        self.param = agent
        self.logger = logger
        self.result: Any = None
        self.history: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    def _resolve_backend(self, backend: str) -> Tuple[str, Any]:
        order = ["opentrace", "gepa"] if backend == "auto" else [backend]
        for name in order:
            if name not in _BACKEND_MODULES:
                raise ValueError(f"backend must be auto|opentrace|gepa, got {backend!r}")
            try:
                return name, importlib.import_module(_BACKEND_MODULES[name])
            except Exception:
                continue
        raise ImportError(
            "optimize_anything is not available: install OpenTrace from the 'experimental' branch "
            "(opto.features.optimize_anything) or `pip install gepa`."
        )

    def _make_evaluator(self, guide: Any, nodes: Dict[str, Any], originals: Dict[str, Any],
                        score_keys_minimize: frozenset, fail_score: float, with_scores: bool) -> Callable[..., Any]:
        from trace_bench.runner import _extract_response

        def evaluator(candidate: Any, example: Any = None, *args: Any, **kwargs: Any):
            if isinstance(candidate, dict):
                for k, text in candidate.items():
                    if k in nodes:
                        _set(nodes[k], _decode(originals[k], text))
            ex = example if isinstance(example, dict) else {"input": example, "info": None}
            x, info = ex.get("input"), ex.get("info")
            side: Dict[str, Any] = {"Input": str(x)[:2000]}
            try:
                response = _extract_response(self.param, x)
                score, feedback = guide(x, response, info)
                score = float(score)
                if not math.isfinite(score):
                    score = fail_score
                side.update({"Output": str(response)[:2000], "feedback": str(feedback)[:4000]})
                if with_scores:
                    try:
                        sd = guide.get_score_dict(x, response, info)
                        side["scores"] = {str(m): (-float(v) if m in score_keys_minimize else float(v))
                                          for m, v in dict(sd).items()}
                    except Exception as exc:
                        side["scores_error"] = f"{type(exc).__name__}: {exc}"
            except Exception as exc:
                score = fail_score
                side["error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
            self.history.append({"score": score, "example": ex.get("index"), "side_keys": sorted(side),
                                 "scores": side.get("scores"),
                                 "candidate": dict(candidate) if isinstance(candidate, dict) else candidate})
            return score, side

        return evaluator

    # ------------------------------------------------------------------
    def train(
        self,
        guide: Any,
        train_dataset: Dict[str, Any],
        *,
        validate_dataset: Optional[Dict[str, Any]] = None,
        mode: str = "stub",
        backend: str = "auto",
        max_metric_calls: int = 20,
        max_steps: Optional[int] = None,
        params: Optional[Sequence[str]] = None,
        objective: Optional[str] = None,
        objective_config: Any = None,
        proposer: Optional[Callable[..., Any]] = None,
        reflection_lm: Optional[Any] = None,
        reflection_minibatch_size: Optional[int] = None,
        fail_score: float = -1e6,
        seed: int = 0,
        **_ignored: Any,
    ) -> Dict[str, Any]:
        if max_metric_calls is None or int(max_metric_calls) < 1:
            raise ValueError("max_metric_calls must be >= 1")
        name, mod = self._resolve_backend(backend)
        seed_candidate, nodes = candidate_from_model(self.param, params)
        if not seed_candidate:
            raise ValueError("no trainable parameter selected")

        def _examples(ds: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
            if not isinstance(ds, dict):
                return []
            xs = list(ds.get("inputs") or [])
            infos = list(ds.get("infos") or ds.get("info") or [None] * len(xs))
            return [{"index": i, "input": x, "info": infos[i] if i < len(infos) else None} for i, x in enumerate(xs)]

        trainset, valset = _examples(train_dataset), _examples(validate_dataset)
        if not trainset:
            raise ValueError("train_dataset is empty")
        minimize = frozenset(getattr(objective_config, "minimize", frozenset()) or frozenset())
        from trace_bench.runner import _guide_has_score_dict

        originals = {k: n.data for k, n in nodes.items()}  # typed values, for decoding text candidates
        evaluator = self._make_evaluator(guide, nodes, originals, minimize, float(fail_score),
                                         _guide_has_score_dict(guide))
        objective = objective or "Improve the task score; keep the parameter's role and format."
        offline = mode == "stub" and proposer is None
        if offline:
            proposer = _identity_proposer

        if name == "opentrace":
            config = mod.GEPAConfig(
                engine=mod.EngineConfig(max_metric_calls=int(max_metric_calls), max_steps=max_steps,
                                        random_seed=int(seed), cache_evaluation=True),
                reflection=mod.ReflectionConfig(
                    custom_candidate_proposer=proposer if proposer is not None else self._opentrace_proposer(mode),
                    reflection_lm=reflection_lm,
                    reflection_minibatch_size=int(reflection_minibatch_size or 1)),
            )
            result = mod.optimize_anything(seed_candidate=dict(seed_candidate), evaluator=evaluator,
                                           dataset=trainset, valset=valset or None, objective=objective,
                                           config=config)
            best = result.best_candidate
            best_score = result.best_score
            calls = result.total_metric_calls
        else:
            engine_kwargs = dict(max_metric_calls=int(max_metric_calls), seed=int(seed), parallel=False,
                                 display_progress_bar=False, raise_on_exception=False, cache_evaluation=True)
            if max_steps is not None:
                engine_kwargs["max_candidate_proposals"] = int(max_steps)
            refl_kwargs: Dict[str, Any] = {}
            if proposer is not None:
                refl_kwargs["custom_candidate_proposer"] = proposer
                refl_kwargs["reflection_lm"] = None
            else:
                from trace_bench.llm import DEFAULT_OPENROUTER_MODEL, openrouter_reasoning_kwargs

                refl_kwargs["reflection_lm"] = reflection_lm or os.environ.get("TRACE_LITELLM_MODEL", "gpt-4o")
                if refl_kwargs["reflection_lm"] == DEFAULT_OPENROUTER_MODEL:
                    refl_kwargs["reflection_lm_kwargs"] = openrouter_reasoning_kwargs(DEFAULT_OPENROUTER_MODEL, "high")
            if reflection_minibatch_size:
                refl_kwargs["reflection_minibatch_size"] = int(reflection_minibatch_size)
            config = mod.GEPAConfig(engine=mod.EngineConfig(**engine_kwargs),
                                    reflection=mod.ReflectionConfig(**refl_kwargs))
            result = mod.optimize_anything(seed_candidate=dict(seed_candidate), evaluator=evaluator,
                                           dataset=trainset, valset=valset or None, objective=objective,
                                           config=config)
            best = getattr(result, "best_candidate", None)
            scores = list(getattr(result, "val_aggregate_scores", []) or [])
            best_score = max(scores) if scores else None
            calls = getattr(result, "total_metric_calls", None)

        # Leave the model in the best candidate (the evaluator left the last one).
        final = best if isinstance(best, dict) else seed_candidate
        for k, text in final.items():
            if k in nodes:
                _set(nodes[k], _decode(originals[k], text))
        self.result = result
        return {
            "status": "ok",
            "resolved_optimizer": f"optimize_anything[{name}]" + ("+identity_proposer" if offline else ""),
            "backend": name,
            "best_score": best_score,
            "total_metric_calls": calls,
            "optimized_params": sorted(seed_candidate),
        }

    def _opentrace_proposer(self, mode: str) -> Any:
        """Real mode: OpenTrace's TraceOptimizerBackend with Trace-Bench's LiteLLM model."""
        from opto.features.optimize_anything.trace_backend import TraceOptimizerBackend

        kwargs: Dict[str, Any] = {}
        try:
            from opto.utils.llm import LiteLLM

            from trace_bench.runner import _make_optimizer_litellm

            kwargs["llm"] = _make_optimizer_litellm(LiteLLM, os.environ.get("TRACE_LITELLM_MODEL", "gpt-4o"))
        except Exception:
            pass
        return TraceOptimizerBackend(optimizer_kwargs=kwargs)
