"""FeedbackTemplateGuide: configurable feedback text, score untouched."""
from __future__ import annotations

import pytest

from trace_bench.feedback import (
    PRESET_TEMPLATES,
    FeedbackTemplateGuide,
    render_feedback,
    template_fields,
)
from trace_bench.runner import _extract_response

from . import _sweep


def test_render_known_unknown_and_nested_fields():
    out = render_feedback("{a} {missing} {info[x]} {info[nope]} {obj.attr} {n:.2f} {n:>8}", a=1,
                          info={"x": "X"}, n=0.5)
    assert out == "1 {missing} X {info[nope]} {obj.attr} 0.50      0.5"


def test_render_bad_format_spec_falls_back_to_str():
    assert render_feedback("{s:.2f}", s="text") == "text"


def test_render_truncates_long_values():
    assert render_feedback("{t}", max_field_chars=5, t="abcdefgh") == "abcde..."
    assert render_feedback("{t}", max_field_chars=None, t="abcdefgh") == "abcdefgh"


def test_template_fields():
    assert template_fields("{a} {info[k]} {m.x} {{literal}}") == {"a", "info", "m"}


def test_malformed_template_fails_fast():
    with pytest.raises(ValueError):
        FeedbackTemplateGuide(object(), "{unclosed")


class _G:
    calls = 0

    def get_feedback(self, task, response, info=None, **kw):
        return (1.0 if response == getattr(info, "get", lambda k, d=None: info)("answer") else 0.0), "machine"

    def get_score_dict(self, task, response, info=None, **kw):
        type(self).calls += 1
        return {"acc": 0.25, "len": 3.0}


def test_info_dict_fields_metrics_and_lazy_score_dict():
    _G.calls = 0
    g = FeedbackTemplateGuide(_G(), "{score}|{answer}|{reference}|{metric_acc}|{metrics[len]}|{feedback}")
    s, fb = g("q", "42", {"answer": "42"})
    assert s == 1.0 and fb == "1.0|42|42|0.25|3.0|machine" and _G.calls == 1
    g2 = FeedbackTemplateGuide(_G(), "score_first")
    s2, fb2 = g2("q", "41", {"answer": "42"})
    assert fb2 == "Score: 0.0\nmachine" and _G.calls == 1  # metrics not computed when unused
    assert g2.get_score_dict("q", "x") == {"acc": 0.25, "len": 3.0}
    assert g2.metric("q", "42", {"answer": "42"}) == 1.0


@pytest.mark.parametrize("name", sorted(PRESET_TEMPLATES))
def test_presets_render_on_plain_info(name):
    g = FeedbackTemplateGuide(_G(), name)
    s, fb = g("task text", "resp", "plain-reference")
    assert "machine" in fb and s == 0.0
    if name == "contrastive":
        assert "Expected: plain-reference" in fb and "Your answer: resp" in fb


class _Spy:
    def __init__(self, base):
        self._base, self.returned = base, []

    def get_feedback(self, task, response, info=None, **kw):
        fn = getattr(self._base, "get_feedback", None)
        out = fn(task, response, info, **kw) if callable(fn) else self._base(task, response, info, **kw)
        self.returned.append(out)
        return out

    def __getattr__(self, name):
        if name.startswith("__") or name == "_base":
            raise AttributeError(name)
        return getattr(self._base, name)


@pytest.mark.parametrize("task_id", _sweep.task_ids())
def test_templates_on_every_task(task_id):
    """Every preset renders on every task (any info shape); the score is the
    guide's own; '{feedback}' reproduces the guide's feedback exactly."""
    bundle = _sweep.load_bundle(task_id)
    if bundle is None:
        pytest.skip("task not loadable offline")
    x, info = _sweep.first_example(bundle)
    spy = _Spy(bundle["guide"])
    with _sweep.time_limit(180):
        y = _extract_response(bundle["param"], x)
        for name in ["raw", "score_first", "contrastive"]:
            s, fb = FeedbackTemplateGuide(spy, name)(x, y, info)
            bs, bfb = spy.returned[-1]
            assert s == bs or (s != s and bs != bs)
            assert isinstance(fb, str)
            if name == "raw":
                assert fb == str(bfb)
            else:
                assert str(bfb)[:50] in fb
