"""``dlab.econometrics._result.StatTestResult``: the frozen result of every Phase 6 test (gate G2a).

Contract §3.1 (the field block), EC8 (frozen, Python floats, inherited measure, ``conclusion_5pct`` agrees
with p vs 0.05, a ``"traded"`` series gives ``"P"``), §0.5 (labels, dataclass rules: frozen, kw_only,
``eq=False``, read-only mappings, Python-float scalars), §0.2 D-inf (``+/-inf`` raises naming the field;
bools refused where a number is required) and AGENTS "no silent failure" (a NaN statistic or p-value only
with a reason code in ``diagnostics``).

The checks are schema checks: no golden numbers are involved. The conclusion rule is checked against the
literal threshold 0.05 and its floating-point neighbours.

Sources: Phase 6 interface contract §0.2, §0.3 EC8, §0.5, §3, §3.1, §3.2 (test_stat_test_result.py row,
"labels" row); SPEC_DERIVATIVES_LAB §6.10 (tidy results with a conclusion string); specs/COMPONENT_CATALOG.md
MS.C29, GV.C22.
"""
from __future__ import annotations

import ast
import copy
import dataclasses
import pickle
from types import MappingProxyType

import numpy as np
import pytest

from dlab.econometrics import _result
from dlab.econometrics._result import StatTestResult
from dlab.tests._helpers import assert_close
from dlab.tests.econometrics.test_econometrics_hygiene import ROOT, import_findings

#: the names of contract §3.1, each with a valid ``regression``
VALID_NAME_REGRESSION = (("adf", "n"), ("adf", "c"), ("adf", "ct"), ("kpss", "c"), ("kpss", "ct"),
                         ("engle_granger", "c"), ("engle_granger", "ct"), ("ljung_box", None),
                         ("box_pierce", None), ("arch_lm", None), ("wald", None))
REJECT = "reject H0 at 5%"
DO_NOT_REJECT = "do not reject H0 at 5%"


def make(**over):
    """A valid ADF-like result; keyword overrides replace fields."""
    kw = dict(name="adf", statistic=-2.987483373097, pvalue=0.03607994,
              critical_values={"1%": -3.463987, "5%": -2.876326, "10%": -2.574652},
              lags=2, nobs=197, regression="c")
    kw.update(over)
    return StatTestResult(**kw)


# --------------------------------------------------------------------------------------------- #
# dataclass shape (contract §0.5, EC8)
# --------------------------------------------------------------------------------------------- #
def test_field_names_and_order_follow_the_contract_block():
    names = [f.name for f in dataclasses.fields(StatTestResult)]
    assert names == ["name", "statistic", "pvalue", "critical_values", "lags", "nobs", "regression",
                     "null_hypothesis", "conclusion_5pct", "measure", "units", "diagnostics"]


def test_frozen_keyword_only_and_identity_equality():
    params = StatTestResult.__dataclass_params__
    assert params.frozen and not params.eq
    r = make()
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.statistic = 0.0                                      # type: ignore[misc]
    with pytest.raises(TypeError):
        StatTestResult("adf", -2.0, 0.3, {}, 1, 100, "c")     # type: ignore[misc]  # keyword-only
    twin = make()
    assert r == r and r != twin                                # eq=False: identity equality
    assert len({r, twin, r}) == 2                              # hashable by identity


def test_class_name_is_not_collected_by_pytest():
    # EC8: not "TestResult" (pytest collects Test* classes imported into a test module)
    assert not StatTestResult.__name__.startswith("Test")


def test_module_exports_and_import_graph():
    """``_result`` exports ``StatTestResult`` only and imports nothing from its sibling modules, so
    ``regression`` and ``timeseries_tests`` can both import it without a cycle (contract §3)."""
    assert _result.__all__ == ["StatTestResult"]
    path = ROOT / "econometrics" / "_result.py"
    found = import_findings(path.read_text(encoding="utf-8"), "dlab.econometrics._result",
                            banned_anywhere=("dlab.econometrics",),
                            allowed_module_level=("numpy", "dlab.core"))
    assert not found, found
    # and the docstring carries the AGENTS definition-of-done items
    doc = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or ""
    for needle in ("Sources:", "Units", "Limitations", "EC8", "[M]"):
        assert needle in doc, needle


# --------------------------------------------------------------------------------------------- #
# scalar fields: Python types, D-inf, bools refused
# --------------------------------------------------------------------------------------------- #
def test_scalars_are_python_types():
    r = make(statistic=np.float64(-2.5), pvalue=np.float32(0.125), lags=np.int64(3), nobs=np.int32(150),
             critical_values={"5%": np.float64(-2.9)})
    assert type(r.statistic) is float and type(r.pvalue) is float
    assert type(r.lags) is int and type(r.nobs) is int
    assert type(r.critical_values["5%"]) is float
    assert_close(r.statistic, -2.5, rtol=1e-15)
    assert_close(r.pvalue, 0.125, rtol=1e-15)
    assert (r.lags, r.nobs) == (3, 150)
    # a 0-d array is a scalar
    r0 = make(statistic=np.array(-1.75), pvalue=np.array(0.4))
    assert type(r0.statistic) is float and type(r0.pvalue) is float
    assert_close(r0.statistic, -1.75, rtol=1e-15)
    # integers are accepted for the statistic (a count-like statistic)
    assert type(make(statistic=3).statistic) is float


@pytest.mark.parametrize("field", ["statistic", "pvalue"])
@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_infinite_scalars_raise_naming_the_field(field, bad):
    with pytest.raises(ValueError, match=field):
        make(**{field: bad})


@pytest.mark.parametrize("field", ["statistic", "pvalue"])
@pytest.mark.parametrize("bad", [True, np.bool_(False), None, "0.05", [0.05], np.array([0.1, 0.2]),
                                 1 + 2j])
def test_non_real_scalars_raise_naming_the_field(field, bad):
    with pytest.raises(ValueError, match=field):
        make(**{field: bad})


@pytest.mark.parametrize("bad", [-1e-300, -0.5, np.nextafter(1.0, 2.0), 1.5])
def test_pvalue_outside_the_unit_interval_raises(bad):
    with pytest.raises(ValueError, match="pvalue"):
        make(pvalue=bad)


def test_pvalue_bounds_are_inclusive():
    assert make(pvalue=0.0).conclusion_5pct == REJECT
    assert make(pvalue=1.0).conclusion_5pct == DO_NOT_REJECT


@pytest.mark.parametrize("bad", [-1, True, 1.0, 2.5, "2", np.float64(1.0)])
def test_lags_must_be_a_nonnegative_int_or_none(bad):
    with pytest.raises(ValueError, match="lags"):
        make(lags=bad)


def test_lags_none_and_zero():
    assert make(lags=None).lags is None
    assert make(lags=0).lags == 0


@pytest.mark.parametrize("bad", [0, -3, True, 10.0, None, "100"])
def test_nobs_must_be_a_positive_int(bad):
    with pytest.raises(ValueError, match="nobs"):
        make(nobs=bad)


# --------------------------------------------------------------------------------------------- #
# NaN only with a reason code (AGENTS: no silent failure)
# --------------------------------------------------------------------------------------------- #
def test_nan_statistic_or_pvalue_needs_a_reason_code():
    with pytest.raises(ValueError, match="code"):
        make(statistic=np.nan, pvalue=np.nan)
    with pytest.raises(ValueError, match="code"):
        make(pvalue=np.nan)
    r = make(statistic=np.nan, pvalue=np.nan, diagnostics={"code": "degenerate_regression"})
    assert np.isnan(r.statistic) and np.isnan(r.pvalue)
    # a tuple of codes is accepted (first non-empty one is the reason)
    r2 = make(pvalue=np.nan, diagnostics={"code": ("", "no_table")})
    assert np.isnan(r2.pvalue)
    for bad_code in ("", None, 3, ("",)):
        with pytest.raises(ValueError, match="code"):
            make(pvalue=np.nan, diagnostics={"code": bad_code})


def test_a_pvalue_without_a_statistic_raises():
    with pytest.raises(ValueError, match="pvalue"):
        make(statistic=np.nan, pvalue=0.5, diagnostics={"code": "degenerate_regression"})


# --------------------------------------------------------------------------------------------- #
# conclusion_5pct agrees with p vs 0.05 (EC8)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("p, expected", [
    (0.0, REJECT), (1e-300, REJECT), (0.01, REJECT), (float(np.nextafter(0.05, 0.0)), REJECT),
    (0.05, DO_NOT_REJECT), (float(np.nextafter(0.05, 1.0)), DO_NOT_REJECT), (0.10, DO_NOT_REJECT),
    (1.0, DO_NOT_REJECT),
])
def test_conclusion_is_derived_from_p_strictly_below_five_percent(p, expected):
    """Reject iff p < 0.05: a statistic strictly beyond the critical value rejects, the rule of
    statarb's ``cointegrated_5pct`` (``adf_stat < crit``); p = 0.05 exactly does not reject."""
    assert make(pvalue=p).conclusion_5pct == expected


def test_conclusion_for_a_nan_pvalue_is_undetermined():
    r = make(statistic=np.nan, pvalue=np.nan, diagnostics={"code": "degenerate_regression"})
    assert r.conclusion_5pct == _result.CONCLUSION_UNDETERMINED
    assert r.conclusion_5pct not in (REJECT, DO_NOT_REJECT)
    assert _result.CONCLUSIONS == (REJECT, DO_NOT_REJECT, _result.CONCLUSION_UNDETERMINED)


def test_a_given_conclusion_must_agree_with_p():
    assert make(pvalue=0.01, conclusion_5pct=REJECT).conclusion_5pct == REJECT
    assert make(pvalue=0.5, conclusion_5pct=DO_NOT_REJECT).conclusion_5pct == DO_NOT_REJECT
    with pytest.raises(ValueError, match="conclusion_5pct"):
        make(pvalue=0.01, conclusion_5pct=DO_NOT_REJECT)
    with pytest.raises(ValueError, match="conclusion_5pct"):
        make(pvalue=0.5, conclusion_5pct=REJECT)
    with pytest.raises(ValueError, match="conclusion_5pct"):
        make(pvalue=0.5, conclusion_5pct="accept H0")


def test_replace_revalidates_and_needs_a_fresh_conclusion():
    r = make(pvalue=0.01)
    with pytest.raises(ValueError, match="conclusion_5pct"):
        dataclasses.replace(r, pvalue=0.5)                     # the stored conclusion no longer agrees
    r2 = dataclasses.replace(r, pvalue=0.5, conclusion_5pct=None)
    assert r2.conclusion_5pct == DO_NOT_REJECT
    with pytest.raises(ValueError, match="statistic"):
        dataclasses.replace(r, statistic=np.inf)


# --------------------------------------------------------------------------------------------- #
# name, regression, null hypothesis
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("name, regression", VALID_NAME_REGRESSION)
def test_every_contract_name_with_its_regressions(name, regression):
    r = make(name=name, regression=regression)
    assert r.name == name and r.regression == regression
    assert isinstance(r.null_hypothesis, str) and r.null_hypothesis.strip()


def test_name_set_is_the_contract_list():
    assert _result.STAT_TEST_NAMES == ("adf", "kpss", "ljung_box", "box_pierce", "arch_lm",
                                       "engle_granger", "wald")


@pytest.mark.parametrize("bad", ["ADF", "adfuller", "", None, 1, "coint"])
def test_unknown_name_raises(bad):
    with pytest.raises(ValueError, match="name"):
        make(name=bad)


@pytest.mark.parametrize("name, bad", [
    ("adf", None), ("adf", "ctt"), ("adf", "C"), ("kpss", "n"), ("kpss", None),
    ("engle_granger", "n"), ("engle_granger", None), ("ljung_box", "c"), ("box_pierce", "n"),
    ("arch_lm", "c"), ("wald", "c"),
])
def test_regression_must_fit_the_test(name, bad):
    with pytest.raises(ValueError, match="regression"):
        make(name=name, regression=bad)


def test_default_null_hypotheses():
    assert "unit root" in make(name="adf").null_hypothesis
    assert "level stationary" in make(name="kpss", regression="c").null_hypothesis
    assert "trend stationary" in make(name="kpss", regression="ct").null_hypothesis
    assert "no cointegration" in make(name="engle_granger", regression="c").null_hypothesis
    for name in ("ljung_box", "box_pierce"):
        assert "no autocorrelation" in make(name=name, regression=None).null_hypothesis
    assert "no ARCH effects" in make(name="arch_lm", regression=None).null_hypothesis
    assert "R beta = r" in make(name="wald", regression=None).null_hypothesis


def test_custom_null_hypothesis_and_refusals():
    text = "no ARCH effects up to lag 4"
    assert make(name="arch_lm", regression=None, null_hypothesis=text).null_hypothesis == text
    for bad in ("", "   ", 3, b"unit root"):
        with pytest.raises(ValueError, match="null_hypothesis"):
            make(null_hypothesis=bad)


# --------------------------------------------------------------------------------------------- #
# critical values
# --------------------------------------------------------------------------------------------- #
def test_critical_values_are_a_read_only_copy_of_python_floats():
    given = {"1%": -3.463987, "5%": -2.876326, "10%": -2.574652}
    r = make(critical_values=given)
    assert isinstance(r.critical_values, MappingProxyType)
    assert list(r.critical_values) == ["1%", "5%", "10%"]                 # insertion order kept
    given["5%"] = 99.0
    assert_close(r.critical_values["5%"], -2.876326, rtol=1e-15)          # caller's dict not shared
    with pytest.raises(TypeError):
        r.critical_values["5%"] = 0.0                                      # type: ignore[index]
    # KPSS table levels include 2.5%; EMPTY where none (LB, ARCH-LM, Wald)
    kp = make(name="kpss", statistic=0.68, pvalue=0.0151,
              critical_values={"10%": 0.347, "5%": 0.463, "2.5%": 0.574, "1%": 0.739})
    assert list(kp.critical_values) == ["10%", "5%", "2.5%", "1%"]
    lb = make(name="ljung_box", regression=None, critical_values={})
    assert len(lb.critical_values) == 0
    assert len(make(name="wald", regression=None, critical_values=_result.EMPTY).critical_values) == 0
    # the default is EMPTY
    kw = dict(name="wald", statistic=1.0, pvalue=0.6, lags=None, nobs=20, regression=None)
    assert len(StatTestResult(**kw).critical_values) == 0


@pytest.mark.parametrize("bad", [
    {"5": -2.9}, {"five": -2.9}, {"0%": -2.9}, {"100%": -2.9}, {"-5%": -2.9}, {" 5%": -2.9},
    {5: -2.9}, {"5%": np.inf}, {"5%": np.nan}, {"5%": True}, {"5%": "x"}, None, [("5%", -2.9)],
])
def test_bad_critical_values_raise(bad):
    with pytest.raises(ValueError, match="critical_values"):
        make(critical_values=bad)


# --------------------------------------------------------------------------------------------- #
# measure (EC8, §0.5)
# --------------------------------------------------------------------------------------------- #
def test_measure_default_and_inherited_labels():
    assert make().measure == "P"
    assert make(measure="Q").measure == "Q"                  # Q-simulated paths (EC8)
    assert make(measure="P-forecast:garch11-normal").measure == "P-forecast:garch11-normal"
    assert make(measure="Q-model:heston").measure == "Q-model:heston"


@pytest.mark.parametrize("bad", ["traded"])
def test_traded_is_refused_inference_on_observed_data_is_p(bad):
    """EC8: a "traded" series (prices as levels) gives a "P" result; the test functions map the label,
    the result refuses "traded" so the rule cannot be skipped silently."""
    with pytest.raises(ValueError, match="measure"):
        make(measure=bad)


@pytest.mark.parametrize("bad", ["p", "Q-model:", "P-forecast: x", "", None, 1])
def test_invalid_measure_raises(bad):
    with pytest.raises(ValueError, match="measure"):
        make(measure=bad)


# --------------------------------------------------------------------------------------------- #
# units and diagnostics
# --------------------------------------------------------------------------------------------- #
NUMERIC_FIELDS = ("statistic", "pvalue", "critical_values", "lags", "nobs")


def test_default_units_cover_every_numeric_field_and_merge_overrides():
    r = make()
    assert isinstance(r.units, MappingProxyType)
    for f in NUMERIC_FIELDS:
        assert isinstance(r.units.get(f), str) and r.units[f].strip(), f
    r2 = make(units={"statistic": "t-ratio of rho (dimensionless)"})
    assert r2.units["statistic"] == "t-ratio of rho (dimensionless)"
    assert r2.units["pvalue"] == r.units["pvalue"]
    for bad in ({"statistic": ""}, {"statistic": 3}, {3: "x"}, None, "units"):
        with pytest.raises(ValueError, match="units"):
            make(units=bad)


def test_diagnostics_are_a_deep_read_only_copy():
    arr = np.array([1.0, 2.0])
    nested = {"maxlag": 15, "table": {"aic": [1.0, 2.0]}, "path": arr, "flags": {"a", "b"}}
    r = make(diagnostics=nested)
    d = r.diagnostics
    assert isinstance(d, MappingProxyType) and isinstance(d["table"], MappingProxyType)
    assert isinstance(d["table"]["aic"], tuple)
    assert_close(np.array(d["table"]["aic"]), [1.0, 2.0], rtol=1e-15)
    assert d["flags"] == frozenset({"a", "b"})
    assert not d["path"].flags.writeable
    arr[0] = 99.0
    nested["table"]["aic"].append(3.0)
    nested["maxlag"] = 0
    assert_close(d["path"], [1.0, 2.0], rtol=1e-15)
    assert len(d["table"]["aic"]) == 2 and d["maxlag"] == 15
    with pytest.raises(TypeError):
        d["maxlag"] = 1                                                     # type: ignore[index]
    for bad in ({1: "x"}, None, [("a", 1)]):
        with pytest.raises(ValueError, match="diagnostics"):
            make(diagnostics=bad)


# --------------------------------------------------------------------------------------------- #
# round trips
# --------------------------------------------------------------------------------------------- #
def test_as_dict_is_a_plain_copy():
    r = make(diagnostics={"table": {"aic": [1.0, 2.0]}, "path": np.array([1.0])})
    d = r.as_dict()
    assert type(d) is dict and type(d["critical_values"]) is dict and type(d["units"]) is dict
    assert type(d["diagnostics"]) is dict and type(d["diagnostics"]["table"]) is dict
    assert d["conclusion_5pct"] == REJECT and d["measure"] == "P"
    assert StatTestResult(**d).conclusion_5pct == REJECT                   # rebuilds and re-validates


@pytest.mark.parametrize("roundtrip", [lambda r: pickle.loads(pickle.dumps(r)), copy.deepcopy, copy.copy],
                         ids=["pickle", "deepcopy", "copy"])
def test_pickle_and_copy_round_trip(roundtrip):
    r = make(diagnostics={"table": {"aic": [1.0, 2.0]}, "path": np.array([1.0, 2.0])},
             measure="Q", units={"statistic": "t-ratio"})
    s = roundtrip(r)
    assert s is not r and isinstance(s, StatTestResult)
    for f in dataclasses.fields(StatTestResult):
        a, b = getattr(r, f.name), getattr(s, f.name)
        if f.name == "diagnostics":
            assert isinstance(b, MappingProxyType) and isinstance(b["table"]["aic"], tuple)
            assert_close(np.array(b["table"]["aic"]), [1.0, 2.0], rtol=1e-15)
            assert_close(b["path"], a["path"], rtol=1e-15)
            assert not b["path"].flags.writeable
        elif f.name == "critical_values":
            assert isinstance(b, MappingProxyType) and list(b) == list(a)
            assert_close(np.array(list(b.values())), np.array(list(a.values())), rtol=1e-15)
        elif isinstance(a, float):
            assert_close(b, a, rtol=1e-15)
        elif isinstance(a, MappingProxyType):                  # units: str -> str
            assert isinstance(b, MappingProxyType) and dict(b) == dict(a)
        else:
            assert a == b, f.name
