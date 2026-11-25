"""Bounds battery types and policy: CHECK_IDS, TolerancePolicy, Finding, BoundsReport.

Contract §8.1, §8.3.

Covers: the check-id vocabulary of contract §8.1; TolerancePolicy validation; the severity rule
(pass <= tol < WARNING <= 10 tol < ERROR, [H]); the JSON round trip (``from_dict(to_dict(r))``
fields equal, ``to_json`` parses as strict JSON); measure pass-through and validation; the
``discount`` typing rule (a float or 0-d ``discount`` is ambiguous: DF or rate); the Bonferroni z
of the Monte Carlo band (GV-ME-28; ERRATA ME-21); non-finite marks; and the check_chain performance
target (SPEC_MERTON_1973 §6.1, §8 Phase 3: < 50 ms spec target, < 250 ms asserted).

Goldens: chains priced by the independent oracle ``dlab.tests._p5_oracle.bs`` (never the code
under test); GV-ME-28 constants from ``_p5_oracle.GOLDENS`` and in-test scipy.
"""
from __future__ import annotations

import dataclasses
import json
import math
import time

import numpy as np
import pytest
from scipy.stats import norm

from dlab.diagnostics.rational_bounds import (
    CHECK_IDS,
    MODEL_FAMILIES,
    SEVERITIES,
    BoundsReport,
    Finding,
    TolerancePolicy,
    check_chain,
)
from dlab.tests import _p5_oracle as orc
from dlab.tests._helpers import assert_close, bonferroni_z

S, R, Q, SIG = 100.0, 0.05, 0.02, 0.20
K9 = np.array([70.0, 80.0, 90.0, 95.0, 100.0, 105.0, 110.0, 120.0, 130.0])

#: the check ids listed in contract §8.1 (CHECK_IDS)
CONTRACT_IDS = {
    "B1.nonneg", "B2.american_intrinsic", "B3.call_lower", "B3.put_lower", "B4.maturity",
    "B5.american_ge_european", "B6.call_monotone", "B6.put_monotone", "B7.call_upper",
    "B8.european_exact", "B9.long_maturity", "B10.call_convex", "B10.put_convex",
    "B11.call_slope", "B11.put_slope", "B12.homogeneity", "B12p.homogeneity_pricing",
    "B13.convex_in_S", "B15.portfolio", "B16.parity", "B16.american_bracket", "B17.put_upper",
    "B17.put_long_maturity", "B18.american_put_premium", "B20.rate_monotone",
    "B21.vega_nonneg", "MS28.american_upper",
}


def _chain(K=K9, taus=(0.5, 1.0), S=S, r=R, q=Q, sigma=SIG):
    Ks = [np.asarray(K, float) for _ in taus]
    calls = [orc.bs(S, k, t, r, sigma, q, "call") for k, t in zip(Ks, taus)]
    puts = [orc.bs(S, k, t, r, sigma, q, "put") for k, t in zip(Ks, taus)]
    return Ks, list(taus), calls, puts


def _violating_report():
    """A three-expiry chain with one parity break (ERROR), one tiny one (WARNING) and a
    single-strike third expiry (difference checks partially skipped), so every report field is
    populated."""
    Ks, taus, calls, puts = _chain(taus=(0.5, 1.0, 2.0))
    Ks[2] = np.array([100.0])
    calls[2] = orc.bs(S, Ks[2], 2.0, R, SIG, Q, "call")
    puts[2] = orc.bs(S, Ks[2], 2.0, R, SIG, Q, "put")
    puts = [p.copy() for p in puts]
    puts[0][2] += 1e-3          # parity ERROR at (expiry 0, strike 2)
    puts[1][4] += 5e-8          # parity WARNING at (expiry 1, strike 4): 5e-8 <= 10 * 1e-8
    rep = check_chain(S, Ks, taus, calls, puts, r=R, q=Q)
    assert rep.diagnostics["partial_skips"]
    return rep


# --------------------------------------------------------------------------------------------- #
# vocabulary
# --------------------------------------------------------------------------------------------- #
def test_check_ids_match_contract_list():
    assert set(CHECK_IDS) == CONTRACT_IDS
    for cid, ref in CHECK_IDS.items():
        assert isinstance(ref, str) and ref, cid
    with pytest.raises(TypeError):
        CHECK_IDS["B1.nonneg"] = "x"           # read-only mapping
    assert SEVERITIES == ("WARNING", "ERROR")
    assert MODEL_FAMILIES == ("lognormal", "normal")


# --------------------------------------------------------------------------------------------- #
# TolerancePolicy
# --------------------------------------------------------------------------------------------- #
def test_tolerance_policy_defaults():
    p = TolerancePolicy()
    assert p.mode == "model"
    assert_close([p.model_rel_floor, p.market_rel_floor, p.spread_k, p.mc_alpha, p.warn_factor],
                 [1e-10, 1e-6, 1.0, 0.01, 10.0], rtol=1e-15, label="policy defaults")
    assert_close(p.engine_rel_error, 0.0, atol=1e-300, label="engine_rel_error default")
    assert TolerancePolicy() == TolerancePolicy()            # value type: default eq
    assert TolerancePolicy(mode="market") != TolerancePolicy()
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.mode = "market"                                     # type: ignore[misc]


@pytest.mark.parametrize("kw, name", [
    ({"mode": "desk"}, "mode"),
    ({"model_rel_floor": -1e-10}, "model_rel_floor"),
    ({"market_rel_floor": float("nan")}, "market_rel_floor"),
    ({"spread_k": -1.0}, "spread_k"),
    ({"engine_rel_error": float("inf")}, "engine_rel_error"),
    ({"mc_alpha": 0.0}, "mc_alpha"),
    ({"mc_alpha": 1.0}, "mc_alpha"),
    ({"warn_factor": 0.5}, "warn_factor"),
    ({"warn_factor": True}, "warn_factor"),
])
def test_tolerance_policy_rejects_invalid(kw, name):
    with pytest.raises(ValueError, match=name):
        TolerancePolicy(**kw)


# --------------------------------------------------------------------------------------------- #
# Finding
# --------------------------------------------------------------------------------------------- #
_GOOD_FINDING = dict(check_id="B16.parity", reference=CHECK_IDS["B16.parity"], expiry_index=0,
                     strike_indices=(2,), magnitude=1e-3, unit="currency", tol_used=1e-8,
                     severity="ERROR", style="european", detail="x")


def test_finding_is_a_value_type():
    a, b = Finding(**_GOOD_FINDING), Finding(**_GOOD_FINDING)
    assert a == b and a.strike_indices == (2,)


@pytest.mark.parametrize("field_, value", [
    ("check_id", "B99.made_up"), ("magnitude", -1.0), ("magnitude", float("nan")),
    ("unit", "bps"), ("severity", "INFO"), ("style", "bermudan"), ("tol_used", -1.0),
    ("expiry_index", -1), ("strike_indices", (1.5,)),
])
def test_finding_rejects_invalid(field_, value):
    kw = dict(_GOOD_FINDING)
    kw[field_] = value
    with pytest.raises(ValueError, match=field_):
        Finding(**kw)


# --------------------------------------------------------------------------------------------- #
# BoundsReport: type rules, severity, round trip
# --------------------------------------------------------------------------------------------- #
def test_report_type_rules():
    rep = _violating_report()
    params = getattr(BoundsReport, "__dataclass_params__")
    assert params.frozen and params.eq is False
    with pytest.raises(dataclasses.FrozenInstanceError):
        rep.passed = True                                     # type: ignore[misc]
    with pytest.raises(TypeError):
        rep.diagnostics["x"] = 1                              # type: ignore[index]
    with pytest.raises(TypeError):
        rep.units["x"] = "y"                                  # type: ignore[index]
    assert isinstance(rep.findings, tuple) and isinstance(rep.checks_skipped, tuple)
    assert rep.n_warnings + rep.n_errors == len(rep.findings)
    assert rep.passed is False and rep.measure == "traded"
    assert rep.style == "european" and rep.model_family == "lognormal"
    assert rep.z_used is None                                 # no Monte Carlo legs


def test_severity_rule_pass_warning_error():
    """Model mode: tol = max(1e-10 S, band) = 1e-8 for a two-leg currency check (no spreads, no
    engine or MC band). Parity breaks of 0.5 tol / 5 tol / 50 tol give pass / WARNING / ERROR."""
    K = np.array([90.0, 100.0, 110.0])
    C = orc.bs(S, K, 1.0, R, SIG, Q, "call")
    P = orc.bs(S, K, 1.0, R, SIG, Q, "put") + np.array([0.5e-8, 5e-8, 50e-8])
    rep = check_chain(S, K, 1.0, C, P, r=R, q=Q)
    par = [f for f in rep.findings if f.check_id == "B16.parity"]
    assert [(f.strike_indices, f.severity) for f in par] == [((1,), "WARNING"), ((2,), "ERROR")]
    for f in par:
        assert_close(f.tol_used, 1e-10 * S, rtol=1e-12, label="parity floor")
        assert f.unit == "currency" and f.reference == CHECK_IDS["B16.parity"]
    assert_close([f.magnitude for f in par], [5e-8, 50e-8], rtol=1e-4, label="magnitudes")
    assert {f.check_id for f in rep.findings} == {"B16.parity"}
    assert (rep.n_warnings, rep.n_errors) == (1, 1)


def test_warn_factor_is_respected():
    K = np.array([100.0])
    C = orc.bs(S, K, 1.0, R, SIG, Q, "call")
    P = orc.bs(S, K, 1.0, R, SIG, Q, "put") + 5e-8
    rep = check_chain(S, K, 1.0, C, P, r=R, q=Q, policy=TolerancePolicy(warn_factor=2.0))
    assert [f.severity for f in rep.findings] == ["ERROR"]


def _fields_equal(a: BoundsReport, b: BoundsReport) -> None:
    for f in dataclasses.fields(BoundsReport):
        va, vb = getattr(a, f.name), getattr(b, f.name)
        assert va == vb, f.name


def test_json_round_trip():
    rep = _violating_report()
    d = rep.to_dict()
    assert isinstance(d, dict) and isinstance(d["findings"], list)
    back = BoundsReport.from_dict(d)
    _fields_equal(rep, back)
    text = rep.to_json()
    parsed = json.loads(text)                                  # strict JSON parses
    json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(AssertionError(c)))
    _fields_equal(rep, BoundsReport.from_dict(parsed))
    assert parsed["passed"] is False and parsed["n_errors"] == 1


def test_from_dict_rejects_inconsistent_counts():
    d = _violating_report().to_dict()
    d["n_errors"] = 5
    with pytest.raises(ValueError, match="n_errors"):
        BoundsReport.from_dict(d)


def test_measure_label_passes_through_and_is_validated():
    Ks, taus, calls, puts = _chain()
    rep = check_chain(S, Ks, taus, calls, puts, r=R, q=Q, measure="Q-model:heston")
    assert rep.measure == "Q-model:heston" and rep.passed
    with pytest.raises(ValueError, match="measure"):
        check_chain(S, Ks, taus, calls, puts, r=R, q=Q, measure="risk-neutral")


# --------------------------------------------------------------------------------------------- #
# every check of a function's check set is either run or skipped with a specific reason
# --------------------------------------------------------------------------------------------- #
MODEL_ONLY = {"B9.long_maturity", "B12.homogeneity", "B12p.homogeneity_pricing",
              "B13.convex_in_S", "B17.put_long_maturity", "B20.rate_monotone", "B21.vega_nonneg"}
CHAIN_SET = CONTRACT_IDS - MODEL_ONLY - {"B15.portfolio"}


def _accounted(rep, universe):
    run, skipped = set(rep.checks_run), dict(rep.checks_skipped)
    assert run | set(skipped) == universe
    assert not run & set(skipped)
    assert all(reason and reason != "not_applicable" for reason in skipped.values()), skipped


@pytest.mark.parametrize("style", ["european", "american"])
@pytest.mark.parametrize("family", ["lognormal", "normal"])
@pytest.mark.parametrize("which", ["both", "calls", "puts", "both+european_puts",
                                   "both+european_calls"])
def test_every_chain_check_is_accounted_for(style, family, which):
    Ks, taus, calls, puts = _chain()
    kw = dict(r=R, q=Q, style=style, model_family=family)
    C = None if which == "puts" else calls
    P = None if which == "calls" else puts
    if style == "american" and which.endswith("european_puts"):
        kw["european_puts"] = puts
    if style == "american" and which.endswith("european_calls"):
        kw["european_calls"] = calls
    _accounted(check_chain(S, Ks, taus, C, P, **kw), CHAIN_SET)


def test_every_model_check_is_accounted_for():
    from dlab.diagnostics.rational_bounds import check_model
    from dlab.models import black_scholes

    grid = {"moneyness": [0.9, 1.0, 1.1], "tau": [0.5, 1.0], "sigma": [0.2], "r": [0.05],
            "q": [0.0], "tau_long": [100.0]}
    for kw in ({}, {"style": "american"}, {"homogeneity": True},
               {"model_family": "normal", "homogeneity": True}):
        rep = check_model(black_scholes.price, grid=grid, **kw)
        _accounted(rep, CHAIN_SET | MODEL_ONLY)


# --------------------------------------------------------------------------------------------- #
# discount typing (contract §8.1: a float discount is ambiguous, DF or rate)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("kw, name", [
    ({"discount": 0.97}, "discount"),
    ({"discount": np.float64(0.97)}, "discount"),
    ({"discount": np.array(0.97)}, "discount"),
    ({"discount": [0.97, 0.95], "r": R}, "discount"),
    ({}, "discount"),
    ({"discount": [0.97]}, "discount"),                         # wrong length (2 expiries)
    ({"discount": [0.97, 0.0]}, "discount"),
    ({"discount": [0.97, float("inf")]}, "discount"),
    ({"r": float("nan")}, "r"),
    ({"r": R, "q": Q, "carry": [0.99, 0.98]}, "carry"),
])
def test_discount_typing(kw, name):
    Ks, taus, calls, puts = _chain()
    kw = dict(kw)
    kw.setdefault("q", Q)
    with pytest.raises(ValueError, match=name):
        check_chain(S, Ks, taus, calls, puts, **kw)


def test_discount_array_equals_flat_rate():
    Ks, taus, calls, puts = _chain()
    a = check_chain(S, Ks, taus, calls, puts, r=R, q=Q)
    b = check_chain(S, Ks, taus, calls, puts, discount=np.exp(-R * np.array(taus)),
                    carry=np.exp(-Q * np.array(taus)))
    assert a.passed and b.passed and a.checks_run == b.checks_run


# --------------------------------------------------------------------------------------------- #
# Bonferroni z (GV-ME-28; ERRATA ME-21)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.replication
def test_bonferroni_constants_gv_me_28():
    """Replication (exact): z(m 100, alpha 1%) 3.891, z(m 100, alpha 5%) 3.481; a 3-SE band over 100
    independent cells raises a false alarm in 23.7% of runs (why the battery never uses one)."""
    g = orc.GOLDENS["GV-ME-26-28"].values
    assert_close(bonferroni_z(100, 0.01), g["z_m100_a01"], rtol=1e-3, label="z(100, 1%)")
    assert_close(bonferroni_z(100, 0.05), g["z_m100_a05"], rtol=1e-3, label="z(100, 5%)")
    false_alarm = 1.0 - (1.0 - 2.0 * norm.sf(3.0)) ** 100
    assert_close(false_alarm, g["three_se_false_alarm_100"], rtol=1e-3, label="3-SE family")


@pytest.mark.parametrize("alpha", [0.01, 0.05])
def test_report_z_is_bonferroni_over_mc_comparisons(alpha):
    """z_used = Phi^-1(1 - alpha/(2m)), m = number of comparisons with a Monte Carlo leg."""
    Ks, taus, calls, puts = _chain()
    se = [np.full(k.size, 1e-3) for k in Ks]
    rep = check_chain(S, Ks, taus, calls, puts, r=R, q=Q, call_stderr=se, put_stderr=se,
                      policy=TolerancePolicy(mc_alpha=alpha))
    m = rep.diagnostics["n_mc_comparisons"]
    assert m > 100 and rep.passed
    assert_close(rep.z_used, norm.isf(alpha / (2.0 * m)), rtol=1e-12, label="z_used")
    assert_close(rep.z_used, bonferroni_z(m, alpha), rtol=1e-12, label="vs helper")


def test_mc_band_only_on_legs_with_stderr():
    """Calls with SE, puts without: put-only comparisons are not MC-dependent."""
    Ks, taus, calls, puts = _chain()
    se = [np.full(k.size, 1e-3) for k in Ks]
    a = check_chain(S, Ks, taus, calls, puts, r=R, q=Q, call_stderr=se)
    b = check_chain(S, Ks, taus, calls, puts, r=R, q=Q, call_stderr=se, put_stderr=se)
    assert 0 < a.diagnostics["n_mc_comparisons"] < b.diagnostics["n_mc_comparisons"]


# --------------------------------------------------------------------------------------------- #
# non-finite marks (L10: missing propagates, explicit masks with counts)
# --------------------------------------------------------------------------------------------- #
def test_nan_mark_is_counted_and_does_not_hide_a_violation_across_the_gap():
    """K = 90, 100, 110 with the 100 call missing and C(110) > C(90): the difference checks use
    the finite marks, so B6 is evaluated across the gap at caller strikes (0, 2)."""
    K = np.array([90.0, 100.0, 110.0])
    C = orc.bs(S, K, 1.0, R, SIG, Q, "call")
    C[1] = np.nan
    C[2] = C[0] + 1e-3
    rep = check_chain(S, K, 1.0, C, None, r=R, q=Q)
    b6 = [f for f in rep.findings if f.check_id == "B6.call_monotone"]
    assert len(b6) == 1 and b6[0].strike_indices == (0, 2)
    assert rep.diagnostics["n_nonfinite_marks"] == 1


def test_all_nan_marks_skip_with_reason():
    K = np.array([90.0, 100.0, 110.0])
    rep = check_chain(S, K, 1.0, np.full(3, np.nan), None, r=R, q=Q)
    skipped = dict(rep.checks_skipped)
    assert skipped["B1.nonneg"] == "no_finite_marks"
    assert "B1.nonneg" not in rep.checks_run and rep.passed


# --------------------------------------------------------------------------------------------- #
# performance (SPEC_MERTON §6.1, §8 Phase 3)
# --------------------------------------------------------------------------------------------- #
def test_performance_10_expiries_x_100_strikes():
    """check_chain on a 10-expiry x 100-strike BSM chain with calls and puts, best of 5. Spec
    target < 50 ms; asserted < 250 ms (the measured value goes to TRACEABILITY)."""
    taus = np.linspace(0.1, 2.0, 10)
    K = np.linspace(50.0, 150.0, 100)
    Ks, _, calls, puts = _chain(K=K, taus=tuple(taus))
    best = math.inf
    for _ in range(5):
        t0 = time.perf_counter()
        rep = check_chain(S, Ks, taus, calls, puts, r=R, q=Q)
        best = min(best, time.perf_counter() - t0)
    print(f"\ncheck_chain 10 x 100 best of 5: {best * 1e3:.1f} ms")
    assert rep.passed
    assert best < 0.25
