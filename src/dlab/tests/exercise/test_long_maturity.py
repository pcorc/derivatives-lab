"""Long-maturity American engines and the FDM automatic-grid domain warning (contract §7.4, §7.5; M11).

- CRR-5000 American put at tau = 100 y converges to the perpetual Eq. 52 within 0.1% (ERRATA ME-02,
  ME-25; catalog ME.C18); with q = 2% to the [X] generalized-root perpetual put. At 50 y the
  finite-maturity gap (0.42%) dominates, so the comparison is with the converged finite-tau reference.
- FDM prices are tested only on an explicit grid (1601 x 8000). The automatic grid is silently wrong
  at long maturity (ERRATA ME-02 Phase 5 clarification): Phase 5 makes it non-silent without
  changing prices: ``diagnostics["warnings"]`` gains an ``auto_grid_long_maturity`` entry and
  ``diagnostics["auto_grid_long_maturity"] = True`` whenever n_space or n_time was auto-sized and
  T > 10 or sigma sqrt(T) > 2. The regression tests below were written first and failed on the
  unmodified engine (no warning, no flag); the pinned prices are the pre-edit values (contract
  Appendix A "FDM-auto", Measured, identical on numpy 1.26.4 and 2.5.5).

Goldens: ``dlab.tests._p5_oracle`` (Eq. 52, the q-put, the oracle CRR constants in
``GOLDENS["GV-ME-05,05b"]``); the pre-edit FDM values are measurements of the unmodified code, used
only to pin bit-identity (not accuracy).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.models import binomial, finite_difference as fdm
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

S = K = 100.0
R, SIG = 0.05, 0.30
GV05 = O.GOLDENS["GV-ME-05,05b"].values
FDM_AUTO = O.GOLDENS["FDM-auto"].values
KEY = "auto_grid_long_maturity"


def _has_lm_warning(res) -> bool:
    return any(str(w).startswith(KEY) for w in (res.diagnostics.get("warnings") or ()))


# --------------------------------------------------------------------------------------------- #
# FDM automatic-grid domain warning (regression tests first; prices bit-identical)
# --------------------------------------------------------------------------------------------- #
def test_fdm_auto_grid_warns_american_put_100y_price_unchanged():
    """ME-02 clarification: American put S = K = 100, r 5%, sigma 30%, T = 100 on the automatic grid
    (401 x 200) is -1.376% off Eq. 52 and used to say nothing. Now warned; price bit-identical."""
    res = fdm.price(S, K, 100.0, R, SIG, 0.0, "put", style="american")
    assert _has_lm_warning(res), res.diagnostics.get("warnings")
    assert res.diagnostics.get(KEY) is True
    assert_close(res.price, FDM_AUTO["am_put_100y_auto"], rtol=1e-15, label="pre-edit price")
    assert res.diagnostics["n_space_auto"] and res.diagnostics["n_time_auto"]


def test_fdm_auto_grid_warns_european_call_1000y_price_unchanged():
    """The European automatic grid at T = 1000 returns C = 113.636074 > S (violates C <= S): warned,
    price unchanged (bit-identical to the unmodified engine)."""
    res = fdm.price(S, K, 1000.0, R, SIG, 0.0, "call")
    assert _has_lm_warning(res)
    assert res.diagnostics.get(KEY) is True
    assert_close(res.price, FDM_AUTO["eu_call_1000y_auto"], rtol=1e-15, label="pre-edit price")
    assert res.price > S   # the defect is still there (flagged, not fixed: owner question §14 #18)


def test_fdm_auto_grid_warns_european_call_100y_and_text_names_the_domain():
    res = fdm.price(S, K, 100.0, R, SIG, 0.0, "call")
    assert_close(res.price, FDM_AUTO["eu_call_100y_auto"], rtol=1e-15)
    msg = [w for w in res.diagnostics["warnings"] if w.startswith(KEY)]
    assert len(msg) == 1
    for part in ("T <= 10", "sigma sqrt(T) <= 2", "n_space", "n_time"):
        assert part in msg[0], part


@pytest.mark.parametrize("T, sigma", [(1.0, 0.30), (10.0, 0.50), (10.0, 0.30), (6.25, 0.80)])
def test_fdm_no_warning_inside_the_validated_domain(T, sigma):
    """T <= 10 and sigma sqrt(T) <= 2 (both boundaries inclusive: 0.8 x sqrt(6.25) = 2.0 exactly)."""
    for style, right in (("european", "call"), ("american", "put")):
        res = fdm.price(S, K, T, R, sigma, 0.0, right, style=style)
        assert KEY not in res.diagnostics
        assert not _has_lm_warning(res)


@pytest.mark.parametrize("T, r, sigma, q, right", [(10.0, 0.10, 0.60, 0.0, "put"),
                                                    (10.0, 0.15, 0.60, 0.0, "put"),
                                                    (10.0, 0.05, 0.60, 0.10, "call")])
def test_fdm_auto_grid_inside_the_domain_is_within_the_stated_error(T, r, sigma, q, right):
    """Review R3-F2: inside the validated domain (no warning) the automatic-grid American price must
    be within the worst error the warning text and the docstring state. The old text said 4.2e-4 S,
    measured only at (r, q) in {(5%, 0), (2%, 3%)}; at r 10% / 15%, sigma 60%, T 10 the error is
    7.2e-4 S / 1.0e-3 S. Reference: mean of the oracle CRR at n = 4000 and 4001 (independent
    lattice; 34.504544 / 27.680064 / 38.082396, within 1.3e-5 S of n = 8000)."""
    res = fdm.price(S, K, T, r, sigma, q, right, style="american")
    assert KEY not in res.diagnostics and not _has_lm_warning(res)
    ref = 0.5 * sum(O.crr(S, K, T, r, sigma, q, right, american=True, n=n) for n in (4000, 4001))
    worst = fdm._AUTO_INSIDE_WORST
    # the stated bound is the measured one recorded with the oracle goldens (Appendix A FDM-auto)
    assert_close(worst, FDM_AUTO["worst_inside"], rtol=1e-15, label="stated = measured bound")
    assert abs(res.price - ref) <= worst * S, (res.price, ref, (res.price - ref) / S, worst)
    # the warning text quotes the same bound and the carry range it was measured on
    out = fdm.price(S, K, 30.0, r, sigma, q, right, style="american")
    (msg,) = [w for w in out.diagnostics["warnings"] if str(w).startswith(KEY)]
    assert f"{worst:.1e}" in msg and "r, q in [-1%, 15%]" in msg, msg


@pytest.mark.parametrize("T, sigma", [(10.5, 0.30), (6.3, 0.80), (100.0, 0.10)])
def test_fdm_warning_just_outside_the_domain(T, sigma):
    res = fdm.price(S, K, T, R, sigma, 0.0, "put")
    assert res.diagnostics.get(KEY) is True and _has_lm_warning(res)


@pytest.mark.parametrize("n_space, n_time", [(401, 200), (801, None), (None, 400)])
def test_fdm_warning_iff_some_axis_was_auto_sized(n_space, n_time):
    """Explicit grids at any T carry no flag; one auto-sized axis is enough to warn."""
    res = fdm.price(S, K, 100.0, R, SIG, 0.0, "put", style="american", n_space=n_space, n_time=n_time)
    auto = n_space is None or n_time is None
    assert (res.diagnostics.get(KEY) is True) == auto
    assert _has_lm_warning(res) == auto
    if not auto:
        assert KEY not in res.diagnostics


def test_fdm_explicit_grid_prices_unchanged_and_never_warn():
    """The explicit pre-edit grid 401 x 200 gives the same (auto) price, without the flag."""
    res = fdm.price(S, K, 100.0, R, SIG, 0.0, "put", style="american", n_space=401, n_time=200)
    assert_close(res.price, FDM_AUTO["am_put_100y_auto"], rtol=1e-15)
    assert KEY not in res.diagnostics


def test_fdm_warning_applies_to_array_calls():
    """European and American, scalar and array: an array chain at T = 30 is flagged once."""
    res = fdm.price(S, np.array([90.0, 100.0, 110.0]), 30.0, R, SIG, 0.0, "call")
    assert res.diagnostics.get(KEY) is True and _has_lm_warning(res)
    het = fdm.price(S, K, np.array([1.0, 30.0]), R, SIG, 0.0, "put", style="american")
    assert het.diagnostics.get("elementwise") is True
    assert het.diagnostics.get(KEY) is True     # collapsed (review R3-F8), not the merged [None, True]


def test_fdm_heterogeneous_array_flag_collapses_to_true_with_a_per_element_mask():
    """Review R3-F8 (contract M11: the flag is True for scalar AND array calls). A heterogeneous
    array is priced element by element and its diagnostics are merged per element; the flag used to
    merge to [None, True], so ``diagnostics[KEY] is True`` was False for a chain holding a flagged
    element. Now: True when any element is flagged, the per-element mask under KEY + "_elements"
    (C order over the evaluated elements), and the flagged element's own warning list holds the text.
    Expected flags from the domain rule itself (T > 10 or sigma sqrt T > 2 on an auto grid)."""
    T_arr = np.array([1.0, 50.0, 4.0])
    sig_arr = np.array([0.3, 0.3, 1.2])          # sigma sqrt T: 0.3, 2.12, 2.4
    want = [bool(t > 10.0 or s * math.sqrt(t) > 2.0) for t, s in zip(T_arr, sig_arr)]
    assert want == [False, True, True]
    res = fdm.price(np.array([100.0, 100.0, 100.0]), K, T_arr, R, sig_arr, 0.0, "call")
    d = res.diagnostics
    assert d.get("elementwise") is True
    assert d[KEY] is True
    assert d[KEY + "_elements"] == want
    assert d.get(KEY) is True or _has_lm_warning(res)          # the documented detection
    per = d["warnings"]
    assert len(per) == 3 and per[0] is None
    for entry, flagged in zip(per, want):
        has = entry is not None and any(str(w).startswith(KEY) for w in entry)
        assert has == flagged
    for i, (t, s) in enumerate(zip(T_arr, sig_arr)):          # same prices as scalar calls
        assert_close(res.price[i], fdm.price(100.0, K, t, R, s, 0.0, "call").price, rtol=1e-15)
    inside = fdm.price(S, K, np.array([1.0, 2.0]), R, SIG, 0.0, "put", style="american")
    assert KEY not in inside.diagnostics and KEY + "_elements" not in inside.diagnostics


def test_fdm_greek_legs_do_not_duplicate_the_warning():
    res = fdm.price(S, K, 30.0, R, SIG, 0.0, "put", greeks=True)
    assert sum(str(w).startswith(KEY) for w in res.diagnostics["warnings"]) == 1


def test_fdm_limit_paths_have_no_grid_and_no_warning():
    """sigma sqrt(T) <= 1e-6 and T = 0 use the closed limits: no grid, so no grid warning."""
    for T, sigma in ((50.0, 1e-8), (0.0, 0.3)):
        res = fdm.price(S, K, T, R, sigma, 0.0, "call")
        assert KEY not in res.diagnostics


# --------------------------------------------------------------------------------------------- #
# CRR long maturity (ME-02, GV-ME-05b)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.replication
def test_crr_5000_american_put_100y_within_0p1pct_of_eq52():
    """Replication (approximate, ME-02 / ME-25): CRR-5000 American put at 100 y vs Eq. 52 23.2146791256
    (oracle): -0.042%; dlab equals the oracle CRR on the same lattice to rounding."""
    eq52 = O.perpetual_put(S, K, R, SIG)
    assert_close(eq52, GV05["G"], rtol=1e-12)
    px = binomial.price(S, K, 100.0, R, SIG, 0.0, "put", style="american", steps=5000).price
    assert abs(px / eq52 - 1.0) <= 1e-3
    assert_close(px, GV05["crr5000_100y"], rtol=1e-10, label="dlab CRR vs oracle CRR (same lattice)")
    assert px < eq52   # finite maturity is worth less than the perpetual


@pytest.mark.replication
def test_crr_5000_american_put_100y_q2_within_0p1pct_of_q_put():
    """Approximate: q = 2% vs the [X] generalized-root perpetual put 26.8545250700 (oracle): -0.059%."""
    ref = O.perpetual_put_q(S, K, R, 0.02, SIG)["value"]
    px = binomial.price(S, K, 100.0, R, SIG, 0.02, "put", style="american", steps=5000).price
    assert abs(px / ref - 1.0) <= 1e-3
    assert_close(px, GV05["crr5000_100y_q2"], rtol=1e-10)


def test_wiring_router_perpetual_routes_and_the_perpetuals_module():
    """Wiring: T = inf routes to the perpetual closed forms of ``dlab.models.perpetuals`` (reason
    names them); CRR-5000 at 100 y is within 0.1% of that module's Eq. 52 and q-put values (which
    equal the oracle: B5's tests). The module is imported unconditionally: an ImportError inside it
    fails this test (review R5-07)."""
    import dlab.models.perpetuals as P
    from dlab.models.exercise import ConstantDollarDividend, route

    put = route("put", K, math.inf, r=R)
    assert put.route == "PERPETUAL_CLOSED_FORM" and "perpetual_american_put" in put.reason
    putq = route("put", K, math.inf, r=R, q=0.02)
    assert "perpetual_american_put_q" in putq.reason
    eq52 = P.perpetual_american_put(S, K, R, SIG).price
    assert_close(eq52, GV05["G"], rtol=1e-12)
    assert abs(GV05["crr5000_100y"] / eq52 - 1.0) <= 1e-3
    qput = P.perpetual_american_put_q(S, K, R, SIG, q=0.02).price
    assert abs(GV05["crr5000_100y_q2"] / qput - 1.0) <= 1e-3
    call46 = route("call", K, math.inf, r=R, dividends=ConstantDollarDividend(d=3.0))
    assert call46.route == "PERPETUAL_CLOSED_FORM" and call46.rule == "eq46"
    assert "perpetual_call_constant_dividend" in call46.reason


def test_crr_50y_matches_the_finite_tau_reference_not_the_perpetual():
    """ME-02: at 50 y the finite-maturity gap (-0.42%) dominates; compare with the converged
    finite-tau reference 23.116087 (oracle CRR-20000), not with Eq. 52."""
    px = binomial.price(S, K, 50.0, R, SIG, 0.0, "put", style="american", steps=5000).price
    assert_close(px, GV05["crr20000_50y"], rtol=1e-3)
    assert abs(px / O.perpetual_put(S, K, R, SIG) - 1.0) > 1e-3   # the perpetual is the wrong target


@pytest.mark.slow
def test_crr_20000_50y_converged_reference():
    px = binomial.price(S, K, 50.0, R, SIG, 0.0, "put", style="american", steps=20000).price
    assert_close(px, GV05["crr20000_50y"], rtol=1e-8, label="dlab vs oracle CRR-20000 (same lattice)")


def test_fdm_explicit_1601x8000_american_put_100y_within_0p1pct():
    """FDM long maturity on an explicit grid (ME-02 clarification): 23.203030 (-0.050%). The automatic
    grid is not tested for accuracy (it is flagged above)."""
    res = fdm.price(S, K, 100.0, R, SIG, 0.0, "put", style="american", n_space=1601, n_time=8000)
    eq52 = O.perpetual_put(S, K, R, SIG)
    assert abs(res.price / eq52 - 1.0) <= 1e-3
    assert_close(res.price, FDM_AUTO["am_put_100y_1601x8000"], rtol=1e-12, label="pre-edit fine grid")
    assert KEY not in res.diagnostics
    assert math.isfinite(res.price)
