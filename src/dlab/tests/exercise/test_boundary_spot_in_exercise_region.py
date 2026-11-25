"""Exercise-boundary diagnostics when the spot is already inside the exercise region (review finding
R3-F1; contract §7.4, M8; SPEC_MERTON §3.6 Eqs. 44a/44b/45).

A CRR / LR tree has one node at step 0, the spot. When the spot is inside the exercise region (put
S < S*, call S > S*) that node is exercised, and so is every node of the first steps: the whole step
lies inside the region, so the largest (put) / smallest (call) exercised node is only the step's top
(bottom) node, a censored reading that bounds S* from one side and says nothing about where it is.
The pre-fix engine reported those censored readings as the boundary (``boundary_at_valuation`` =
{S_star: S, distance: 0, step 0}: "the spot sits on the boundary at tau = T", although S*(T) is far
away; S = 50 is even below the perpetual C* = 52.63, impossible for a finite-maturity put boundary).

The rule tested here: a step's S* is recorded only when the exercised set is bracketed within the step
(put: the step's top node is not exercised; call: its bottom node is not exercised); censored steps are
NaN in the curve, ``boundary_at_valuation`` comes from the earliest bracketed step, and
``diagnostics["boundary_note"]`` starts with "spot inside the exercise region" when the step-0 node
(the spot) is exercised.

Goldens (independent of the code under test): the Kim (1990) integral-equation boundary of
``dlab.tests._p5_oracle.kim_boundary`` on the tree's own tau grid (call side by McDonald-Schroder
put-call symmetry, C_call(r, q) = K^2 / C_put(q, r)); the perpetual boundary C* (Eq. 52); the CRR node
layout S u^(2j - i) with u = e^{sigma sqrt(dt)} computed in the test; the oracle CRR capture
``_p5_oracle.crr(..., boundary=True)`` (which applies the same censoring rule since the integration
round; ``censor=False`` gives its raw capture) for the wiring comparison.
"""
from __future__ import annotations

import functools
import math

import numpy as np
import pytest

from dlab.models import binomial, finite_difference as fdm
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

K, T, R, SIG = 100.0, 1.0, 0.05, 0.30
INSIDE = "spot inside the exercise region"


@functools.lru_cache(maxsize=None)
def _kim_put(r: float, q: float, sigma: float, n: int):
    """Kim IE put boundary on the uniform tau grid k T / n (index k = n - step)."""
    return O.kim_boundary(K, T, r, sigma, q, n)


def _ie_put_at_step(r, q, sigma, n, step):
    tau, C = _kim_put(r, q, sigma, n)
    k = n - step
    assert abs(tau[k] - (T - step * T / n)) < 1e-12
    return float(C[k])


def _curve(res):
    return res.diagnostics["exercise_boundary_curve"], res.diagnostics["boundary_at_valuation"]


# --------------------------------------------------------------------------------------------- #
# CRR put, S < S*(T)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("S, n", [(50.0, 501), (60.0, 500), (68.0, 500)])
def test_crr_put_spot_inside_region_reads_a_bracketed_boundary(S, n):
    res = binomial.price(S, K, T, R, SIG, 0.0, "put", style="american", steps=n)
    assert_close(res.price, K - S, rtol=1e-15, label="exercised at once: intrinsic")
    curve, bav = _curve(res)
    assert bav is not None
    step = bav["step"]
    assert step > 0 and bav["tau_gap"] > 0.0          # the spot's step cannot bracket S*
    ref = _ie_put_at_step(R, 0.0, SIG, n, step)
    assert abs(bav["S_star"] - ref) <= curve["node_spacing"][step], (bav, ref)
    assert bav["S_star"] > O.perpetual_put_boundary(K, R, SIG)   # a finite-T put boundary > C*
    # the reading is the largest exercised node (the lower bracket of S*), which may be the spot's
    # own level (S = 68: step 2 has nodes 68 u^-2, 68, 68 u^2 and only the upper one continues)
    assert bav["S_star"] >= S
    assert_close(bav["distance"], math.log(S / bav["S_star"]), rtol=1e-12, atol=1e-15)
    assert bav["distance"] <= 0.0
    assert abs(bav["distance"] - math.log(S / ref)) <= curve["node_spacing"][step] / bav["S_star"]
    assert res.diagnostics["boundary_note"].startswith(INSIDE)


@pytest.mark.parametrize("S, n", [(50.0, 501), (60.0, 500)])
def test_crr_put_no_censored_reading_in_the_curve(S, n):
    """Every finite S*_i lies strictly below the step's top node S u^i (the exercised set is
    bracketed within the step) and, at tau .5 and .1, within one node spacing of the IE boundary."""
    res = binomial.price(S, K, T, R, SIG, 0.0, "put", style="american", steps=n)
    curve, _ = _curve(res)
    s = curve["S_star"]
    u = math.exp(SIG * math.sqrt(T / n))
    top = S * u ** np.arange(n)
    fin = np.isfinite(s)
    assert fin.any()
    assert (s[fin] < top[fin] * (1.0 - 1e-12)).all()
    assert (s[fin] > O.perpetual_put_boundary(K, R, SIG)).all()
    for tau in (0.5, 0.1):
        i = int(np.argmin(np.abs(curve["tau"] - tau)))
        assert abs(s[i] - _ie_put_at_step(R, 0.0, SIG, n, i)) <= curve["node_spacing"][i], tau


def test_wiring_crr_curve_differs_from_the_uncensored_oracle_only_on_censored_steps():
    """The raw oracle capture (``censor=False``): wherever dlab is finite both agree to rounding; where
    they differ the oracle reading is exactly the step's top node (the whole step exercised). The
    censored oracle (its default) agrees with dlab on every step, NaN mask included."""
    S, n = 50.0, 501
    res = binomial.price(S, K, T, R, SIG, 0.0, "put", style="american", steps=n)
    _, c_curve = O.crr(S, K, T, R, SIG, 0.0, "put", american=True, n=n, boundary=True)
    s_dlab = _curve(res)[0]["S_star"]
    assert np.array_equal(np.isfinite(s_dlab), np.isfinite(c_curve["S_star"]))
    assert_close(s_dlab[np.isfinite(s_dlab)], c_curve["S_star"][np.isfinite(s_dlab)], rtol=1e-12)
    assert_close(_curve(res)[1]["S_star"], c_curve["boundary_at_valuation"]["S_star"], rtol=1e-12)
    _, o_curve = O.crr(S, K, T, R, SIG, 0.0, "put", american=True, n=n, boundary=True, censor=False)
    s, o = _curve(res)[0]["S_star"], o_curve["S_star"]
    fin = np.isfinite(s)
    assert_close(s[fin], o[fin], rtol=1e-12)
    cens = np.isfinite(o) & ~fin
    assert cens.sum() > 0 and cens[0]
    u = math.exp(SIG * math.sqrt(T / n))
    idx = np.flatnonzero(cens)
    assert_close(o[idx], S * u ** idx, rtol=1e-12, label="censored = top node")


def test_crr_put_deep_inside_region_no_step_brackets_the_boundary():
    """S = 10 on 50 steps: the IE boundary lies above every step's top node S u^i (whole tree inside
    the exercise region), so no step resolves S*: boundary_at_valuation None, curve all NaN."""
    S, n = 10.0, 50
    u = math.exp(SIG * math.sqrt(T / n))
    tau_ie, C_ie = _kim_put(R, 0.0, SIG, 500)          # tau_i = (n - i) / n = index 10 (n - i)
    for i in range(n):
        assert S * u**i < C_ie[10 * (n - i)], i        # independent premise: every step is inside
    res = binomial.price(S, K, T, R, SIG, 0.0, "put", style="american", steps=n)
    assert_close(res.price, K - S, rtol=1e-15)
    curve, bav = _curve(res)
    assert bav is None
    assert np.isnan(curve["S_star"]).all()
    assert res.diagnostics["boundary_note"].startswith(INSIDE)


def test_crr_put_outside_region_has_no_inside_note():
    """Control: the spot above the boundary (S = K = 100) keeps the pre-fix readings and no note."""
    res = binomial.price(100.0, K, T, R, SIG, 0.0, "put", style="american", steps=500)
    _, o_curve = O.crr(100.0, K, T, R, SIG, 0.0, "put", american=True, n=500, boundary=True)
    s, o = _curve(res)[0]["S_star"], o_curve["S_star"]
    assert np.array_equal(np.isfinite(s), np.isfinite(o))
    assert_close(s[np.isfinite(s)], o[np.isfinite(o)], rtol=1e-12)
    assert "boundary_note" not in res.diagnostics


# --------------------------------------------------------------------------------------------- #
# CRR call, S > S*(T) (q > r)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("S", [200.0, 140.0])
def test_crr_call_spot_inside_region_reads_a_bracketed_boundary(S):
    r, q, sig, n = 0.03, 0.08, 0.25, 500
    res = binomial.price(S, K, T, r, sig, q, "call", style="american", steps=n)
    assert_close(res.price, S - K, rtol=1e-15, label="exercised at once: intrinsic")
    curve, bav = _curve(res)
    assert bav is not None and bav["step"] > 0
    step = bav["step"]
    ref = K * K / _ie_put_at_step(q, r, sig, n, step)             # put-call symmetry
    assert abs(bav["S_star"] - ref) <= curve["node_spacing"][step], (bav, ref)
    assert K < bav["S_star"] < S
    assert bav["distance"] > 0.0
    assert res.diagnostics["boundary_note"].startswith(INSIDE)
    s = curve["S_star"]
    d = math.exp(-sig * math.sqrt(T / n))
    bottom = S * d ** np.arange(n)
    fin = np.isfinite(s)
    assert (s[fin] > bottom[fin] * (1.0 + 1e-12)).all()            # bracketed: bottom not exercised


# --------------------------------------------------------------------------------------------- #
# Leisen-Reimer and FDM
# --------------------------------------------------------------------------------------------- #
def test_lr_put_spot_inside_region():
    S = 50.0
    res = binomial.price(S, K, T, R, SIG, 0.0, "put", style="american", steps=501, method="lr")
    curve, bav = _curve(res)
    n = res.diagnostics["steps_effective"]
    assert bav is not None and bav["step"] > 0
    ref = _ie_put_at_step(R, 0.0, SIG, n, bav["step"])
    assert abs(bav["S_star"] - ref) <= 2.0 * curve["node_spacing"][bav["step"]], (bav, ref)
    assert bav["S_star"] > O.perpetual_put_boundary(K, R, SIG)
    assert res.diagnostics["boundary_note"].startswith(INSIDE)


@pytest.mark.parametrize("S, right, r, q, sig, ref_fn", [
    (50.0, "put", R, 0.0, SIG, lambda: _ie_put_at_step(R, 0.0, SIG, 500, 0)),
    (200.0, "call", 0.03, 0.08, 0.25, lambda: K * K / _ie_put_at_step(0.08, 0.03, 0.25, 500, 0)),
])
def test_fdm_spot_inside_region_resolves_tau_T(S, right, r, q, sig, ref_fn):
    """FDM brackets the boundary on its grid at tau = T (step 0, tau_gap 0): within 2 dx S* of IE."""
    res = fdm.price(S, K, T, r, sig, q, right, style="american", n_space=801, n_time=2000)
    curve, bav = _curve(res)
    assert bav["step"] == 0
    assert_close(bav["tau_gap"], 0.0, atol=1e-15)
    ref = ref_fn()
    assert abs(bav["S_star"] - ref) <= 2.0 * res.diagnostics["dx"] * bav["S_star"], (bav, ref)
    assert (bav["distance"] < 0.0) if right == "put" else (bav["distance"] > 0.0)
