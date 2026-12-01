"""Exercise-boundary diagnostics of the American CRR / LR lattices and the FDM solver (contract §7.4,
§7.5; decision M8; catalog ME.C11; SPEC_MERTON §3.6 Eqs. 44a/44b/45, §4 Fig. 3).

Single-option American calls (all six numeric inputs 0-d) add
``diagnostics["exercise_boundary_curve"] = {"t", "tau", "S_star", "node_spacing"}`` (steps 0 .. n-1)
and ``diagnostics["boundary_at_valuation"]`` (earliest step with a finite S*), computed on the base
solve only, with the 64 eps max(K, S) tie margin, after the ME-26 no-early-exercise gate. Array and
European calls carry no curve; an American array call carries
``diagnostics["exercise_boundary_note"] = "single-option calls only"``.

Goldens: the Kim (1990) integral-equation boundary and the oracle CRR with boundary capture of
``dlab.tests._p5_oracle`` (``GOLDENS["GV-ME-20"]``; live ``crr(..., boundary=True)`` for whole-curve
checks). The CRR boundary is compared with the IE curve at the same tau, within one node spacing
(a CRR tree cannot resolve S*(tau = T): its first finite step is where the bottom node first crosses
the boundary). Prices are pinned to the pre-edit engine outputs (bit-identity, not accuracy).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.models import binomial, finite_difference as fdm
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

S = K = 100.0
R, SIG, T = 0.05, 0.30, 1.0
GV20 = O.GOLDENS["GV-ME-20"].values
GATE_NOTE = "no early exercise (ME-26 gate)"
CURVE_KEYS = {"t", "tau", "S_star", "node_spacing"}
BAV_KEYS = {"S_star", "tau", "distance", "step", "tau_gap"}


def _curve(res):
    return res.diagnostics["exercise_boundary_curve"], res.diagnostics["boundary_at_valuation"]


def _same_curve(a, b, *, rtol, label=""):
    fa, fb = np.isfinite(a), np.isfinite(b)
    assert np.array_equal(fa, fb), f"{label}: finite masks differ ({int((fa ^ fb).sum())} steps)"
    if fa.any():
        assert_close(a[fa], b[fb], rtol=rtol, label=label)


@pytest.fixture(scope="module")
def crr5000():
    return binomial.price(S, K, T, R, SIG, 0.0, "put", style="american", steps=5000)


# --------------------------------------------------------------------------------------------- #
# CRR: GV-ME-20 (q = 0) and q = 2%
# --------------------------------------------------------------------------------------------- #
def test_crr_curve_layout_and_price_unchanged(crr5000):
    curve, bav = _curve(crr5000)
    assert set(curve) == CURVE_KEYS
    n = 5000
    for k in CURVE_KEYS:
        assert curve[k].shape == (n,), k
        assert not curve[k].flags.writeable, k
    dt = T / n
    assert_close(curve["t"], np.arange(n) * dt, atol=1e-15)
    assert_close(curve["tau"], T - np.arange(n) * dt, atol=1e-15)
    fin = np.isfinite(curve["S_star"])
    assert_close(curve["node_spacing"][fin], 2.0 * curve["S_star"][fin] * SIG * math.sqrt(dt), rtol=1e-15)
    assert np.isnan(curve["node_spacing"][~fin]).all()
    assert set(bav) == BAV_KEYS
    assert_close(crr5000.price, GV20["crr5000"]["price"], rtol=1e-12, label="dlab vs oracle CRR")
    assert "boundary_note" not in crr5000.diagnostics


def test_crr_boundary_matches_the_oracle_lattice(crr5000):
    """Same lattice, same capture rule (contract §7.4): S* at the earliest step and at tau .5 / .1."""
    curve, bav = _curve(crr5000)
    g = GV20["crr5000"]
    assert bav["step"] == g["earliest_step"] == 87
    assert_close(bav["tau"], g["earliest_tau"], atol=1e-12)
    assert_close(bav["tau_gap"], 87 * T / 5000, atol=1e-15)
    assert_close(bav["S_star"], g["earliest_S_star"], rtol=1e-12)
    assert_close(bav["distance"], math.log(S / g["earliest_S_star"]), rtol=1e-12)
    for tau in (0.5, 0.1):
        i = int(np.argmin(np.abs(curve["tau"] - tau)))
        assert_close(curve["S_star"][i], g[tau], rtol=1e-12, label=f"S*({tau})")
    i5 = int(np.argmin(np.abs(curve["tau"] - 0.5)))
    i1 = int(np.argmin(np.abs(curve["tau"] - 0.1)))
    assert_close(curve["node_spacing"][i5], g["spacing_05"], rtol=1e-12)
    assert_close(curve["node_spacing"][i1], g["spacing_01"], rtol=1e-12)
    assert np.isnan(curve["S_star"][:87]).all() and np.isfinite(curve["S_star"][87])


def test_crr_boundary_vs_kim_ie_at_the_same_tau(crr5000):
    """GV-ME-20: |CRR S*_i - IE(tau_i)| <= node_spacing_i at tau .5, .1 and the earliest step (0.9826)."""
    curve, bav = _curve(crr5000)
    ie = {0.5: GV20["kim_N2000"][0.5], 0.1: GV20["kim_N2000"][0.1], 0.9826: GV20["kim_N1000"][0.9826]}
    for tau, ref in ie.items():
        i = int(np.argmin(np.abs(curve["tau"] - tau)))
        assert abs(curve["tau"][i] - tau) < 1e-9
        err = abs(curve["S_star"][i] - ref)
        assert err <= curve["node_spacing"][i], (tau, curve["S_star"][i], ref, curve["node_spacing"][i])
    assert bav["tau_gap"] > 0.0   # S*(tau = T) is not resolvable on a CRR tree (one node at step 0)


def test_crr_boundary_q2_vs_kim_ie_and_oracle():
    res = binomial.price(S, K, T, R, SIG, 0.02, "put", style="american", steps=5000)
    curve, bav = _curve(res)
    g = GV20["crr5000_q2"]
    assert bav["step"] == g["earliest_step"] == 98
    assert_close(bav["tau"], g["earliest_tau"], atol=1e-12)
    i5 = int(np.argmin(np.abs(curve["tau"] - 0.5)))
    assert_close(curve["S_star"][i5], g[0.5], rtol=1e-12)
    for tau in (0.5, 0.9804):
        i = int(np.argmin(np.abs(curve["tau"] - tau)))
        assert abs(curve["S_star"][i] - GV20["kim_N2000_q2"][tau]) <= curve["node_spacing"][i], tau


@pytest.mark.parametrize("right, r, q, n", [("put", 0.05, 0.0, 400), ("put", 0.05, 0.03, 401),
                                            ("call", 0.02, 0.05, 400), ("call", 0.03, 0.08, 333)])
def test_crr_whole_curve_equals_the_oracle_capture(right, r, q, n):
    """Every step: same finite mask and S* to rounding as ``_p5_oracle.crr(..., boundary=True)``."""
    res = binomial.price(110.0, K, 0.75, r, 0.25, q, right, style="american", steps=n)
    o_px, o_curve = O.crr(110.0, K, 0.75, r, 0.25, q, right, american=True, n=n, boundary=True)
    curve, bav = _curve(res)
    assert_close(res.price, o_px, rtol=1e-12)
    _same_curve(curve["S_star"], o_curve["S_star"], rtol=1e-12, label=f"{right} S*")
    ob = o_curve["boundary_at_valuation"]
    assert bav["step"] == ob["step"]
    for k in ("S_star", "tau", "distance", "tau_gap"):
        assert_close(bav[k], ob[k], rtol=1e-12, atol=1e-15, label=k)


def test_crr_call_boundary_by_put_call_symmetry():
    """Call side (S* = min over exercised nodes): American call (r 2%, q 5%) boundary = K^2 / the put
    boundary with r and q swapped (McDonald-Schroder symmetry); IE put C(.5) at r 5%, q 2% (Kim)."""
    res = binomial.price(S, K, T, 0.02, SIG, 0.05, "call", style="american", steps=2000)
    curve, bav = _curve(res)
    i = int(np.argmin(np.abs(curve["tau"] - 0.5)))
    ref = K * K / GV20["kim_N2000_q2"][0.5]
    assert abs(curve["S_star"][i] - ref) <= curve["node_spacing"][i], (curve["S_star"][i], ref)
    fin = curve["S_star"][np.isfinite(curve["S_star"])]
    assert (fin > K).all()


def test_crr_monotone_within_each_parity_never_on_adjacent_steps(crr5000):
    """Lattice parity (contract §7.4): even and odd steps sit on interleaved node sets, so the raw
    curve reverses on adjacent steps; within each parity the put boundary is monotone (S* rises as
    expiry nears) and stays above the perpetual boundary C* (Eq. 52)."""
    curve, _ = _curve(crr5000)
    s = curve["S_star"]
    for par in (0, 1):
        v = s[par::2]
        v = v[np.isfinite(v)]
        assert v.size > 2000
        assert np.sum(np.diff(v) < -1e-9) == 0, par
    raw = s[np.isfinite(s)]
    assert np.sum(np.diff(raw) < -1e-9) > 0   # adjacent steps do reverse (documented, never asserted)
    assert (raw > O.perpetual_put_boundary(K, R, SIG)).all()


def test_crr_long_maturity_boundary_approaches_c_star():
    """tau grows -> S* falls toward C* = 52.6316 (Eq. 52) from above."""
    c_star = O.perpetual_put_boundary(K, R, SIG)
    near = {}
    for TT in (1.0, 20.0):
        res = binomial.price(S, K, TT, R, SIG, 0.0, "put", style="american", steps=2000)
        curve, bav = _curve(res)
        near[TT] = bav["S_star"]
        assert bav["S_star"] > c_star
    assert near[20.0] < near[1.0]
    assert near[20.0] - c_star < 0.2 * (near[1.0] - c_star)


def test_lr_curve_structure_and_ie():
    """Leisen-Reimer (odd steps, strike-centred nodes): node_spacing = S* ln(u/d)."""
    res = binomial.price(S, K, T, R, SIG, 0.0, "put", style="american", steps=2001, method="lr")
    curve, bav = _curve(res)
    n = res.diagnostics["steps_effective"]
    assert curve["S_star"].shape == (n,)
    i = int(np.argmin(np.abs(curve["tau"] - 0.5)))
    fin = np.isfinite(curve["S_star"])
    assert (curve["node_spacing"][fin] > 0).all()
    assert abs(curve["S_star"][i] - GV20["kim_N2000"][0.5]) <= 2.0 * curve["node_spacing"][i]
    assert bav is not None and bav["tau_gap"] > 0.0


def test_greeks_true_records_the_base_solve_only():
    a = binomial.price(S, K, T, R, SIG, 0.0, "put", style="american", steps=301)
    b = binomial.price(S, K, T, R, SIG, 0.0, "put", style="american", steps=301, greeks=True)
    assert_close(b.price, a.price, rtol=1e-15)
    _same_curve(_curve(b)[0]["S_star"], _curve(a)[0]["S_star"], rtol=1e-15, label="greeks legs")
    assert _curve(b)[1]["step"] == _curve(a)[1]["step"]


# --------------------------------------------------------------------------------------------- #
# FDM boundary (explicit grid)
# --------------------------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def fdm801():
    return fdm.price(S, K, T, R, SIG, 0.0, "put", style="american", n_space=801, n_time=2000)


def test_fdm_boundary_vs_kim_ie(fdm801):
    """FDM resolves tau = T (tau_gap 0): IE C(1) 69.1241, C(.5) 74.0887, C(.1) 84.2030 within 2 dx S*."""
    curve, bav = _curve(fdm801)
    assert set(curve) == CURVE_KEYS and set(bav) == BAV_KEYS
    n = 2000
    assert curve["S_star"].shape == (n,)
    assert_close(curve["t"], np.arange(n) * (T / n), atol=1e-15)
    dx = fdm801.diagnostics["dx"]
    assert bav["step"] == 0
    assert_close(bav["tau"], T, rtol=1e-15)
    assert_close(bav["tau_gap"], 0.0, atol=1e-15)
    for tau, ref in ((1.0, GV20["kim_N2000"][1.0]), (0.5, GV20["kim_N2000"][0.5]),
                     (0.1, GV20["kim_N2000"][0.1])):
        i = int(np.argmin(np.abs(curve["tau"] - tau)))
        assert abs(curve["S_star"][i] - ref) <= 2.0 * dx * curve["S_star"][i], (tau, curve["S_star"][i], ref)
    fin = np.isfinite(curve["S_star"])
    assert_close(curve["node_spacing"][fin], curve["S_star"][fin] * dx, rtol=1e-15)
    # pinned on Windows; a different BLAS / libm moves the last digits (Linux CI: within 1e-14 relative)
    assert_close(fdm801.price, 9.869463342011077, rtol=1e-12, label="pre-edit price")


def test_fdm_boundary_monotone_with_one_dx_slack(fdm801):
    curve, _ = _curve(fdm801)
    dx = fdm801.diagnostics["dx"]
    s = curve["S_star"]
    assert np.isfinite(s).all()
    # put: S* rises toward expiry (calendar index i), up to one grid cell
    assert (np.diff(np.log(s)) >= -dx - 1e-12).all()
    assert (s > O.perpetual_put_boundary(K, R, SIG)).all()


def test_fdm_call_boundary_by_symmetry():
    res = fdm.price(S, K, T, 0.02, SIG, 0.05, "call", style="american", n_space=801, n_time=2000)
    curve, _ = _curve(res)
    i = int(np.argmin(np.abs(curve["tau"] - 0.5)))
    ref = K * K / GV20["kim_N2000_q2"][0.5]
    dx = res.diagnostics["dx"]
    assert abs(curve["S_star"][i] - ref) <= 2.0 * dx * curve["S_star"][i]


# --------------------------------------------------------------------------------------------- #
# ME-26 gate first; tie margin; scope (single-option American calls only)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("steps, pinned", [(501, 11.929401000382608), (5000, 11.922942332066803)])
def test_no_early_exercise_put_r0_crr(steps, pinned):
    res = binomial.price(S, K, T, 0.0, SIG, 0.0, "put", style="american", steps=steps)
    assert res.diagnostics["exercise_boundary_curve"] is None
    assert res.diagnostics["boundary_at_valuation"] is None
    assert res.diagnostics["boundary_note"] == GATE_NOTE
    assert_close(res.price, pinned, rtol=1e-15, label="pre-edit price")


def test_no_early_exercise_put_r0_fdm_and_call_q0_both_engines():
    cases = [
        (fdm.price(S, K, T, 0.0, SIG, 0.0, "put", style="american"), 11.922522439567798),
        (binomial.price(S, K, T, R, SIG, 0.0, "call", style="american"), 14.236735798670548),
        (fdm.price(S, K, T, R, SIG, 0.0, "call", style="american"), 14.230341240831674),
    ]
    for res, pinned in cases:
        assert res.diagnostics["exercise_boundary_curve"] is None
        assert res.diagnostics["boundary_at_valuation"] is None
        assert res.diagnostics["boundary_note"] == GATE_NOTE
        assert_close(res.price, pinned, rtol=1e-12)  # Linux CI: 1.3e-15 relative off the Windows pin


@pytest.mark.parametrize("r, q, right", [(-0.02, -0.01, "put"), (-0.02, -0.03, "call"),
                                         (0.0, 0.0, "call"), (-0.01, 0.02, "put")])
def test_gate_uses_the_me26_flat_rule(r, q, right):
    """Put gated iff r <= min(q, 0); call iff q <= min(r, 0) (approximations._call_gate wiring)."""
    from dlab.models.approximations import _call_gate

    gated = _call_gate(q, r) if right == "put" else _call_gate(r, q)
    assert gated
    for res in (binomial.price(S, K, T, r, SIG, q, right, style="american", steps=101),
                fdm.price(S, K, T, r, SIG, q, right, style="american")):
        assert res.diagnostics["boundary_note"] == GATE_NOTE
        assert res.diagnostics["exercise_boundary_curve"] is None


@pytest.mark.parametrize("r, q, right", [(-0.03, -0.02, "call"), (-0.02, -0.03, "put")])
def test_band_regimes_are_scanned_not_gated(r, q, right):
    """ME-26 band regimes (call r < q < 0, put q < r < 0) have a bounded exercise band: not gated,
    so the scan runs (a curve is reported; S* is the band's put-max / call-min edge)."""
    from dlab.models.approximations import _call_band

    assert _call_band(r, q) if right == "call" else _call_band(q, r)
    res = binomial.price(120.0 if right == "call" else 80.0, K, 2.0, r, 0.2, q, right,
                         style="american", steps=400)
    assert res.diagnostics["exercise_boundary_curve"] is not None
    assert "boundary_note" not in res.diagnostics or res.diagnostics["boundary_note"] != GATE_NOTE


@pytest.mark.parametrize("n", [501, 2000, pytest.param(5000, marks=pytest.mark.slow)])
def test_tie_margin_without_the_gate_marks_no_node_at_r0(n):
    """Internal scan helper called directly on the r = 0 tree (gate bypassed): continuation and
    intrinsic tie to rounding everywhere in the money; the 64 eps max(K, S) margin marks nothing."""
    dt, u, d, p = binomial._crr_params(T, 0.0, 0.0, SIG, n)
    out = np.full(n, np.nan)
    v0, _, _ = binomial._rollback(S, np.array([[K]]), 0.0, n, "put", True, u, d, p, dt, boundary_out=out)
    assert np.isnan(out).all()
    # the plain ">=" rule on the same tree (in-test copy of the rollback) does mark tie steps
    disc = math.exp(-0.0 * dt)
    j = np.arange(n + 1)
    V = np.maximum(-(S * u**j * d ** (n - j) - K), 0.0)
    plain = 0
    for i in range(n - 1, -1, -1):
        V = disc * (p * V[1:] + (1.0 - p) * V[:-1])
        Si = S * u ** np.arange(i + 1) * d ** (i - np.arange(i + 1))
        ex = np.maximum(-(Si - K), 0.0)
        plain += bool(((ex >= V) & (ex > 0)).any())
        V = np.maximum(V, ex)
    assert plain > 0
    assert_close(v0[0], V[0], rtol=1e-15)


def test_no_exercise_region_note():
    """Outside the gate the scan runs; when no node is ever exercised (a one-step tree whose only
    scanned node, step 0, is at the money) the curve is all NaN and boundary_at_valuation is None."""
    res = binomial.price(S, K, 0.01, 0.01, 0.2, 0.02, "call", style="american", steps=1)
    curve, bav = _curve(res)
    assert curve is not None and curve["S_star"].shape == (1,)
    assert np.isnan(curve["S_star"]).all()
    assert bav is None and res.diagnostics["boundary_note"] == "no exercise region"


def test_array_and_european_calls_carry_no_curve():
    am_arr = binomial.price(S, np.array([90.0, 100.0]), T, R, SIG, 0.0, "put", style="american", steps=101)
    one = binomial.price(S, np.array([100.0]), T, R, SIG, 0.0, "put", style="american", steps=101)
    het = binomial.price(S, K, np.array([0.5, 1.0]), R, SIG, 0.0, "put", style="american", steps=101)
    f_arr = fdm.price(np.array([100.0]), K, T, R, SIG, 0.0, "put", style="american")
    for res in (am_arr, one, het, f_arr):
        assert "exercise_boundary_curve" not in res.diagnostics
        assert "boundary_at_valuation" not in res.diagnostics
        assert res.diagnostics["exercise_boundary_note"] == "single-option calls only"
    for res in (binomial.price(S, K, T, R, SIG, 0.0, "put", steps=101),
                fdm.price(S, K, T, R, SIG, 0.0, "put")):
        for key in ("exercise_boundary_curve", "boundary_at_valuation", "exercise_boundary_note",
                    "boundary_note"):
            assert key not in res.diagnostics, key


def test_degenerate_limits_have_no_lattice_curve():
    for res in (binomial.price(S, K, 0.0, R, SIG, 0.0, "put", style="american"),
                binomial.price(S, K, T, R, 0.0, 0.0, "put", style="american"),
                binomial.price(0.0, K, T, R, SIG, 0.0, "put", style="american"),
                fdm.price(S, K, T, R, 1e-9, 0.0, "put", style="american"),
                binomial.price(math.nan, K, T, R, SIG, 0.0, "put", style="american")):
        assert res.diagnostics["exercise_boundary_curve"] is None
        assert res.diagnostics["boundary_at_valuation"] is None
        assert res.diagnostics["boundary_note"].startswith("no ")


def test_fdm_nan_input_and_nan_grid_price_have_no_curve():
    """A NaN input is not solved; a grid whose price is NaN (cell Peclet > 3 on an explicit coarse
    grid) reports no boundary from the untrusted solve."""
    res = fdm.price(math.nan, K, T, R, SIG, 0.0, "put", style="american")
    assert res.diagnostics["exercise_boundary_curve"] is None
    assert res.diagnostics["boundary_note"].startswith("no ")
    bad = fdm.price(S, K, T, R, 0.01, 0.0, "put", style="american", n_space=11, n_time=50)
    assert math.isnan(bad.price) and "error" in bad.diagnostics
    assert bad.diagnostics["exercise_boundary_curve"] is None
    assert bad.diagnostics["boundary_at_valuation"] is None
    assert bad.diagnostics["boundary_note"].startswith("no boundary (grid price NaN")


def test_curve_arrays_are_read_only_and_floats_in_bav():
    res = fdm.price(S, K, T, R, SIG, 0.0, "put", style="american", n_space=201, n_time=100)
    curve, bav = _curve(res)
    for k in CURVE_KEYS:
        assert not curve[k].flags.writeable, k
    assert type(bav["step"]) is int
    for k in ("S_star", "tau", "distance", "tau_gap"):
        assert type(bav[k]) is float, k


def test_exercise_boundary_key_of_baw_is_not_reused():
    """The BAW / BjS scalar key ``exercise_boundary`` keeps its meaning; lattices never set it."""
    res = binomial.price(S, K, T, R, SIG, 0.0, "put", style="american", steps=101)
    assert "exercise_boundary" not in res.diagnostics
    res = fdm.price(S, K, T, R, SIG, 0.0, "put", style="american")
    assert "exercise_boundary" not in res.diagnostics


@pytest.mark.slow
def test_crr_20000_boundary_vs_ie():
    """steps 20000: CRR C(.5) 73.991, C(.1) 84.034 (oracle) within one node spacing of IE."""
    res = binomial.price(S, K, T, R, SIG, 0.0, "put", style="american", steps=20000)
    curve, _ = _curve(res)
    for tau in (0.5, 0.1):
        i = int(np.argmin(np.abs(curve["tau"] - tau)))
        assert_close(curve["S_star"][i], GV20["crr20000"][tau], atol=1e-3)
        assert abs(curve["S_star"][i] - GV20["kim_N2000"][tau]) <= curve["node_spacing"][i]
