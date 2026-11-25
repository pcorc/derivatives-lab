"""``dlab.models.black_scholes.price_generalized``: Merton (1973) Eq. 38 / 40 generalized BSM on a
discount factor, an integrated (total) variance and a carry factor (Phase 5 contract §6.1, §6.4).

Goldens come from ``dlab.tests._p5_oracle`` (its own Phi-form ``gen_bsm``, erfc-form
``gen_bsm_erfc``, analytic ``gen_bsm_greeks``, log-linear curve and piecewise total variance, the
cancellation-free call-tail quadrature) and from in-test central differences. Central differences of
``price_generalized`` itself check that the analytic Greeks are the derivatives of the price
(consistency, paired with the oracle value checks).

Sources: contract §0.3 M3, §0.5, §6.1, §6.4 (GV-ME-01 … GV-ME-04, parity lattice, homogeneity,
performance, Theorems 14-15 signs); SPEC_MERTON_1973 §3.5, §6.1; catalog ME.C03, ME.C04; ERRATA
ME-10 (homogeneity), ME-13 (tail tolerance c = 64), ME-23 (T_eff = variance of ln(S/P); Greeks in
DF, T_eff), M7 (Eq. 38/40 reduction verified correct).
"""
from __future__ import annotations

import math
import time
import warnings

import numpy as np
import pytest

from dlab.core.curves import DiscountCurve, DividendSchedule, VarianceSpec
from dlab.models import black_scholes as bsmod
from dlab.models.black_scholes import price_generalized
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

EPS = float(np.finfo(float).eps)
G = O.GOLDENS["GV-ME-01-03b"].values
G4 = O.GOLDENS["GV-ME-04"].values

# GV-ME-02 market: log-linear curve pillars, piecewise sigma, tau 1.5, S 100, K 105, q 1.5 %
TIMES, DFS = (0.5, 1.0, 2.0), (0.98, 0.955, 0.90)
KNOTS, SIGMAS = (0.5, 1.0, 2.0), (0.25, 0.20, 0.22)
TAU, S0, K0, QY = 1.5, 100.0, 105.0, 0.015
CARRY = math.exp(-QY * TAU)


def _curve() -> DiscountCurve:
    return DiscountCurve.from_discount_factors(TIMES, DFS)


def _vspec() -> VarianceSpec:
    return VarianceSpec.piecewise(KNOTS, SIGMAS)


def _oracle_df_teff() -> tuple[float, float]:
    return O.curve_df_loglinear(TAU, TIMES, DFS), O.piecewise_total_variance(TAU, KNOTS, SIGMAS)


# --------------------------------------------------------------------------------------------- #
# GV-ME-01 / Eq. 38 <-> Eq. 21 reduction
# --------------------------------------------------------------------------------------------- #
@pytest.mark.replication
def test_gv_me_01_hull_golden_phi_and_erfc_forms():
    """Exact replication: S = K = 100, tau 1, r 5 %, sigma 20 % as DF = e^{-.05}, T_eff = .04."""
    DF, Teff = math.exp(-0.05), 0.04
    res = price_generalized(100.0, 100.0, DF, Teff)
    assert isinstance(res.price, float)
    tol = 1e-12 * 100.0
    assert_close(res.price, O.gen_bsm(100.0, 100.0, DF, Teff), atol=tol, label="Phi form (Eq. 38)")
    assert_close(res.price, O.gen_bsm_erfc(100.0, 100.0, DF, Teff), atol=tol, label="erfc form (Eq. 40)")
    assert_close(res.price, G["gen_bsm_hull"], atol=tol, label="GV-ME-01 constant")
    assert_close(res.price, 10.450583572186, atol=tol, label="Hull textbook value")
    assert res.measure == "Q"
    assert res.model_id == "black_scholes:generalized"


@pytest.mark.replication
@pytest.mark.parametrize("right", ["call", "put"])
def test_eq38_reduces_to_eq21_on_a_grid(right):
    """Eq. 38 with DF = e^{-r tau}, T_eff = sigma^2 tau, carry e^{-q tau} is Eq. 21 (BSM)."""
    S = np.array([50.0, 90.0, 100.0, 110.0, 200.0])[:, None, None]
    tau = np.array([0.05, 0.5, 2.0])[None, :, None]
    sig = np.array([0.1, 0.25, 0.6])[None, None, :]
    K, r, q = 100.0, 0.03, 0.01
    res = price_generalized(S, K, np.exp(-r * tau), sig**2 * tau, right, np.exp(-q * tau))
    ref = O.bs(S, K, tau, r, sig, q, right)
    assert res.price.shape == (5, 3, 3)
    scale = np.maximum(S, K)                    # tolerance 1e-12 max(S, K) per cell
    assert_close(res.price / scale, ref / scale, atol=1e-12, label=f"Eq.38 vs BSM {right}")


# --------------------------------------------------------------------------------------------- #
# GV-ME-02: curve + piecewise variance
# --------------------------------------------------------------------------------------------- #
@pytest.mark.replication
@pytest.mark.parametrize("objects", [True, False], ids=["curve_objects", "numbers"])
def test_gv_me_02_curve_and_piecewise_variance(objects):
    DF_o, Teff_o = _oracle_df_teff()
    assert_close(DF_o, G["curve_DF_1_5"], rtol=1e-15, label="oracle DF")
    assert_close(Teff_o, G["T_eff_1_5"], rtol=1e-15, label="oracle T_eff")
    df_in, tv_in = (_curve(), _vspec()) if objects else (DF_o, Teff_o)
    call = price_generalized(S0, K0, df_in, tv_in, "call", CARRY, tau=TAU)
    put = price_generalized(S0, K0, df_in, tv_in, "put", CARRY, tau=TAU)
    tol = 1e-12 * S0
    assert_close(call.price, O.gen_bsm(S0, K0, DF_o, Teff_o, CARRY, "call"), atol=tol, label="call")
    assert_close(put.price, O.gen_bsm(S0, K0, DF_o, Teff_o, CARRY, "put"), atol=tol, label="put")
    assert_close(call.price, G["curve_call"], atol=tol, label="call constant")
    assert_close(put.price, G["curve_put"], atol=tol, label="put constant")
    assert_close(call.price - put.price, S0 * CARRY - K0 * DF_o, atol=tol, label="parity")
    # = flat-equivalent BSM (r* = -ln DF / tau, sigma* = sqrt(T_eff / tau), q* = -ln c / tau)
    r_eq, s_eq = -math.log(DF_o) / TAU, math.sqrt(Teff_o / TAU)
    assert_close(call.price, O.bs(S0, K0, TAU, r_eq, s_eq, QY, "call"), atol=tol, label="flat eq")
    d = call.diagnostics
    assert_close(d["DF"], DF_o, rtol=1e-14, label="diag DF")
    assert_close(d["T_eff"], Teff_o, rtol=1e-14, label="diag T_eff")
    assert_close(d["carry"], CARRY, rtol=1e-15, label="diag carry")
    assert_close(d["tau"], TAU, rtol=1e-15, label="diag tau")
    assert_close(d["r_eq"], r_eq, rtol=1e-14, label="diag r_eq")
    assert_close(d["sigma_eq"], s_eq, rtol=1e-14, label="diag sigma_eq")
    assert_close(d["q_eq"], QY, rtol=1e-12, label="diag q_eq")


def test_curve_or_variance_spec_needs_tau():
    with pytest.raises(ValueError, match="tau"):
        price_generalized(S0, K0, _curve(), 0.07545)
    with pytest.raises(ValueError, match="tau"):
        price_generalized(S0, K0, 0.93, _vspec())


def test_flat_variance_spec_array_sigma_broadcasts():
    spec = VarianceSpec.flat(np.array([0.1, 0.2, 0.3]))
    res = price_generalized(S0, K0, DiscountCurve.flat(0.04), spec, "call", 1.0, tau=0.75)
    ref = O.bs(S0, K0, 0.75, 0.04, np.array([0.1, 0.2, 0.3]), 0.0, "call")
    assert res.price.shape == (3,)
    assert_close(res.price, ref, atol=1e-12 * K0, label="flat spec array sigma")


# --------------------------------------------------------------------------------------------- #
# GV-ME-03: Greeks
# --------------------------------------------------------------------------------------------- #
def _greeks(right, *, tau=TAU):
    DF, Teff = _oracle_df_teff()
    return price_generalized(S0, K0, DF, Teff, right, CARRY, True, tau=tau)


def test_gv_me_03_greeks_vs_oracle():
    DF, Teff = _oracle_df_teff()
    c = _greeks("call").greeks
    p = _greeks("put").greeks
    oc = O.gen_bsm_greeks(S0, K0, DF, Teff, CARRY, "call", tau=TAU)
    op = O.gen_bsm_greeks(S0, K0, DF, Teff, CARRY, "put", tau=TAU)
    gk = G["greeks"]
    for name in ("dV_dDF", "dV_dTeff", "dV_dcarry"):
        assert_close(c.extras[name], oc[name], rtol=1e-10, label=f"call {name}")
        assert_close(p.extras[name], op[name], rtol=1e-10, label=f"put {name}")
    assert_close(c.extras["dV_dDF"], gk["dV_dDF"], rtol=1e-10, label="dC/dDF constant")
    assert_close(c.extras["dV_dTeff"], gk["dV_dTeff"], rtol=1e-10, label="dC/dT_eff constant")
    assert_close(c.extras["dV_dcarry"], gk["dV_dcarry"], rtol=1e-10, label="dC/dcarry constant")
    assert_close(p.extras["dV_dDF"], gk["dP_dDF"], rtol=1e-10, label="dP/dDF constant")
    for name in ("vega", "rho", "theta", "delta", "gamma"):
        assert_close(getattr(c, name), oc[name], rtol=1e-10, label=f"call {name}")
        assert_close(getattr(c, name), gk[name], rtol=1e-10, label=f"call {name} constant")
        assert_close(getattr(p, name), op[name], rtol=1e-10, label=f"put {name}")
    # epsilon (r fixed) = -tau c dV/dcarry
    assert_close(c.epsilon, -TAU * CARRY * oc["dV_dcarry"], rtol=1e-10, label="call epsilon")
    assert_close(p.epsilon, -TAU * CARRY * op["dV_dcarry"], rtol=1e-10, label="put epsilon")
    assert "rho_b" not in c.extras
    assert c.vega_kind == "sigma"


@pytest.mark.parametrize("right", ["call", "put"])
def test_gv_me_03_greeks_vs_central_differences(right):
    """Per-Greek steps (contract §6.4): first derivatives central h = 1e-6; gamma second
    difference with h_S = 1e-4 S (h = 1e-6 is round-off dominated)."""
    DF, Teff = _oracle_df_teff()
    g = price_generalized(S0, K0, DF, Teff, right, CARRY, True, tau=TAU).greeks

    def px(S=S0, DF=DF, Teff=Teff, c=CARRY, tau=TAU):
        return price_generalized(S, K0, DF, Teff, right, c, tau=tau).price

    h = 1e-6
    fd = {
        "dV_dDF": (px(DF=DF + h) - px(DF=DF - h)) / (2 * h),
        "dV_dTeff": (px(Teff=Teff + h) - px(Teff=Teff - h)) / (2 * h),
        "dV_dcarry": (px(c=CARRY + h) - px(c=CARRY - h)) / (2 * h),
        "delta": (px(S=S0 + h) - px(S=S0 - h)) / (2 * h),
    }
    for name in ("dV_dDF", "dV_dTeff", "dV_dcarry"):
        assert_close(g.extras[name], fd[name], rtol=1e-7, label=f"FD {name}")
    assert_close(g.delta, fd["delta"], rtol=1e-7, label="FD delta")
    hS = 1e-4 * S0
    gam = (px(S=S0 + hS) - 2 * px() + px(S=S0 - hS)) / hS**2
    assert_close(g.gamma, gam, rtol=1e-7, label="FD gamma")
    # flat-equivalent parameters: r* = -ln DF/tau, sigma* = sqrt(T_eff/tau), q* = -ln c/tau
    r_eq, s_eq, q_eq = -math.log(DF) / TAU, math.sqrt(Teff / TAU), -math.log(CARRY) / TAU

    def flat(r=r_eq, s=s_eq, q=q_eq, tau=TAU):
        return px(DF=math.exp(-r * tau), Teff=s * s * tau, c=math.exp(-q * tau), tau=tau)

    assert_close(g.vega, (flat(s=s_eq + h) - flat(s=s_eq - h)) / (2 * h), rtol=1e-7, label="FD vega")
    assert_close(g.rho, (flat(r=r_eq + h) - flat(r=r_eq - h)) / (2 * h), rtol=1e-7, label="FD rho")
    assert_close(g.epsilon, (flat(q=q_eq + h) - flat(q=q_eq - h)) / (2 * h), rtol=1e-7,
                 label="FD epsilon")
    # theta = dV/dt = -dV/dtau at fixed r*, sigma*, q* (constant-zero-rate roll)
    assert_close(g.theta, -(flat(tau=TAU + h) - flat(tau=TAU - h)) / (2 * h), rtol=1e-7,
                 label="FD theta")


def test_theta_convention_is_labelled_and_units_are_documented():
    res = _greeks("call")
    assert res.diagnostics["theta_convention"] == "flat_equivalent_constant_zero_rate_roll"
    units = res.diagnostics["sensitivity_units"]
    for name in ("dV_dDF", "dV_dTeff", "dV_dcarry"):
        assert name in units and "per 1.00" in units[name]
    assert "variance" in units["dV_dTeff"]


def test_without_tau_clock_greeks_are_none():
    DF, Teff = _oracle_df_teff()
    res = price_generalized(S0, K0, DF, Teff, "call", CARRY, True)
    g = res.greeks
    assert g.vega is None and g.theta is None and g.rho is None and g.epsilon is None
    o = O.gen_bsm_greeks(S0, K0, DF, Teff, CARRY, "call")
    for name in ("delta", "gamma"):
        assert_close(getattr(g, name), o[name], rtol=1e-10, label=name)
    for name in ("dV_dDF", "dV_dTeff", "dV_dcarry"):
        assert_close(g.extras[name], o[name], rtol=1e-10, label=name)
    assert res.diagnostics["tau"] is None
    assert "theta_convention" not in res.diagnostics
    # the price itself does not depend on the clock
    assert_close(res.price, price_generalized(S0, K0, DF, Teff, "call", CARRY, tau=TAU).price,
                 rtol=1e-14, label="price independent of tau")


def test_greeks_are_opt_in():
    assert price_generalized(S0, K0, 0.95, 0.04).greeks is None


# --------------------------------------------------------------------------------------------- #
# T_eff = 0 limits (contract §6.1)
# --------------------------------------------------------------------------------------------- #
def test_teff_zero_call_limit_no_nan_no_warning():
    DF, _ = _oracle_df_teff()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = price_generalized(S0, K0, DF, 0.0, "call", CARRY, True, tau=TAU)
    assert_close(res.price, G["T_eff0_call"], rtol=1e-12, label="T_eff = 0 call")
    assert_close(res.price, S0 * CARRY - K0 * DF, rtol=1e-12, label="S c - K DF")
    g = res.greeks
    for name in ("delta", "gamma", "vega", "theta", "rho", "epsilon"):
        assert np.isfinite(getattr(g, name)), name
    for v in g.extras.values():
        assert np.isfinite(v)


@pytest.mark.parametrize("case", ["x_gt_1", "x_lt_1", "x_eq_1", "x_eq_1_df_half"])
@pytest.mark.parametrize("right", ["call", "put"])
def test_teff_zero_extras(case, right):
    S, K, DF, c = {"x_gt_1": (110.0, 100.0, 0.95, 1.0), "x_lt_1": (90.0, 100.0, 0.95, 1.0),
                   "x_eq_1": (100.0, 100.0, 1.0, 1.0),
                   "x_eq_1_df_half": (50.0, 100.0, 0.5, 1.0)}[case]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = price_generalized(S, K, DF, 0.0, right, c, True, tau=2.0)
    ex = res.greeks.extras
    w = 1.0 if right == "call" else -1.0
    ind = {"x_gt_1": 1.0 if w > 0 else 0.0, "x_lt_1": 0.0 if w > 0 else 1.0}.get(case, 0.5)
    exp_df, exp_c = -w * K * ind, w * S * ind
    for name, exp in (("dV_dDF", exp_df), ("dV_dcarry", exp_c)):
        if exp == 0.0:
            assert_close(ex[name], 0.0, atol=1e-300, label=name)
        else:
            assert_close(ex[name], exp, rtol=1e-15, label=name)
    warns = res.diagnostics.get("warnings", [])
    if case.startswith("x_eq_1"):
        assert np.isnan(ex["dV_dTeff"])
        assert any("dV_dTeff" in m for m in warns)
        assert_close(res.price, 0.0, atol=1e-13 * S, label="kink price")
    else:
        assert_close(ex["dV_dTeff"], 0.0, atol=1e-300, label="dV_dTeff off the kink")
        assert not any("dV_dTeff" in m for m in warns)
        assert_close(res.price, max(w * (S * c - K * DF), 0.0), atol=1e-300, rtol=1e-15,
                     label="forward intrinsic")


def test_teff_zero_array_mixed_cells_no_runtime_warning():
    S = np.array([90.0, 100.0, 110.0, 0.0, np.nan])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = price_generalized(S, 100.0, 1.0, np.array([0.0, 0.0, 0.0, 0.0, 0.0]), "call", 1.0,
                                True, tau=1.0)
    ex = res.greeks.extras
    assert_close(ex["dV_dTeff"][[0, 2, 3]], 0.0, atol=1e-300, label="off kink")
    assert np.isnan(ex["dV_dTeff"][1]) and np.isnan(ex["dV_dTeff"][4])
    assert_close(ex["dV_dDF"][:4], [0.0, -50.0, -100.0, 0.0], atol=1e-300, rtol=1e-15, label="dDF")


# --------------------------------------------------------------------------------------------- #
# identities: parity lattice, homogeneity (ME-10), S = 0
# --------------------------------------------------------------------------------------------- #
@pytest.mark.invariant
def test_put_call_parity_lattice():
    K = 100.0
    m = np.array([0.5, 0.9, 1.0, 1.1, 2.0])[:, None, None, None]
    DF = np.array([0.5, 0.95, 1.0, 1.03])[None, :, None, None]
    Teff = np.array([0.0, 1e-6, 0.04, 1.0])[None, None, :, None]
    c = np.array([0.9, 1.0, 1.02])[None, None, None, :]
    S = m * K
    C = price_generalized(S, K, DF, Teff, "call", c).price
    P = price_generalized(S, K, DF, Teff, "put", c).price
    assert C.shape == (5, 4, 4, 3)
    scale = np.maximum(S, K)                    # tolerance 1e-12 max(S, K) per cell
    assert_close((C - P) / scale, (S * c - K * DF) / scale, atol=1e-12, label="parity lattice")


@pytest.mark.invariant
@pytest.mark.parametrize("k", [0.01, 7.0, 1e3])
@pytest.mark.parametrize("right", ["call", "put"])
def test_homogeneity(k, right):
    S = np.array([40.0, 95.0, 100.0, 130.0, 400.0])
    base = price_generalized(S, 100.0, 0.93, 0.06, right, 0.98).price
    scaled = price_generalized(k * S, k * 100.0, 0.93, 0.06, right, 0.98).price
    assert_close(scaled, k * base, rtol=1e-12, label=f"homogeneity k={k}")


def test_zero_spot_limits():
    res = price_generalized(0.0, 100.0, 0.9, 0.04, np.array(["call", "put"]), 0.97)
    assert_close(res.price, [0.0, 90.0], atol=1e-300, rtol=1e-15, label="S = 0")


# --------------------------------------------------------------------------------------------- #
# GV-ME-03b escrowed link, GV-ME-04 tails (ME-13), Theorems 14-15
# --------------------------------------------------------------------------------------------- #
@pytest.mark.replication
def test_gv_me_03b_escrowed_dividend_link():
    """Approximate replication (4 dp): escrowed spot via DividendSchedule (D 3 at .99, r 5 %)."""
    sched = DividendSchedule([0.99], [3.0])
    carry = sched.escrowed_spot(150.0, 1.0, 0.05) / 150.0
    res = price_generalized(150.0, 100.0, math.exp(-0.05), 0.09, "call", carry)
    assert_close(res.price, 53.1665, atol=1e-4, label="GV-ME-03b printed")
    pv = 3.0 * math.exp(-0.05 * 0.99)
    ref = O.gen_bsm(150.0, 100.0, math.exp(-0.05), 0.09, (150.0 - pv) / 150.0)
    assert_close(res.price, ref, rtol=1e-10, label="oracle")
    assert_close(res.price, G["escrow_link"], rtol=1e-10, label="constant")


@pytest.mark.parametrize("key", [k for k in G4 if isinstance(k, tuple)])
def test_gv_me_04_tails_against_cancellation_free_reference(key):
    """ERRATA ME-13: relative error <= 64 eps max(1, |d1| / (sigma sqrt tau))."""
    S, K, tau, r, sig = key
    v = sig * math.sqrt(tau)
    res = price_generalized(S, K, math.exp(-r * tau), v * v, tau=tau)
    ref = O.call_tail_reference(S, K, tau, r, sig)
    assert_close(ref, G4[key], rtol=1e-12, label="oracle tail reference vs constant")
    d1 = (math.log(S / K) + r * tau) / v + 0.5 * v
    assert_close(res.price, ref, rtol=64 * EPS * max(1.0, abs(d1) / v), label=f"tail {key}")


@pytest.mark.invariant
def test_theorems_14_15_signs():
    """Call non-increasing in DF (Theorem 14 in P form); vega (dV/dT_eff) >= 0 (Theorem 15)."""
    S = np.array([60.0, 100.0, 140.0])[:, None]
    DF = np.linspace(0.5, 1.05, 23)[None, :]
    res = price_generalized(S, 100.0, DF, 0.05, "call", 0.99, True)
    assert np.all(res.greeks.extras["dV_dDF"] <= 0.0)
    assert np.all(np.diff(res.price, axis=1) <= 0.0)
    Teff = np.linspace(0.0, 2.0, 41)[None, :]
    for right in ("call", "put"):
        r2 = price_generalized(S, 100.0, 0.95, Teff, right, 0.99, True)
        assert np.all(r2.greeks.extras["dV_dTeff"][:, 1:] >= 0.0)
        assert np.all(np.diff(r2.price, axis=1) >= -1e-14 * 100.0)


# --------------------------------------------------------------------------------------------- #
# performance (ME.C03, SPEC_MERTON §6.1): 1e4 rows, greeks=False
# --------------------------------------------------------------------------------------------- #
@pytest.mark.performance
def test_performance_1e4_rows():
    rng = np.random.default_rng(20261124)
    n = 10_000
    S = rng.uniform(50, 150, n)
    K = rng.uniform(50, 150, n)
    DF = rng.uniform(0.8, 1.0, n)
    Teff = rng.uniform(0.0, 0.3, n)
    c = rng.uniform(0.9, 1.0, n)
    price_generalized(S, K, DF, Teff, "call", c)
    best = math.inf
    for _ in range(5):
        t0 = time.perf_counter()
        price_generalized(S, K, DF, Teff, "call", c)
        best = min(best, time.perf_counter() - t0)
    assert best < 0.050, f"price_generalized on 1e4 rows took {best * 1e3:.2f} ms (bound 50 ms)"


# --------------------------------------------------------------------------------------------- #
# input policy, R1, D-inf, labels
# --------------------------------------------------------------------------------------------- #
def test_r1_shapes():
    assert isinstance(price_generalized(100.0, 100.0, 0.95, 0.04).price, float)
    one = price_generalized(np.array([100.0]), 100.0, 0.95, 0.04, greeks=True, tau=1.0)
    assert isinstance(one.price, np.ndarray) and one.price.shape == (1,)
    assert one.greeks.delta.shape == (1,) and one.greeks.extras["dV_dDF"].shape == (1,)
    assert one.diagnostics["DF"].shape == (1,)
    sc = price_generalized(100.0, 100.0, 0.95, 0.04, greeks=True, tau=1.0)
    assert isinstance(sc.greeks.extras["dV_dTeff"], float)
    assert isinstance(sc.diagnostics["sigma_eq"], float)
    grid = price_generalized(np.array([90.0, 110.0])[:, None], np.array([95.0, 100.0, 105.0]),
                             0.95, 0.04, greeks=True)
    assert grid.price.shape == (2, 3)
    assert grid.greeks.extras["dV_dcarry"].shape == (2, 3)


def test_nan_propagates_cell_by_cell():
    res = price_generalized(np.array([100.0, np.nan, 100.0]), 100.0,
                            np.array([0.95, 0.95, np.nan]), 0.04, greeks=True, tau=1.0)
    assert np.isfinite(res.price[0]) and np.isnan(res.price[1]) and np.isnan(res.price[2])
    assert np.isnan(res.greeks.extras["dV_dDF"][1]) and np.isnan(res.greeks.delta[2])


@pytest.mark.parametrize("kw, name", [
    (dict(discount_factor=0.0), "discount_factor"), (dict(discount_factor=-0.5), "discount_factor"),
    (dict(total_variance=-1e-9), "total_variance"), (dict(carry_factor=0.0), "carry_factor"),
    (dict(carry_factor=-1.0), "carry_factor"), (dict(tau=0.0), "tau"), (dict(tau=-1.0), "tau"),
    (dict(tau=np.array([1.0, 2.0])), "tau"), (dict(tau=1e-13), "tau"),
    (dict(discount_factor=math.inf), "discount_factor"), (dict(total_variance=math.inf), "total_variance"),
    (dict(carry_factor=-math.inf), "carry_factor"), (dict(tau=math.inf), "tau"),
    (dict(S=math.inf), "S"), (dict(K=0.0), "K"), (dict(S=-1.0), "S"),
])
def test_invalid_inputs_raise_naming_the_argument(kw, name):
    args = dict(S=100.0, K=100.0, discount_factor=0.95, total_variance=0.04, carry_factor=1.0,
                tau=None)
    args.update(kw)
    tau = args.pop("tau")
    with pytest.raises(ValueError, match=name):
        price_generalized(args["S"], args["K"], args["discount_factor"], args["total_variance"],
                          "call", args["carry_factor"], tau=tau)


def test_flag_and_right_validation():
    with pytest.raises(ValueError, match="greeks"):
        price_generalized(100.0, 100.0, 0.95, 0.04, greeks="yes")
    with pytest.raises(ValueError, match="right"):
        price_generalized(100.0, 100.0, 0.95, 0.04, "straddle")


def test_exported_and_signature_frozen():
    import inspect

    assert "price_generalized" in bsmod.__all__
    params = list(inspect.signature(price_generalized).parameters.values())
    assert [p.name for p in params] == ["S", "K", "discount_factor", "total_variance", "right",
                                        "carry_factor", "greeks", "tau"]
    assert params[-1].kind is inspect.Parameter.KEYWORD_ONLY
    assert params[4].default == "call" and params[6].default is False and params[7].default is None
