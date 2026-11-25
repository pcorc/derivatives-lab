"""Deterministic tests for ``dlab.attribution.variance`` (Phase 3 interface contract §8; catalog GP.C11).

- gamma_theta at the GP-03 point: every printed golden (contract §8), the identity gamma_pnl +
  theta_pnl = gamma_theta_net + carry (rel 1e-12; it holds when Θ satisfies the BS PDE), zero carry
  at r = q = 0, and the SPEC cross-check against ``taylor_terms(level="A")``;
- the GV.C07 one-period hedged explain: hedged_pnl − (gamma_pnl + theta_pnl − carry) is third order
  under diffusive scaling (slope 3 ± 0.15; contract measured 2.959–3.039);
- ``hedged_pnl_ledger`` against an independent in-test loop (oracle delta / gamma) on small path sets,
  plus its input policy (P measure only, T >= last path time, discount, flags, labels).

All Greeks and values fed to the code come from ``dlab.tests._p3_oracle``; MC tests are in
test_variance_mc.py.

Sources: Phase 3 interface contract §8; SPEC_GREEK_PNL_ATTRIBUTION §3.5, §3.8, §6 A8;
SPEC_GREEKS_DISTRIBUTIONS §3.4, §3.5.1; ERRATA GP-03, GV-14.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.attribution import taylor as T
from dlab.attribution import variance as V
from dlab.core.result import GreekVector, validate_measure
from dlab.data.synthetic import GBMPaths, gbm_paths
from dlab.tests import _p3_oracle as O
from dlab.tests._helpers import assert_close, independent_seeds, loglog_slope

GP03 = dict(S=100.0, K=95.0, tau=0.5, r=0.05, q=0.02, sigma=0.25)
DS, DT = 1.7, 1 / 365


def gt_inputs(S, K, tau, r, q, sigma, right="call"):
    d = O.greeks(S, K, tau, r, sigma, q, right)
    return dict(gamma=d["gamma"], theta=d["theta"], delta=d["delta"], value=d["value"], S0=S, sigma0=sigma,
                r=r, q=q), d


# --------------------------------------------------------------------------------------------- #
# gamma_theta
# --------------------------------------------------------------------------------------------- #
def test_gp03_oracle_inputs_match_the_contract():
    _, d = gt_inputs(**GP03)
    assert_close([d["value"], d["delta"], d["gamma"], d["theta"]],
                 [10.392429683992, 0.671710306722, 0.020068367113, -7.766874158757], rtol=1e-11)


def test_gp03_goldens_and_identity():
    kw, d = gt_inputs(**GP03)
    gt = V.gamma_theta(**kw, dS=DS, dt=DT)
    half_gs2 = 0.5 * d["gamma"] * 100.0**2
    assert_close(gt.gamma_pnl, 0.028998790478, rtol=1e-10)
    assert_close(gt.theta_pnl, -0.021279107284, rtol=1e-10)
    assert_close(half_gs2 * gt.realized_sq_return, 0.028998790478, rtol=1e-10)   # realized leg
    assert_close(half_gs2 * gt.implied_var, 0.017181821158, rtol=1e-10)          # implied leg
    assert_close(gt.carry, -0.004097286126, rtol=1e-10)
    assert_close(gt.gamma_pnl + gt.theta_pnl, 0.007719683194, rtol=1e-10)
    assert_close(gt.gamma_theta_net + gt.carry, 0.007719683194, rtol=1e-10)
    assert_close(gt.realized_sq_return, (DS / 100.0) ** 2, rtol=1e-15)
    assert_close(gt.implied_var, 0.25**2 * DT, rtol=1e-15)
    lhs, rhs = gt.gamma_pnl + gt.theta_pnl, gt.gamma_theta_net + gt.carry
    rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs))
    print(f"GP-03 identity relative gap {rel:.3e} (contract measured 1.24e-15)")
    assert rel <= 1e-12
    assert gt.hedged_pnl is None
    for name in ("realized_sq_return", "implied_var", "gamma_pnl", "theta_pnl", "gamma_theta_net", "carry"):
        assert isinstance(getattr(gt, name), float), name


def test_zero_rates_zero_carry():
    kw, _ = gt_inputs(100.0, 100.0, 0.25, 0.0, 0.0, 0.2)
    gt = V.gamma_theta(**kw, dS=-2.3, dt=2 / 365, N=50.0)
    assert abs(gt.carry) <= 1e-15
    lhs, rhs = gt.gamma_pnl + gt.theta_pnl, gt.gamma_theta_net + gt.carry
    assert abs(lhs - rhs) <= 1e-12 * max(abs(lhs), abs(rhs))


def test_cross_check_with_taylor_level_a():
    """SPEC §6 A8: gamma + theta from A4 equal the γ–θ formula's gamma and theta P&L."""
    kw, d = gt_inputs(**GP03)
    gt = V.gamma_theta(**kw, dS=DS, dt=DT, N=-30.0)
    g = GreekVector(d["delta"], d["gamma"], d["vega"], d["theta"], d["rho"])
    tt = T.taylor_terms(g, dS=DS, dsigma=0.0, dt=DT, N=-30.0, level="A")
    assert_close(gt.gamma_pnl, tt.components["gamma"], rtol=1e-14)
    assert_close(gt.theta_pnl, tt.components["theta"], rtol=1e-14)


def test_formulas_typed():
    kw, d = gt_inputs(**GP03)
    N = 7.0
    gt = V.gamma_theta(**kw, dS=DS, dt=DT, N=N)
    b = GP03["r"] - GP03["q"]
    assert_close(gt.gamma_pnl, N * 0.5 * d["gamma"] * DS**2, rtol=1e-14)
    assert_close(gt.theta_pnl, N * d["theta"] * DT, rtol=1e-14)
    assert_close(gt.gamma_theta_net, N * 0.5 * d["gamma"] * 1e4 * ((DS / 100) ** 2 - 0.25**2 * DT), rtol=1e-13)
    assert_close(gt.carry, N * (GP03["r"] * d["value"] - b * 100.0 * d["delta"]) * DT, rtol=1e-13)


def test_hedged_pnl_formula():
    kw, d = gt_inputs(**GP03)
    V1 = O.price(100.0 + DS, 95.0, 0.5 - DT, 0.05, 0.25, 0.02)
    N = 3.0
    gt = V.gamma_theta(**kw, dS=DS, dt=DT, N=N, value1=V1)
    V0, D0 = d["value"], d["delta"]
    expect = (N * ((V1 - V0) - D0 * DS) - N * (V0 - D0 * 100.0) * math.expm1(0.05 * DT)
              - N * D0 * 100.0 * math.expm1(0.02 * DT))
    assert_close(gt.hedged_pnl, expect, rtol=1e-12)


HEDGED_POINTS = [dict(S=100.0, K=100.0, tau=0.25, r=0.05, q=0.02, sigma=0.2),
                 dict(S=100.0, K=95.0, tau=0.5, r=0.05, q=0.02, sigma=0.3),
                 dict(S=100.0, K=105.0, tau=0.25, r=0.0, q=0.0, sigma=0.2)]


@pytest.mark.parametrize("pt", HEDGED_POINTS)
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_hedged_explain_third_order(pt, sign):
    kw, d = gt_inputs(**pt)
    h = np.array([0.5, 0.25, 0.125, 0.0625])
    res = []
    for x in h:
        dS = sign * 2.0 * x
        dt = (dS / pt["S"]) ** 2 / pt["sigma"] ** 2
        V1 = O.price(pt["S"] + dS, pt["K"], pt["tau"] - dt, pt["r"], pt["sigma"], pt["q"])
        gt = V.gamma_theta(**kw, dS=dS, dt=dt, value1=V1)
        res.append(gt.hedged_pnl - (gt.gamma_pnl + gt.theta_pnl - gt.carry))
    slope = loglog_slope(h, res)
    print(f"hedged explain {pt['K']}/{pt['sigma']} sign {sign:+.0f}: slope {slope:.3f} (measured 2.959-3.039)")
    assert 2.85 <= slope <= 3.15


def test_label_measure_units():
    kw, _ = gt_inputs(**GP03)
    gt = V.gamma_theta(**kw, dS=DS, dt=DT, measure="Q-model:merton")
    assert gt.measure == "Q-model:merton" and validate_measure(gt.measure)
    assert gt.label == ("option-only decomposition (GP-03); for a self-financed delta-hedged book the carry "
                        "term is offset exactly by hedge financing (cash at r, short stock pays q)")
    for name in ("realized_sq_return", "implied_var", "gamma_pnl", "theta_pnl", "gamma_theta_net", "carry",
                 "hedged_pnl"):
        assert gt.units[name]
    assert "dimensionless" in gt.units["realized_sq_return"]
    assert gt.units["carry"].startswith("currency")
    with pytest.raises(ValueError, match="measure"):
        V.gamma_theta(**kw, dS=DS, dt=DT, measure="q")


def test_gamma_theta_shapes_r1():
    S = np.array([90.0, 100.0, 110.0])
    kw, d = gt_inputs(S, 100.0, 0.5, 0.05, 0.02, 0.2)
    gt = V.gamma_theta(**kw, dS=np.array([1.0, -1.0, 0.5]), dt=DT, N=np.array([1.0, 2.0, -3.0]))
    for name in ("realized_sq_return", "implied_var", "gamma_pnl", "theta_pnl", "gamma_theta_net", "carry"):
        assert getattr(gt, name).shape == (3,), name
    one = V.gamma_theta(**dict(gt_inputs(**GP03)[0], gamma=np.array([0.02])), dS=DS, dt=DT)
    assert one.gamma_pnl.shape == (1,) and one.carry.shape == (1,)


def test_gamma_theta_input_policy():
    kw, _ = gt_inputs(**GP03)
    with pytest.raises(ValueError, match="S0"):
        V.gamma_theta(**dict(kw, S0=0.0), dS=DS, dt=DT)
    with pytest.raises(ValueError, match="sigma0"):
        V.gamma_theta(**dict(kw, sigma0=-0.1), dS=DS, dt=DT)
    with pytest.raises(ValueError, match="dt"):
        V.gamma_theta(**kw, dS=DS, dt=-DT)
    with pytest.raises(ValueError, match="dS"):
        V.gamma_theta(**kw, dS=np.inf, dt=DT)
    with pytest.raises(ValueError, match="r"):
        V.gamma_theta(**dict(kw, r=np.inf), dS=DS, dt=DT)
    with pytest.raises(ValueError, match="gamma"):
        V.gamma_theta(**dict(kw, gamma=None), dS=DS, dt=DT)
    nan = V.gamma_theta(**dict(kw, gamma=np.nan), dS=DS, dt=DT)
    assert math.isnan(nan.gamma_pnl) and math.isnan(nan.gamma_theta_net)
    assert math.isfinite(nan.theta_pnl) and math.isfinite(nan.carry)


# --------------------------------------------------------------------------------------------- #
# hedged_pnl_ledger vs an independent loop (oracle Greeks)
# --------------------------------------------------------------------------------------------- #
def reference_ledger(S, times, K, T, r, q, sig, right, N, c):
    """Contract §8 ledger and accumulator, written as a plain per-path loop on oracle Greeks (with the
    Phase 5 step-end dividend credit, review R2-VS-01)."""
    P, n1 = S.shape
    n = n1 - 1
    T_end = times[-1]
    pnl = np.empty(P)
    acc = np.empty(P)
    for p in range(P):
        s = S[p]
        D = [O.delta(s[i], K, T - times[i], r, sig, q, right) for i in range(n)]
        G = [O.gamma(s[i], K, T - times[i], r, sig, q, right) for i in range(n)]
        cash = (-N * O.price(s[0], K, T - times[0], r, sig, q, right) + N * D[0] * s[0]
                - c * abs(N) * abs(D[0]) * s[0])
        a = 0.0
        for i in range(n):
            dti = times[i + 1] - times[i]
            # dividend owed on the short hedge, paid in kind and bought back at s[i + 1]
            # (Phase 5 review R2-VS-01; previously the step-start s[i])
            cash = cash * math.exp(r * dti) - N * D[i] * s[i + 1] * (math.exp(q * dti) - 1.0)
            if i + 1 < n:
                cash += N * (D[i + 1] - D[i]) * s[i + 1] - c * abs(N) * abs(D[i + 1] - D[i]) * s[i + 1]
            a += (math.exp(r * (T_end - times[i + 1])) * 0.5 * N * G[i] * s[i] ** 2
                  * (((s[i + 1] - s[i]) / s[i]) ** 2 - sig**2 * dti))
        tau_end = T - T_end
        VT = max((s[n] - K) if right == "call" else (K - s[n]), 0.0) if abs(tau_end) <= 1e-12 \
            else O.price(s[n], K, tau_end, r, sig, q, right)
        pnl[p] = N * VT - N * D[n - 1] * s[n] + cash - c * abs(N) * abs(D[n - 1]) * s[n]
        acc[p] = a
    return pnl, acc


@pytest.mark.parametrize("right,T_opt,N,c", [("call", 0.25, 1.0, 0.0), ("put", 0.25, -3.0, 0.001),
                                             ("call", 0.4, 2.0, 0.0005)])
def test_ledger_matches_independent_loop(right, T_opt, N, c):
    paths = gbm_paths(100.0, 0.08, 0.25, 12, 0.25 / 12, 6, seed=independent_seeds(1)[0])
    res = V.hedged_pnl_ledger(paths, K=100.0, T=T_opt, r=0.05, q=0.02, sigma_implied=0.2, right=right, N=N,
                              cost_rate=c)
    pnl, acc = reference_ledger(np.asarray(paths.paths), np.asarray(paths.times), 100.0, T_opt, 0.05, 0.02,
                                0.2, right, N, c)
    assert_close(res.pnl, pnl, rtol=1e-11, atol=1e-11)
    assert_close(res.accumulator, acc, rtol=1e-11, atol=1e-12)
    assert_close(res.difference, res.pnl - res.accumulator, rtol=1e-15, atol=1e-15)
    assert res.pnl.shape == (6,)
    for key in ("pnl", "accumulator", "difference"):
        arr = getattr(res, key)
        assert_close(res.mean[key], arr.mean(), rtol=1e-14, atol=1e-15)
        assert_close(res.stderr[key], arr.std(ddof=1) / math.sqrt(6), rtol=1e-12)
    assert ("closed_before_expiry" in res.flags) == (T_opt > 0.25)
    assert ("transaction_costs_zero" in res.flags) == (c == 0.0)


def test_ledger_pv_discount():
    paths = gbm_paths(100.0, 0.0, 0.2, 10, 0.05, 5, seed=independent_seeds(2)[1])
    fv = V.hedged_pnl_ledger(paths, K=100.0, T=0.5, r=0.05, q=0.0, sigma_implied=0.2)
    pv = V.hedged_pnl_ledger(paths, K=100.0, T=0.5, r=0.05, q=0.0, sigma_implied=0.2, discount="pv")
    assert fv.discount == "fv" and pv.discount == "pv"
    assert_close(pv.pnl, fv.pnl * math.exp(-0.05 * 0.5), rtol=1e-14, atol=1e-15)
    assert_close(pv.accumulator, fv.accumulator * math.exp(-0.05 * 0.5), rtol=1e-14, atol=1e-15)


# --------------------------------------------------------------------------------------------- #
# review R1-01 / R1-02: a ledger derived differently from the implementation's recurrence, clocks
# that do not start at 0, and "pv" for a ledger closed before expiry
# --------------------------------------------------------------------------------------------- #
def increment_ledger(S, times, K, T, r, q, sig, right, N, c):
    """Independent derivation (not the contract recurrence): the self-financed portfolio
    Π = N V − N D S + cash starts at Π_0 = 0 and, over step i, grows at r plus the increment
        N [V_{i+1} − V_i e^{rΔt} − D_i (S_{i+1} − S_i e^{rΔt}) − D_i S_{i+1} (e^{qΔt} − 1)],
    with V_i, D_i the oracle BS value / delta at (S_i, τ_i = T − t_i) (the dividend owed on the
    short hedge is paid in kind and bought back at S_{i+1}: Phase 5 review R2-VS-01). Every
    increment is carried to t_n at r. Costs c|N||trade|·S are charged at t_0 (|D_0|), at t_i for
    1 ≤ i ≤ n − 1 (|D_i − D_{i−1}|) and at the unwind t_n (|D_{n−1}|), each carried to t_n. V_n is
    the payoff when τ_n = 0, else BS. Only remaining lives τ_i = T − t_i and step lengths enter: the
    clock origin cannot matter."""
    n = S.shape[1] - 1
    tau = T - times
    tn = times[-1]
    V_ = np.empty_like(S)
    D_ = np.empty((S.shape[0], n))
    for i in range(n + 1):
        if i == n and abs(tau[n]) <= 1e-12:
            V_[:, n] = np.maximum(S[:, n] - K, 0.0) if right == "call" else np.maximum(K - S[:, n], 0.0)
        else:
            V_[:, i] = O.price(S[:, i], K, tau[i], r, sig, q, right)
        if i < n:
            D_[:, i] = O.delta(S[:, i], K, tau[i], r, sig, q, right)
    total = np.zeros(S.shape[0])
    for i in range(n):
        dti = times[i + 1] - times[i]
        g = math.exp(r * dti)
        inc = N * (V_[:, i + 1] - V_[:, i] * g - D_[:, i] * (S[:, i + 1] - S[:, i] * g)
                   - D_[:, i] * S[:, i + 1] * math.expm1(q * dti))
        total += math.exp(r * (tn - times[i + 1])) * inc
    trades = [np.abs(D_[:, 0])] + [np.abs(D_[:, i] - D_[:, i - 1]) for i in range(1, n)] + [np.abs(D_[:, n - 1])]
    for j, size in enumerate(trades):
        total -= c * abs(N) * size * S[:, j] * math.exp(r * (tn - times[j]))
    return total


def shifted(paths, origin):
    """The same paths on a clock that starts at ``origin`` (a hedge started mid-life, or a hand-built
    GBMPaths); only the clock moves."""
    return GBMPaths(np.asarray(paths.times) + origin, np.asarray(paths.paths), paths.mu, paths.sigma, paths.dt,
                    paths.measure, dict(paths.diagnostics))


@pytest.mark.parametrize("origin", [0.0, 0.1, -0.05, 0.37, -0.5])
@pytest.mark.parametrize("right,T_rel,N,c", [("call", 0.2, -3.0, 0.0), ("put", 0.35, 2.0, 0.001)])
def test_ledger_matches_increment_form_on_any_clock(origin, right, T_rel, N, c):
    """R1-01: V_0 must be priced at τ_0 = T − t_0 (not at T) on a clock that does not start at 0."""
    base = gbm_paths(100.0, 0.07, 0.3, 20, 0.01, 8, seed=independent_seeds(3)[2])
    paths = shifted(base, origin)
    T_opt = T_rel + origin
    res = V.hedged_pnl_ledger(paths, K=102.0, T=T_opt, r=0.04, q=0.015, sigma_implied=0.25, right=right, N=N,
                              cost_rate=c)
    ref = increment_ledger(np.asarray(paths.paths), np.asarray(paths.times), 102.0, T_opt, 0.04, 0.015, 0.25,
                           right, N, c)
    assert_close(res.pnl, ref, rtol=1e-11, atol=1e-11)
    assert ("closed_before_expiry" in res.flags) == (T_rel > 0.2 + 1e-9)


def test_ledger_time_translation_invariance():
    """R1-01: shifting the clock (and the expiry) by 0.1 leaves pnl, accumulator, difference and the
    pv factor unchanged: only τ = T − t and the step lengths enter."""
    base = gbm_paths(100.0, 0.07, 0.3, 20, 0.01, 8, seed=independent_seeds(4)[3])
    kw = dict(K=102.0, r=0.04, q=0.015, sigma_implied=0.25)
    for discount in ("fv", "pv"):
        a = V.hedged_pnl_ledger(base, T=0.2, discount=discount, **kw)
        b = V.hedged_pnl_ledger(shifted(base, 0.1), T=0.3, discount=discount, **kw)
        assert_close(b.pnl, a.pnl, rtol=1e-12, atol=1e-12)
        assert_close(b.accumulator, a.accumulator, rtol=1e-12, atol=1e-12)
        assert_close(b.difference, a.difference, rtol=1e-12, atol=1e-12)
    a_pv = V.hedged_pnl_ledger(base, T=0.2, discount="pv", **kw)
    b_pv = V.hedged_pnl_ledger(shifted(base, 0.1), T=0.3, discount="pv", **kw)
    assert_close(a_pv.diagnostics["discount_factor"], math.exp(-0.04 * 0.2), rtol=1e-15)
    assert_close(b_pv.diagnostics["discount_factor"], math.exp(-0.04 * 0.2), rtol=1e-14)


@pytest.mark.parametrize("origin", [0.0, 0.25])
def test_ledger_pv_closed_before_expiry(origin):
    """R1-02(b): a ledger closed at t_n < T is a value at t_n; "pv" discounts it to the first path time
    by e^{−r(t_n − t_0)} (not by e^{−rT}, the contract's factor for paths that end at expiry)."""
    paths = shifted(gbm_paths(100.0, 0.03, 0.2, 10, 0.05, 5, seed=independent_seeds(5)[4]), origin)
    kw = dict(K=100.0, T=0.8 + origin, r=0.05, q=0.01, sigma_implied=0.2)
    fv = V.hedged_pnl_ledger(paths, **kw)
    pv = V.hedged_pnl_ledger(paths, **kw, discount="pv")
    assert "closed_before_expiry" in fv.flags and "closed_before_expiry" in pv.flags
    df = math.exp(-0.05 * 0.5)                                  # t_n − t_0 = 10 × 0.05
    assert_close(pv.diagnostics["discount_factor"], df, rtol=1e-14)
    assert_close(pv.pnl, fv.pnl * df, rtol=1e-14, atol=1e-15)
    assert_close(pv.accumulator, fv.accumulator * df, rtol=1e-14, atol=1e-15)
    assert abs(pv.diagnostics["discount_factor"] - math.exp(-0.05 * 0.8)) > 1e-3   # not e^{−rT}
    ref = increment_ledger(np.asarray(paths.paths), np.asarray(paths.times), 100.0, 0.8 + origin, 0.05, 0.01,
                           0.2, "call", 1.0, 0.0)
    assert_close(pv.pnl, ref * df, rtol=1e-11, atol=1e-11)


def test_ledger_zero_paths_raises():
    """R1-06: an empty path set is invalid input (ValueError), not a ZeroDivisionError."""
    empty = GBMPaths(np.array([0.0, 0.1]), np.empty((0, 2)), 0.05, 0.2, 0.1, "P", {})
    with pytest.raises(ValueError, match="at least one path"):
        V.hedged_pnl_ledger(empty, K=100.0, T=0.1, r=0.0, q=0.0, sigma_implied=0.2)


def test_gamma_theta_measure_must_be_a_pricer_label():
    """R1-04: gamma_theta is a Greek (model) quantity: a P label raises (P and Q are never mixed)."""
    kw, _ = gt_inputs(**GP03)
    for bad in ("P", "P-forecast:garch"):
        with pytest.raises(ValueError, match="measure"):
            V.gamma_theta(**kw, dS=DS, dt=DT, measure=bad)
    for ok in ("Q", "Q-model:heston", "Q-model-free"):
        assert V.gamma_theta(**kw, dS=DS, dt=DT, measure=ok).measure == ok
    with pytest.raises(ValueError, match="traded"):                 # integration: Q labels only
        V.gamma_theta(**kw, dS=DS, dt=DT, measure="traded")


def test_ledger_labels_and_diagnostics():
    paths = gbm_paths(100.0, 0.07, 0.2, 10, 0.05, 4, seed=5, measure="P-forecast:garch")
    res = V.hedged_pnl_ledger(paths, K=100.0, T=0.5, r=0.03, q=0.01, sigma_implied=0.22)
    assert res.measure == "P-forecast:garch"
    assert res.diagnostics["seed"] == 5
    assert res.diagnostics["mu"] == 0.07 and res.diagnostics["sigma_realized"] == 0.2
    assert res.diagnostics["n_steps"] == 10
    assert res.diagnostics["greeks_measure"] == "Q"
    for key in ("pnl", "accumulator", "difference"):
        assert res.units[key].startswith("currency")
    assert res.flags == ("transaction_costs_zero",)


def test_ledger_input_policy():
    paths = gbm_paths(100.0, 0.05, 0.2, 10, 0.05, 4, seed=1)
    q_paths = gbm_paths(100.0, 0.03, 0.2, 10, 0.05, 4, seed=1, measure="Q")
    kw = dict(K=100.0, T=0.5, r=0.03, q=0.0, sigma_implied=0.2)
    with pytest.raises(ValueError, match="measure"):
        V.hedged_pnl_ledger(q_paths, **kw)
    with pytest.raises(ValueError, match="T"):
        V.hedged_pnl_ledger(paths, **dict(kw, T=0.4))            # expiry before the last path time
    with pytest.raises(ValueError, match="discount"):
        V.hedged_pnl_ledger(paths, **kw, discount="npv")
    with pytest.raises(ValueError, match="cost_rate"):
        V.hedged_pnl_ledger(paths, **kw, cost_rate=-0.001)
    with pytest.raises(ValueError, match="sigma_implied"):
        V.hedged_pnl_ledger(paths, **dict(kw, sigma_implied=0.0))
    with pytest.raises(ValueError, match="K"):
        V.hedged_pnl_ledger(paths, **dict(kw, K=-1.0))
    with pytest.raises(ValueError, match="right"):
        V.hedged_pnl_ledger(paths, **kw, right="straddle")
    with pytest.raises(ValueError, match="r"):
        V.hedged_pnl_ledger(paths, **dict(kw, r=np.inf))
    with pytest.raises(ValueError, match="paths"):
        V.hedged_pnl_ledger(np.ones((3, 4)), **kw)
