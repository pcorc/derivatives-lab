"""check_model: the bounds battery run against pricers on a structured grid (contract §8.1-§8.3;
SPEC_MERTON_1973 §3.2, §9.3; catalog ME.C14).

Wave-1 part: the closed-form / quadrature pricers nobody edits in Phase 5 - Black-Scholes, Heston
(Lewis-type CF quadrature), Merton jump-diffusion (series), BAW and BjS (American approximations).
Per-engine policy, pinned from the contract's measured errors: all five use ``engine_rel_error`` 0
(critic: <= 7.1e-12 S on B2/B3/B6/B10/B16 ladders, far below the model floor 1e-10 S).
Acceptance: zero ERROR findings (small grid non-slow, full grid @slow).

Wave 2 (after gate G6): the engines B6 edited - CRR and Leisen-Reimer lattices, the FDM
(Crank-Nicolson, auto grid) and Monte Carlo - with per-engine policies pinned below from measured
errors (``G6_SMALL``, ``G6_FULL``), lattice / PDE bumps h_sigma = h_r = 1e-2 (contract §8.2),
FDM at tau <= 5 and never B9 (its auto grid is validated for T <= 10, sigma sqrt(T) <= 2), Monte
Carlo level checks on SE bands and bump checks as CRN smoke values. Two engine defects are pinned
as the battery's catches: the FDM auto grid at T = 1000 (C 113.636 > S, ERRATA ME-02
clarification; now warned by M11) and monte_carlo.price at sigma sqrt(T) = 12.6 (a call off by
0.14 to 1.9 with a 1e-16 stderr and no diagnostic; ERRATA MS-31).

Also: one deliberately wrong pricer per check_model id (B4, B6, B9, B10, B11, B12, B12', B13, B17
Cor. 2, B20, B21) detected; the GV-ME-25 B9 gate (q = 0 and r > 0, ERRATA ME-17); the MC rules
(SE bands for level checks; B13 / B20 / B21 smoke only, never claimed as passes); common random
numbers through ``seed``; the ``bumps`` override; validation; and the 1e4-draw BSM property
battery through the module's vectorized kernels (SPEC_MERTON §8 Phase 2, ME.C14).

Goldens: the pricers are the subjects; the bounds are theorems. The B9 values are checked against
``_p5_oracle.GOLDENS["GV-ME-21-25"]`` (oracle BS).
"""
from __future__ import annotations

import time

import numpy as np
import pytest

from dlab.core.result import PricingResult
from dlab.diagnostics import rational_bounds as rb
from dlab.diagnostics.rational_bounds import TolerancePolicy, check_model
from dlab.models import (approximations, binomial, black_scholes, finite_difference, heston,
                         merton, monte_carlo)
from dlab.tests import _p5_oracle as orc
from dlab.tests._helpers import assert_close

SMALL = {"moneyness": [0.8, 0.9, 1.0, 1.1, 1.25], "tau": [0.25, 1.0], "sigma": [0.2, 0.4],
         "r": [0.0, 0.05], "q": [0.0, 0.03]}
FULL = {"moneyness": [0.6, 0.75, 0.9, 0.97, 1.0, 1.03, 1.1, 1.25, 1.5],
        "tau": [0.1, 0.5, 1.0, 3.0], "sigma": [0.1, 0.3, 0.6], "r": [0.0, 0.03, 0.08],
        "q": [0.0, 0.02, 0.06]}


def bs_pricer(S, K, T, r, sigma, q, right):
    return black_scholes.price(S, K, T, r, sigma, q, right)


def heston_pricer(S, K, T, r, sigma, q, right):
    """sigma maps to the variance level: v0 = theta = sigma^2 (vega >= 0 in that direction)."""
    return heston.price(S, K, T, r, q, right, kappa=2.0, theta=sigma**2, xi=0.4, rho=-0.7,
                        v0=sigma**2)


def merton_pricer(S, K, T, r, sigma, q, right):
    return merton.price(S, K, T, r, sigma, q, right, lam=0.5, mu_j=-0.05, delta=0.15)


def baw_pricer(S, K, T, r, sigma, q, right):
    return approximations.price(S, K, T, r, sigma, q, right, method="baw")


def bjs_pricer(S, K, T, r, sigma, q, right):
    return approximations.price(S, K, T, r, sigma, q, right, method="bjs")


ENGINES = [("bs", bs_pricer, "european", "Q"),
           ("heston", heston_pricer, "european", "Q-model:heston"),
           ("merton", merton_pricer, "european", "Q-model:merton"),
           ("baw", baw_pricer, "american", "Q"),
           ("bjs", bjs_pricer, "american", "Q")]


def _ids(rep):
    return {f.check_id for f in rep.findings}


# --------------------------------------------------------------------------------------------- #
# engines: zero ERROR findings
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("name, pricer, style, label", ENGINES, ids=[e[0] for e in ENGINES])
def test_engines_small_grid(name, pricer, style, label):
    """Heston runs on one sigma (its adaptive quadrature costs ~10 ms per evaluation)."""
    t0 = time.perf_counter()
    grid = {**SMALL, "sigma": [0.25]} if name == "heston" else SMALL
    rep = check_model(pricer, grid=grid, style=style)
    print(f"\ncheck_model {name} small grid: {time.perf_counter() - t0:.2f} s, "
          f"{rep.diagnostics['n_evaluations']} evaluations, {len(rep.findings)} findings")
    assert rep.n_errors == 0, rep.findings[:5]
    assert rep.measure == label and rep.style == style
    for cid in ("B6.call_monotone", "B10.put_convex", "B11.call_slope", "B12.homogeneity",
                "B20.rate_monotone", "B21.vega_nonneg", "B9.long_maturity"):
        assert cid in rep.checks_run, (name, cid)
    if style == "european":
        assert rep.passed, rep.findings[:5]
        assert "B16.parity" in rep.checks_run and "B17.put_long_maturity" in rep.checks_run
    else:
        assert "B4.maturity" in rep.checks_run and "B16.american_bracket" in rep.checks_run
        assert dict(rep.checks_skipped)["B5.american_ge_european"] == "no_european_marks"


#: per-engine policy on the full grid, pinned from measured errors. BAW: 1e-9 (not the contract's
#: 0): on this grid BAW's American call falls as r rises in deep-OTM, short-dated cells with q > r
#: (worst B20 excess 1.13e-7 = 1.13e-9 S at S 100, K 150, tau 0.1/1, r 0/.03, q .02/.06), where
#: the converged lattice rises (test_baw_rate_sensitivity_defect); band = 1e-9 S sum|w| = 2e-7.
FULL_POLICY = {"baw": TolerancePolicy(engine_rel_error=1e-9)}


@pytest.mark.slow
@pytest.mark.parametrize("name, pricer, style, label", ENGINES, ids=[e[0] for e in ENGINES])
def test_engines_full_grid(name, pricer, style, label):
    grid = dict(FULL)
    if name == "heston":
        grid["sigma"] = [0.15, 0.3]
    t0 = time.perf_counter()
    rep = check_model(pricer, grid=grid, style=style, homogeneity=(style == "european"),
                      policy=FULL_POLICY.get(name, TolerancePolicy()))
    print(f"\ncheck_model {name} full grid: {time.perf_counter() - t0:.2f} s, "
          f"{len(rep.findings)} findings ({rep.n_warnings} warnings)")
    assert rep.n_errors == 0, rep.findings[:5]


def test_baw_rate_sensitivity_defect():
    """Measured BAW defect (reported to the lead as an ERRATA candidate): at S 100, K 150,
    tau 0.1, r 3%, q 6%, sigma 30% the BAW American call is 6.3277e-5 at r and 6.3166e-5 at
    r + 1e-4 (falls; BAW is also 3x the true value), while the independent oracle CRR-1000
    American call rises (Theorem 14 holds for American calls: for any stopping rule the
    discounted payoff (S e^{-q t} X_t - K e^{-r t})+ rises with r). check_model flags B20 with the
    default policy (engine_rel_error 0) and nothing else."""
    grid = {"moneyness": [1.5], "tau": [0.1], "sigma": [0.3], "r": [0.03], "q": [0.06],
            "tau_long": []}
    rep = check_model(baw_pricer, grid=grid, style="american")
    assert _ids(rep) == {"B20.rate_monotone"} and rep.n_errors == 1
    lo = orc.crr(100.0, 150.0, 0.1, 0.03, 0.3, 0.06, "call", american=True, n=1000)
    hi = orc.crr(100.0, 150.0, 0.1, 0.0301, 0.3, 0.06, "call", american=True, n=1000)
    assert hi > lo
    rep = check_model(baw_pricer, grid=grid, style="american", policy=FULL_POLICY["baw"])
    assert rep.passed


# --------------------------------------------------------------------------------------------- #
# GV-ME-25: the B9 gate (q = 0 and r > 0; ERRATA ME-17)
# --------------------------------------------------------------------------------------------- #
B9_GRID = {"moneyness": [1.0], "tau": [1.0], "sigma": [0.3], "r": [0.05], "q": [0.0, 0.02],
           "tau_long": [100.0, 1000.0]}


@pytest.mark.replication
def test_b9_gate_gv_me_25():
    """Replication (exact): BS call S = K = 100, r 5%, sigma 30%: q 0 gives 99.541410 at T 100 and
    100.000000 at T 1000 (Theorem 3: -> S); q 2% gives 13.241599 / 0 (the asymptote fails, so the
    q != 0 cell is gated off, not flagged)."""
    g = orc.GOLDENS["GV-ME-21-25"].values["b9"]
    rep = check_model(bs_pricer, grid=B9_GRID)
    assert rep.passed and "B9.long_maturity" in rep.checks_run
    vals = {(c["q"], c["tau"]): c["call"] for c in rep.diagnostics["b9_values"]}
    assert_close(vals[(0.0, 100.0)], g[(0.0, 100.0)], rtol=1e-12, label="T 100")
    assert_close(vals[(0.0, 1000.0)], g[(0.0, 1000.0)], rtol=1e-12, label="T 1000")
    assert rep.diagnostics["b9_gated_cells"] == 1
    rep = check_model(bs_pricer, grid={**B9_GRID, "q": [0.02]})
    assert dict(rep.checks_skipped)["B9.long_maturity"].startswith("gate_q0_r_positive")
    rep = check_model(bs_pricer, grid={**B9_GRID, "q": [0.0], "r": [0.0]})
    assert dict(rep.checks_skipped)["B9.long_maturity"].startswith("gate_q0_r_positive")


# --------------------------------------------------------------------------------------------- #
# one wrong pricer per check_model id
# --------------------------------------------------------------------------------------------- #
def _bs(S, K, T, r, sigma, q, right):
    return np.asarray(orc.bs(S, np.asarray(K, float), T, r, sigma, q, right), float)


def _wrap(fn):
    def pricer(S, K, T, r, sigma, q, right):
        return PricingResult(np.asarray(fn(S, np.asarray(K, float), T, r, sigma, q, right), float))
    return pricer


WRONG = {
    # sigma reversed: a valid BS price at 0.6 - sigma, so only vega is wrong
    "B21.vega_nonneg": (_wrap(lambda S, K, T, r, s, q, w: _bs(S, K, T, r, 0.6 - s, q, w)), {}),
    # a constant currency offset is not homogeneous of degree one
    "B12.homogeneity": (_wrap(lambda S, K, T, r, s, q, w: _bs(S, K, T, r, s, q, w) + 1e-3), {}),
    "B12p.homogeneity_pricing": (
        _wrap(lambda S, K, T, r, s, q, w: _bs(S, K, T, r, s, q, w) + 1e-3), {"homogeneity": True}),
    # a dividend yield that leaks in at long maturity breaks Theorem 3 at q = 0
    "B9.long_maturity": (
        _wrap(lambda S, K, T, r, s, q, w: _bs(S, K, T, r, s, q + (0.02 if T > 10 else 0.0), w)),
        {}),
    # a European put that does not decay at long maturity breaks Corollary 2
    "B17.put_long_maturity": (
        _wrap(lambda S, K, T, r, s, q, w: (K * np.ones_like(K) if (T > 10 and w == "put")
                                           else _bs(S, K, T, r, s, q, w))), {}),
    # discounting at -r flips the call's rate sensitivity
    "B20.rate_monotone": (
        _wrap(lambda S, K, T, r, s, q, w: _bs(S, K, T, r, s, q, w) * np.exp(-5.0 * r * T)), {}),
    # increasing in K
    "B6.call_monotone": (
        _wrap(lambda S, K, T, r, s, q, w: _bs(S, K, T, r, s, q, w) + (K if w == "call" else 0.0)),
        {}),
    # a concave bump in K near the money
    "B10.call_convex": (
        _wrap(lambda S, K, T, r, s, q, w: _bs(S, K, T, r, s, q, w)
              + (2.0 * np.exp(-((K / S - 1.0) / 0.08) ** 2) if w == "call" else 0.0)), {}),
    # slope below -1: the call falls faster than e^{-rT} per unit of strike
    "B11.call_slope": (
        _wrap(lambda S, K, T, r, s, q, w: _bs(S, K, T, r, s, q, w)
              - (1.5 * np.maximum(K - S, 0.0) if w == "call" else 0.0)), {}),
    # concave in S at fixed K (opt-in D.I.S.P. check)
    "B13.convex_in_S": (
        _wrap(lambda S, K, T, r, s, q, w: _bs(S, K, T, r, s, q, w) - 1e-3 * (S - 100.0) ** 2),
        {"homogeneity": True}),
    # a European pricer called American with q > 0: deep-ITM calls fall with maturity
    "B4.maturity": (_wrap(_bs), {"style": "american"}),
}
WRONG_GRID = {"moneyness": [0.6, 0.8, 0.9, 1.0, 1.1, 1.2], "tau": [0.5, 2.0, 5.0],
              "sigma": [0.2, 0.4], "r": [0.05], "q": [0.0, 0.06], "tau_long": [200.0]}


@pytest.mark.parametrize("cid", list(WRONG))
def test_wrong_pricer_detected(cid):
    pricer, kw = WRONG[cid]
    rep = check_model(pricer, grid=WRONG_GRID, **kw)
    assert cid in _ids(rep), (cid, sorted(_ids(rep)))
    f = next(x for x in rep.findings if x.check_id == cid)
    assert "sigma=" in f.detail and f.reference == rb.CHECK_IDS[cid]


def test_homogeneity_opt_in_and_normal_family():
    rep = check_model(bs_pricer, grid=SMALL)
    skipped = dict(rep.checks_skipped)
    assert skipped["B12p.homogeneity_pricing"] == "homogeneity_opt_in"
    assert skipped["B13.convex_in_S"] == "homogeneity_opt_in"
    rep = check_model(bs_pricer, grid=SMALL, homogeneity=True)
    assert rep.passed and "B13.convex_in_S" in rep.checks_run
    assert "B12p.homogeneity_pricing" in rep.checks_run


def test_normal_family_scales_sigma_in_b12():
    """Bachelier pricer: sigma_n is a currency input, so B12 scales it (ME-10); B12' (D.I.S.P.)
    never applies to a normal model; the limited-liability checks are disabled. B20 (Theorem 14)
    is a BSM comparative static: a correct Bachelier call can fall as r rises (dC/dP =
    -K N(d) + sigma_n sqrt(T) phi(d) > 0 for small or negative K), so it is lognormal-only."""
    def bach(S, K, T, r, sigma, q, right):
        F = S * np.exp((r - q) * T)
        return PricingResult(np.array([orc.bachelier(F, float(k), T, r, sigma, right)
                                       for k in np.atleast_1d(K)]))
    grid = {"moneyness": [-0.2, 0.5, 1.0, 1.4], "tau": [0.5, 1.0], "sigma": [20.0, 40.0],
            "r": [0.0, 0.03], "q": [0.0], "tau_long": [100.0]}
    rep = check_model(bach, grid=grid, model_family="normal", homogeneity=True)
    assert rep.passed, rep.findings[:3]
    skipped = dict(rep.checks_skipped)
    for cid in ("B7.call_upper", "B17.put_upper", "B9.long_maturity", "B17.put_long_maturity"):
        assert skipped[cid] == "limited_liability", cid
    assert skipped["B12p.homogeneity_pricing"] == "not_DISP_normal_model"
    assert skipped["B13.convex_in_S"] == "not_DISP_normal_model"
    assert skipped["B20.rate_monotone"].startswith("lognormal_only")
    assert "B12.homogeneity" in rep.checks_run and "B21.vega_nonneg" in rep.checks_run


# --------------------------------------------------------------------------------------------- #
# Monte Carlo pricers: SE bands for level checks, smoke only for bump checks
# --------------------------------------------------------------------------------------------- #
def test_mc_pricer_bump_checks_are_smoke_only():
    seen = []

    def fake_mc(S, K, T, r, sigma, q, right, seed=None):
        seen.append(seed)
        px = _bs(S, K, T, r, sigma, q, right)
        return PricingResult(px, stderr=np.full_like(px, 1e-3))

    rep = check_model(fake_mc, grid=SMALL, seed=17, homogeneity=True)
    assert rep.n_errors == 0 and rep.z_used is not None
    skipped = dict(rep.checks_skipped)
    for cid in ("B20.rate_monotone", "B21.vega_nonneg", "B13.convex_in_S"):
        assert skipped[cid] == "mc_bump_paired_se_unavailable (smoke only)", cid
        assert cid not in rep.checks_run
    smoke = rep.diagnostics["smoke"]
    assert {"B20.rate_monotone", "B21.vega_nonneg", "B13.convex_in_S"} <= set(smoke)
    _bumps_equal(rep, {"S": 1e-2, "sigma": 1e-2, "r": 1e-2})   # MS-10 Monte Carlo steps
    assert set(seen) == {17}                                   # common random numbers
    assert rep.diagnostics["seed"] == 17 and rep.diagnostics["seed_passed"] is True


def test_seed_must_be_replayable():
    with pytest.raises(ValueError, match="seed"):
        check_model(bs_pricer, grid=SMALL, seed=np.random.default_rng(1))
    rep = check_model(bs_pricer, grid=SMALL, seed=None)
    assert isinstance(rep.diagnostics["seed"], int) and rep.diagnostics["seed_passed"] is False


def _bumps_equal(rep, expected):
    got = rep.diagnostics["bumps"]
    assert set(got) == set(expected)
    assert_close([got[k] for k in expected], list(expected.values()), rtol=1e-15, label="bumps")


def test_bumps_override():
    rep = check_model(bs_pricer, grid=SMALL, bumps={"sigma": 1e-2, "r": 1e-2})
    assert rep.passed
    _bumps_equal(rep, {"S": 1e-4, "sigma": 1e-2, "r": 1e-2})
    with pytest.raises(ValueError, match="bumps"):
        check_model(bs_pricer, grid=SMALL, bumps={"K": 1e-3})
    with pytest.raises(ValueError, match="bumps"):
        check_model(bs_pricer, grid=SMALL, bumps={"sigma": -1e-3})


# --------------------------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("kw, name", [
    ({"grid": {k: v for k, v in SMALL.items() if k != "tau"}}, "grid"),
    ({"grid": {**SMALL, "tau": [0.0, 1.0]}}, "tau"),
    ({"grid": {**SMALL, "moneyness": [0.9, 0.9]}}, "moneyness"),
    ({"grid": {**SMALL, "sigma": [-0.2]}}, "sigma"),
    ({"grid": SMALL, "style": "bermudan"}, "style"),
    ({"grid": SMALL, "model_family": "sabr"}, "model_family"),
    ({"grid": SMALL, "homogeneity": 1}, "homogeneity"),
    ({"grid": SMALL, "policy": None}, "policy"),
])
def test_validation(kw, name):
    with pytest.raises(ValueError, match=name):
        check_model(bs_pricer, **kw)


def test_nonfinite_prices_are_counted_never_passed():
    """A pricer that returns NaN at one strike: the NaN prices are counted, the comparisons that
    touch them are not evaluated (and counted), the rest still run; an all-NaN pricer runs
    nothing and every check it touches is skipped "no_finite_marks"."""
    def half_nan(S, K, T, r, sigma, q, right):
        px = _bs(S, K, T, r, sigma, q, right)
        return PricingResult(np.where(np.isclose(K / S, 1.0), np.nan, px))

    rep = check_model(half_nan, grid=SMALL)
    assert rep.passed and rep.diagnostics["n_nonfinite_prices"] > 0
    assert rep.diagnostics["n_nonfinite_comparisons"]["B16.parity"] > 0
    assert "B16.parity" in rep.checks_run

    rep = check_model(lambda S, K, *a: PricingResult(np.full(np.shape(K), np.nan)), grid=SMALL)
    assert rep.checks_run == ()
    skipped = dict(rep.checks_skipped)
    assert skipped["B1.nonneg"] == "no_finite_marks"
    assert skipped["B21.vega_nonneg"] == "no_finite_marks"


def test_pricer_must_return_pricing_result():
    with pytest.raises(ValueError, match="pricer"):
        check_model(lambda *a: 1.0, grid=SMALL)
    with pytest.raises(ValueError, match="pricer"):
        check_model("black_scholes", grid=SMALL)
    with pytest.raises(ValueError, match="pricer"):
        check_model(lambda S, K, *a: PricingResult(np.zeros(2)), grid=SMALL)


# --------------------------------------------------------------------------------------------- #
# 1e4-draw BSM property battery through the vectorized kernels (SPEC_MERTON §8 Phase 2)
# --------------------------------------------------------------------------------------------- #
def test_bsm_property_battery_1e4_draws():
    """Seeded draws of (S, K-triple, tau, r, q, sigma, k) priced by dlab Black-Scholes (vectorized),
    checked through the module's kernels with the default model floor 1e-10 S: B6, B10, B11 on the
    strike triples, B12 homogeneity, B20 (calls), B21 (both rights). Zero violations."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261124)
    n = 10_000
    S = rng.uniform(20.0, 500.0, n)[:, None]
    gaps = rng.uniform(0.005, 0.25, (n, 3))
    K = S * np.exp(np.cumsum(gaps, axis=1) - 0.35)              # sorted, spacing >= 0.5% of S
    T = rng.uniform(0.02, 5.0, n)[:, None]
    r = rng.uniform(-0.02, 0.10, n)[:, None]
    q = rng.uniform(0.0, 0.08, n)[:, None]
    sig = rng.uniform(0.05, 0.9, n)[:, None]
    k = rng.uniform(0.2, 5.0, n)[:, None]
    floor = TolerancePolicy().model_rel_floor
    P = np.exp(-r * T)

    def px(S_, K_, T_, r_, s_, w):
        return black_scholes.price(S_, K_, T_, r_, s_, q, w).price

    bad = {}
    for w in ("call", "put"):
        V = px(S, K, T, r, sig, w)
        for name, (exc, wsum) in rb._ladder_excess(K, V, right=w, bound=P).items():
            unit = "slope_change" if name == "convex" else "slope"
            bad[f"{w}:{name}"] = int(np.sum(exc > rb._floor_tol(unit, wsum, S, floor)))
        Vk = px(k * S, k * K, T, r, sig, w)
        exc, wsum = rb._homogeneity_excess(V, Vk, k)
        bad[f"{w}:B12"] = int(np.sum(exc > rb._floor_tol("currency", wsum, S, floor)))
        exc, wsum = rb._increase_excess(V, px(S, K, T, r, sig + 1e-4, w))
        bad[f"{w}:B21"] = int(np.sum(exc > rb._floor_tol("currency", wsum, S, floor)))
        if w == "call":
            exc, wsum = rb._increase_excess(V, px(S, K, T, r + 1e-4, sig, w))
            bad["call:B20"] = int(np.sum(exc > rb._floor_tol("currency", wsum, S, floor)))
    print(f"\nBSM property battery: {n} draws in {time.perf_counter() - t0:.2f} s")
    assert all(v == 0 for v in bad.values()), bad


# --------------------------------------------------------------------------------------------- #
# wave 2 (after gate G6): CRR, LR, FDM, Monte Carlo
# --------------------------------------------------------------------------------------------- #
def _lattice(method, style, steps):
    def pricer(S, K, T, r, sigma, q, right):
        return binomial.price(S, K, T, r, sigma, q, right, style=style, steps=steps,
                              method=method)
    return pricer


def _fdm(style):
    def pricer(S, K, T, r, sigma, q, right):
        return finite_difference.price(S, K, T, r, sigma, q, right, style=style)
    return pricer


def mc_pricer(S, K, T, r, sigma, q, right, seed=0):
    """European Monte Carlo (exact GBM terminal sampling, antithetic + control variate); check_model
    passes the same seed at every evaluation (common random numbers)."""
    return monte_carlo.price(S, K, T, r, sigma, q, right, n_paths=20_000, seed=seed)


LATTICE_BUMPS = {"sigma": 1e-2, "r": 1e-2}

#: (name, pricer, style, label, engine_rel_error, bumps, grid overrides) on the SMALL grid.
#: engine_rel_error = the measured max |engine - reference| / S over SMALL including the bumped
#: cells (sigma + 1e-2, r + 1e-2), rounded up; European reference oracle BS, American reference
#: oracle CRR-2000 (CRR / LR) or CRR-4000 (FDM):
#:   CRR-201: 1.97e-4 European, 2.20e-4 American -> 3e-4 (it also passes at 0: the
#:            like-with-like comparisons on one tree hold exactly and the 1e-2 bumps dominate
#:            the O(1/n) oscillation on this grid);
#:   LR-201:  2.0e-7 European -> 1e-6; 1.08e-4 American vs CRR-2000 (9.7e-5 vs CRR-12000 at the
#:            worst cell: put K 125, T 1, r .06, sigma .4) -> 2e-4; American LR on one sigma (its
#:            per-strike rollback costs ~25 ms per call);
#:   FDM auto grid: 1.56e-5 European, 8.87e-5 American (8.5e-5 vs CRR-12000 at the same cell) ->
#:            1e-4 (the contract's value; at 0 the European parity residual 1.1e-6 S and the
#:            American bracket 6.6e-7 S are flagged); tau <= 5 and never B9 (tau_long empty);
#:   MC 2e4 paths: 0 (SE bands); B20 / B21 CRN smoke only; tau_long (10,) (sigma sqrt(tau)
#:            <= 1.3: at tau 1000 the estimator fails, test_mc_long_maturity_defect).
G6_SMALL = [
    ("crr", _lattice("crr", "european", 201), "european", "Q", 3e-4, LATTICE_BUMPS, {}),
    ("crr_am", _lattice("crr", "american", 201), "american", "Q", 3e-4, LATTICE_BUMPS, {}),
    ("lr", _lattice("lr", "european", 201), "european", "Q", 1e-6, LATTICE_BUMPS, {}),
    ("lr_am", _lattice("lr", "american", 201), "american", "Q", 2e-4, LATTICE_BUMPS,
     {"sigma": [0.25]}),
    ("fdm", _fdm("european"), "european", "Q", 1e-4, LATTICE_BUMPS, {"tau_long": []}),
    ("fdm_am", _fdm("american"), "american", "Q", 1e-4, LATTICE_BUMPS, {"tau_long": []}),
    ("mc", mc_pricer, "european", "Q", 0.0, None, {"tau_long": [10.0]}),
]


@pytest.mark.parametrize("name, pricer, style, label, err, bumps, over", G6_SMALL,
                         ids=[e[0] for e in G6_SMALL])
def test_g6_engines_small_grid(name, pricer, style, label, err, bumps, over):
    """Zero ERROR findings for every G6 engine on the small grid under its pinned policy; the
    policy, bumps and check coverage are as the contract §8.2-§8.3 prescribe."""
    t0 = time.perf_counter()
    rep = check_model(pricer, grid={**SMALL, **over}, style=style, bumps=bumps,
                      policy=TolerancePolicy(engine_rel_error=err))
    print(f"\ncheck_model {name} small grid: {time.perf_counter() - t0:.2f} s, "
          f"{rep.diagnostics['n_evaluations']} evaluations, {len(rep.findings)} findings")
    assert rep.n_errors == 0, rep.findings[:5]
    assert rep.measure == label and rep.style == style
    assert rep.diagnostics["n_nonfinite_prices"] == 0
    run, skipped = set(rep.checks_run), dict(rep.checks_skipped)
    assert {"B1.nonneg", "B6.call_monotone", "B6.put_monotone", "B10.call_convex",
            "B10.put_convex", "B11.call_slope", "B11.put_slope", "B12.homogeneity"} <= run
    if style == "american":
        assert {"B2.american_intrinsic", "B4.maturity", "B16.american_bracket",
                "MS28.american_upper"} <= run
    else:
        assert {"B3.call_lower", "B7.call_upper", "B16.parity", "B17.put_upper"} <= run
    if name == "mc":
        assert rep.diagnostics["mc"] is True and rep.z_used is not None
        for cid in ("B20.rate_monotone", "B21.vega_nonneg"):
            assert skipped[cid] == "mc_bump_paired_se_unavailable (smoke only)", cid
        assert rep.diagnostics["smoke"]["B21.vega_nonneg"]["n_negative"] == 0
        assert "B9.long_maturity" in run
    else:
        assert {"B20.rate_monotone", "B21.vega_nonneg"} <= run
        _bumps_equal(rep, {"S": 1e-4, **LATTICE_BUMPS})
    if name.startswith("fdm"):
        assert skipped["B9.long_maturity"] == "no_tau_long"          # never B9 on FDM
        assert max(rep.diagnostics["grid"]["tau"]) <= 5.0
    elif name != "mc":
        assert "B9.long_maturity" in run


def test_fdm_auto_grid_long_maturity_is_caught_by_b9():
    """Why FDM never runs B9: on the automatic grid the European call at T = 1000 is 113.636074 > S
    (pre-P5 measured value, ``_p5_oracle.GOLDENS["FDM-auto"]``; ERRATA ME-02 clarification), a
    Theorem 3 violation the battery reports as an ERROR (the engine now also warns,
    ``auto_grid_long_maturity``, contract M11)."""
    grid = {"moneyness": [1.0], "tau": [1.0], "sigma": [0.3], "r": [0.05], "q": [0.0],
            "tau_long": [1000.0]}
    rep = check_model(_fdm("european"), grid=grid, policy=TolerancePolicy(engine_rel_error=1e-4))
    b9 = [f for f in rep.findings if f.check_id == "B9.long_maturity"]
    assert len(b9) == 1 and b9[0].severity == "ERROR"
    (cell,) = rep.diagnostics["b9_values"]
    assert_close(cell["call"][0], orc.GOLDENS["FDM-auto"].values["eu_call_1000y_auto"],
                 rtol=1e-12, label="FDM auto grid, T 1000")
    assert_close(b9[0].magnitude, cell["call"][0] - 100.0, rtol=1e-12, label="excess over S")


def test_mc_long_maturity_defect():
    """Measured monte_carlo defect (ERRATA MS-31; monte_carlo.py is not edited in P5): at
    S 100, K 110, T 1000, r 5%, sigma 40% (sigma sqrt(T) = 12.6) the exact call is
    S - K e^{-rT} + put, within 2.1e-20 of 100 (0 <= put <= K e^{-50}), but the estimator returns
    101.933 (numpy 2.5.5) / 99.864 (numpy 1.26.4: the result is rounding noise of e^{+-35}-sized
    path values) with a standard error of 2.8e-16 and no warning or error diagnostic. check_model
    flags B9 (Theorem 3: S - K P <= f <= S) as an ERROR, which is why the Monte Carlo policy above
    keeps tau_long at 10."""
    res = monte_carlo.price(100.0, 110.0, 1000.0, 0.05, 0.4, 0.0, "call", n_paths=20_000, seed=0)
    assert abs(res.price - 100.0) > 1e-3 and res.stderr < 1e-10      # error >> 1e7 stderr
    assert not res.diagnostics.get("warnings") and "error" not in res.diagnostics
    grid = {"moneyness": [1.1], "tau": [1.0], "sigma": [0.4], "r": [0.05], "q": [0.0],
            "tau_long": [1000.0]}
    rep = check_model(mc_pricer, grid=grid)
    b9 = [f for f in rep.findings if f.check_id == "B9.long_maturity"]
    assert len(b9) == 1 and b9[0].severity == "ERROR"


#: full-grid policies (@slow): the measured max |engine - reference| / S on FULL incl. the bumped
#: cells (European reference oracle BS; American oracle CRR-3000, confirmed at the worst cell by
#: CRR-12000 61.749740 vs CRR-3000 61.749724: put S 100, K 150, T 3, r .09, sigma .6), rounded up:
#:   CRR-501: 1.73e-4 European, 1.99e-4 American -> 3e-4;
#:   LR-201: 4.3e-7 European -> 1e-6; 4.46e-4 American (61.70516 at that cell) -> 5e-4 (one
#:           sigma fewer for runtime);
#:   FDM auto grid: 7.9e-5 European -> 1e-4; 4.1e-4 American (61.70828 at that cell: inside the
#:           validated domain, whose stated worst error is 1.1e-3 S after the review re-measurement
#:           R3-F2; M11 said 4.2e-4 S) -> 5e-4, not the contract's 1e-4 (measured at T 1 only);
#:   MC: 0 (SE bands). Lattices use tau_long (100,): T 1000 needs >= 641 CRR steps at sigma .1,
#:   r .08 (binomial.price raises outside the CRR band). B12' / B13 on the European engines.
#: At engine_rel_error 0 CRR, LR and MC already give zero findings on FULL; FDM gives parity
#: residuals up to 4.2e-5 S and American brackets up to 3.0e-5 S.
G6_FULL = [
    ("crr", _lattice("crr", "european", 501), "european", 3e-4, LATTICE_BUMPS,
     {"tau_long": [100.0]}),
    ("crr_am", _lattice("crr", "american", 501), "american", 3e-4, LATTICE_BUMPS,
     {"tau_long": [100.0]}),
    ("lr", _lattice("lr", "european", 201), "european", 1e-6, LATTICE_BUMPS,
     {"tau_long": [100.0]}),
    ("lr_am", _lattice("lr", "american", 201), "american", 5e-4, LATTICE_BUMPS,
     {"tau_long": [100.0], "sigma": [0.1, 0.6]}),
    ("fdm", _fdm("european"), "european", 1e-4, LATTICE_BUMPS, {"tau_long": []}),
    ("fdm_am", _fdm("american"), "american", 5e-4, LATTICE_BUMPS, {"tau_long": []}),
    ("mc", mc_pricer, "european", 0.0, None, {"tau_long": [10.0]}),
]


@pytest.mark.slow
@pytest.mark.parametrize("name, pricer, style, err, bumps, over", G6_FULL,
                         ids=[e[0] for e in G6_FULL])
def test_g6_engines_full_grid(name, pricer, style, err, bumps, over):
    t0 = time.perf_counter()
    rep = check_model(pricer, grid={**FULL, **over}, style=style, bumps=bumps,
                      homogeneity=(style == "european" and name != "mc"),
                      policy=TolerancePolicy(engine_rel_error=err))
    print(f"\ncheck_model {name} full grid: {time.perf_counter() - t0:.2f} s, "
          f"{len(rep.findings)} findings ({rep.n_warnings} warnings)")
    assert rep.n_errors == 0, rep.findings[:5]
