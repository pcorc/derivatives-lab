"""Bug & gotcha catalog regression tests: one named test per entry of
docs/option-pricing-models.md §12 (entries #1-#15).

Each test asserts that the entry's *lesson* holds in dlab today, not that the reference code's
bug is absent (dlab never contained the reference code). Where a lesson is easiest to see by
contrast, the test also runs the reference implementation's mistake inline, as a NEGATIVE CONTROL,
and checks that the mistake really is detectable by the same assertion. Examples: the constant-v0
Heston Monte Carlo (#9), untruncated Euler variance (#10), absolute spot bumps (#12) and the
m-for-mu_j swap (#13).

Golden values come from closed forms written in this file (``_bs``, ``_geo_asian``,
``_merton_mixture``: scipy.stats.norm / scipy.stats.poisson), from an independent dlab engine (an
American lattice against the PDE), or, for wiring and sign tests, from finite differences of the
engine's own PRICE. A Greek under test is never its own reference. Tolerances follow
IMPLEMENTATION_PLAN §5:
* mixed atol + rtol;
* Monte Carlo cells use Bonferroni-adjusted z bands (``assert_mc_within``) with one independent
  seed per cell; a deterministic bias budget (``abs_floor``) appears only where a time-stepping
  scheme has a known bias, and each one is justified at the call site.

#15 is skipped until plan Phase 7. (The two Asian pricers, strict xfails for #2 in the first
Phase 1 round, now follow the input policy and pass.)

Sources: docs/option-pricing-models.md §12; IMPLEMENTATION_PLAN §4 Phase 1 ("Named bug-catalog
tests #1-#15"); docs/TRACEABILITY.md TR-P1-09; ERRATA MS-03, MS-06, MS-07, MS-10, MS-22, BS-03,
HP-13. Runtime: about 5-10 s; no test here is marked slow.
"""
from __future__ import annotations

import io
import math
import pathlib
import re
import tokenize

import numpy as np
import pytest
from scipy.stats import norm, poisson

import dlab
from dlab.models import approximations as apx
from dlab.models import binomial, heston, merton
from dlab.models import black_scholes as bs
from dlab.models import finite_difference as fdm
from dlab.models import monte_carlo as mc
from dlab.tests._helpers import (
    assert_close,
    assert_mc_within,
    independent_seeds,
    loglog_slope,
)

S0, K0, T0, R0, SIG0 = 100.0, 100.0, 1.0, 0.05, 0.25


# --------------------------------------------------------------------------- independent oracles

def _bs(S, K, T, r, sigma, q=0.0, right="call"):
    """Generalized BSM price (closed form written here; needs S, K, sigma sqrt T > 0)."""
    S, K = np.asarray(S, dtype=float), np.asarray(K, dtype=float)
    w = 1.0 if right == "call" else -1.0
    v = sigma * math.sqrt(T)
    d1 = (np.log(S / K) + (r - q) * T) / v + 0.5 * v
    d2 = d1 - v
    return w * (S * math.exp(-q * T) * norm.cdf(w * d1) - K * math.exp(-r * T) * norm.cdf(w * d2))


def _bs_theta(S, K, T, r, sigma, q=0.0, right="call"):
    """dV/dt per calendar year (= -dV/dT), closed form."""
    w = 1.0 if right == "call" else -1.0
    v = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q) * T) / v + 0.5 * v
    d2 = d1 - v
    return (-S * math.exp(-q * T) * norm.pdf(d1) * sigma / (2.0 * math.sqrt(T))
            + w * (q * S * math.exp(-q * T) * norm.cdf(w * d1)
                   - r * K * math.exp(-r * T) * norm.cdf(w * d2)))


def _geo_asian(S, K, T, r, sigma, q, right, n):
    """Discrete geometric-average Asian closed form (fixings t_i = iT/n, i = 1..n)."""
    dt = T / n
    mu = math.log(S) + (r - q - 0.5 * sigma**2) * (T + dt) / 2.0
    s2 = sigma**2 * dt * (n + 1) * (2 * n + 1) / (6.0 * n)
    sg = math.sqrt(s2)
    d1 = (mu + s2 - math.log(K)) / sg
    d2 = d1 - sg
    fwd = math.exp(mu + 0.5 * s2)
    w = 1.0 if right == "call" else -1.0
    return math.exp(-r * T) * w * (fwd * norm.cdf(w * d1) - K * norm.cdf(w * d2))


def _merton_mixture(S, K, T, r, sigma, q, lam, mu_j, delta, right="call"):
    """Merton (1976) eq. 19 summed with scipy.stats.poisson weights over a generous window."""
    m = math.exp(mu_j + 0.5 * delta**2)
    lp = lam * m * T
    k = np.arange(0, int(lp + 40.0 * math.sqrt(lp) + 200.0))
    w = poisson.pmf(k, lp)
    sk = np.sqrt(sigma**2 + k * delta**2 / T)
    rk = r - lam * (m - 1.0) + k * math.log(m) / T
    v = sk * math.sqrt(T)
    d1 = (math.log(S / K) + (rk - q) * T) / v + 0.5 * v
    d2 = d1 - v
    om = 1.0 if right == "call" else -1.0
    legs = om * (S * math.exp(-q * T) * norm.cdf(om * d1)
                 - K * np.exp(-rk * T) * norm.cdf(om * d2))
    return float(w @ legs)


def _px(res) -> float:
    return float(np.asarray(res.price).ravel()[0])


# =========================================================================== #1
_DELTA_ENGINES = {
    # name: (price function of S with greeks flag, |delta - FD| tolerance)
    "black_scholes": (lambda s, g: bs.price(s, K0, T0, R0, SIG0, 0.02, greeks=g), 1e-7),
    "binomial_lr": (lambda s, g: binomial.price(s, K0, T0, R0, SIG0, 0.02, "call", steps=201,
                                                method="lr", greeks=g), 2e-3),
    "finite_difference": (lambda s, g: fdm.price(s, K0, T0, R0, SIG0, 0.02, "call",
                                                 greeks=g), 1e-3),
    "baw": (lambda s, g: apx.price(s, K0, T0, R0, SIG0, 0.02, "call", method="baw",
                                   greeks=g), 1e-6),
    "merton": (lambda s, g: merton.price(s, K0, T0, R0, SIG0, 0.02, "call", lam=0.5, mu_j=-0.1,
                                         delta=0.15, greeks=g), 1e-6),
    "heston": (lambda s, g: heston.price(s, K0, T0, R0, 0.02, "call", kappa=2.0, theta=0.0625,
                                         xi=0.5, rho=-0.7, v0=0.0625, greeks=g), 1e-6),
    "monte_carlo": (lambda s, g: mc.price(s, K0, T0, R0, SIG0, 0.02, "call", n_paths=200_000,
                                          control_variate=False, seed=101, greeks=g), None),
    "api_black_scholes": (
        lambda s, g: dlab.price(dlab.Option(strike=K0, expiry=T0, right="call"),
                                dlab.Market(spot=s, rate=R0, div_yield=0.02, sigma=SIG0),
                                model="black_scholes", greeks=g), 1e-7),
}


@pytest.mark.crossval
@pytest.mark.parametrize("engine", sorted(_DELTA_ENGINES))
def test_bug_01_delta_is_a_derivative_not_the_price(engine):
    """#1 (TFSM00): the 'Delta' metric displayed the price. Lesson: label-vs-value tests.
    The field named ``delta`` must equal a finite difference of the engine's own price (Richardson
    on central differences with h = 1e-3 S and 2h, a stencil no engine uses internally) and must
    not be the price. For Monte Carlo the same seed makes the difference a common-random-number
    one, and the pathwise delta must match it within one reported delta standard error."""
    f, tol = _DELTA_ENGINES[engine]
    res = f(S0, True)
    delta, price = float(res.greeks.delta), _px(res)
    h = 1e-3 * S0

    def d(step):
        return (_px(f(S0 + step, False)) - _px(f(S0 - step, False))) / (2.0 * step)

    if tol is None:  # Monte Carlo: plain CRN difference, compared within one SE
        fd = d(h)
        tol = res.diagnostics["greeks_stderr"]["delta"]
    else:            # Richardson on h and 2h: O(h^4), a stencil no engine uses internally
        fd = (4.0 * d(h) - d(2.0 * h)) / 3.0
    assert_close(delta, fd, atol=tol, label=f"{engine}: delta vs dV/dS")
    assert 0.0 < delta < 1.0, f"{engine}: call delta {delta} outside (0, 1)"
    assert abs(delta - price) > 0.5 * price, f"{engine}: delta {delta} ~ price {price}"


# =========================================================================== #2
_BAD_INPUTS = (
    dict(K=0.0), dict(K=-5.0), dict(sigma=-0.2), dict(T=-1.0), dict(S=-1.0), dict(right="cal"),
)
_HK = dict(kappa=2.0, theta=0.04, xi=0.4, rho=-0.7)


def _call(engine, S=S0, K=K0, T=T0, sigma=0.2, right="call"):
    """One q = 0 call per engine, used with invalid inputs (Heston: sigma < 0 -> v0 < 0)."""
    v0 = sigma**2 if sigma >= 0 else -1.0
    q = 0.0
    if engine == "black_scholes":
        return bs.price(S, K, T, R0, sigma, q, right=right)
    if engine == "binomial":
        return binomial.price(S, K, T, R0, sigma, q, right, steps=101)
    if engine == "finite_difference":
        return fdm.price(S, K, T, R0, sigma, q, right)
    if engine == "monte_carlo":
        return mc.price(S, K, T, R0, sigma, q, right, n_paths=1000, seed=1)
    if engine in ("baw", "bjs"):
        return apx.price(S, K, T, R0, sigma, q, right, method=engine)
    if engine == "merton":
        return merton.price(S, K, T, R0, sigma, q, right, lam=0.5, mu_j=-0.1, delta=0.15)
    if engine == "merton_mc":
        return merton.price_mc(S, K, T, R0, sigma, q, right, lam=0.5, mu_j=-0.1, delta=0.15,
                               n_paths=1000, seed=1)
    if engine == "heston":
        return heston.price(S, K, T, R0, q, right, **_HK, v0=v0)
    if engine == "heston_mc":
        return heston.price_mc(S, K, T, R0, q, right, **_HK, v0=v0, n_paths=1000, n_steps=8,
                               seed=1)
    if engine == "implied_vol":
        return dlab.implied_vol(10.0, S, K, T, R0, q, right)
    if engine == "asian":
        return mc.asian_price(S, K, T, R0, sigma, q, right, n_paths=2000, n_fixings=12, seed=1)
    if engine == "geometric_asian_cf":
        return mc.geometric_asian_closed_form(S, K, T, R0, sigma, q, right, 12)
    raise AssertionError(engine)


_ENGINES_02 = ["black_scholes", "binomial", "finite_difference", "monte_carlo", "baw", "bjs",
               "merton", "merton_mc", "heston", "heston_mc", "implied_vol",
               "asian", "geometric_asian_cf"]


def _q_reference_check(engine):
    """Carry is supported: with q = 3% each engine reproduces a q-aware reference written here.
    (merton_mc / heston_mc carry q in their drift; their q-correctness is cross-validated in
    pricing/test_merton_mc.py and test_models_and_statarb.py.)"""
    q, sig = 0.03, 0.2
    ref = float(_bs(S0, K0, T0, R0, sig, q, "call"))
    if engine == "black_scholes":
        assert_close(_px(bs.price(S0, K0, T0, R0, sig, q)), ref, atol=1e-10 * S0, label="bs q")
    elif engine == "merton":      # lam = 0 is Black-Scholes exactly
        v = _px(merton.price(S0, K0, T0, R0, sig, q, "call", lam=0.0, mu_j=-0.1, delta=0.15))
        assert_close(v, ref, atol=1e-10 * S0, label="merton lam=0 with q")
    elif engine == "heston":      # xi = 0 with v0 = theta = sigma^2 is Black-Scholes exactly
        v = _px(heston.price(S0, K0, T0, R0, q, "call", kappa=2.0, theta=sig**2, xi=0.0,
                             rho=-0.7, v0=sig**2))
        assert_close(v, ref, atol=1e-10 * S0, label="heston xi=0 with q")
    elif engine in ("binomial", "finite_difference"):
        f = binomial.price if engine == "binomial" else fdm.price
        assert_close(_px(f(S0, K0, T0, R0, sig, q, "call")), ref, atol=5e-3, label=f"{engine} q")
    elif engine == "monte_carlo":
        res = mc.price(S0, K0, T0, R0, sig, q, "call", n_paths=100_000, seed=202)
        assert_mc_within(res.price, res.stderr, ref, label="mc with q")
    elif engine in ("baw", "bjs"):  # American call with q > 0: between the European and S
        v = _px(apx.price(S0, K0, T0, R0, sig, q, "call", method=engine))
        assert ref - 1e-12 <= v <= S0, (engine, v, ref)
        assert v < _px(apx.price(S0, K0, T0, R0, sig, 0.0, "call", method=engine)) - 1.0
    elif engine == "implied_vol":
        iv = float(dlab.implied_vol(ref, S0, K0, T0, R0, q, "call"))
        assert_close(iv, sig, atol=1e-10, label="implied vol with q")
    elif engine in ("asian", "geometric_asian_cf"):
        cf = mc.geometric_asian_closed_form(S0, K0, T0, R0, sig, q, "call", 12)
        assert_close(cf, _geo_asian(S0, K0, T0, R0, sig, q, "call", 12), rtol=1e-12,
                     label="geometric Asian with q")


@pytest.mark.invariant
@pytest.mark.parametrize("engine", _ENGINES_02)
def test_bug_02_dividend_yield_supported_and_invalid_inputs_raise(engine):
    """#2 (TFSM00): no dividend yield; a bare ``except`` swallowed domain errors. Lessons:
    generalized carry from day one, and validate inputs instead of silencing math errors. Every
    engine accepts q, and K <= 0, sigma < 0, T < 0, S < 0 or a misspelled right raise ValueError
    (conventions §5); none returns NaN or a plausible number instead."""
    _q_reference_check(engine)
    for bad in _BAD_INPUTS:
        if engine == "implied_vol" and "sigma" in bad:
            continue  # sigma is the output of implied_vol, not an input
        with pytest.raises(ValueError):
            _call(engine, **bad)


# =========================================================================== #3
@pytest.mark.invariant
@pytest.mark.crossval
@pytest.mark.parametrize("method,steps", [("crr", 501), ("lr", 201)])
def test_bug_03_binomial_american_put_exceeds_european_and_intrinsic(method, steps):
    """#3 (ivganev): a terminal-sum tree cannot price American exercise. Lesson: check that the
    implementation covers the model's headline capability. The American put must be at least the
    European (closed form) and intrinsic, carry a strictly positive early-exercise premium where
    exercise is optimal, equal intrinsic deep in the exercise region, and agree with an
    independent American engine (the PDE with projection)."""
    r, sig = 0.08, 0.25
    spots = np.array([70.0, 85.0, 100.0, 115.0])
    am = np.asarray(binomial.price(spots, K0, T0, r, sig, 0.0, "put", style="american",
                                   steps=steps, method=method).price)
    eu = _bs(spots, K0, T0, r, sig, 0.0, "put")
    intrinsic = np.maximum(K0 - spots, 0.0)
    assert np.all(am >= np.maximum(eu, intrinsic) - 1e-9), (am, eu, intrinsic)
    assert np.all(am - eu > 0.1), f"no early-exercise premium: {am - eu}"
    pde = np.array([_px(fdm.price(s, K0, T0, r, sig, 0.0, "put", style="american",
                                  n_space=401, n_time=200)) for s in spots])
    assert_close(am, pde, atol=2e-2, label=f"{method} American put vs PDE")
    deep = _px(binomial.price(50.0, K0, T0, r, sig, 0.0, "put", style="american", steps=steps,
                              method=method))
    assert_close(deep, 50.0, atol=1e-9, label="deep ITM American put = intrinsic")


# =========================================================================== #4
@pytest.mark.crossval
def test_bug_04_calls_and_puts_through_every_mc_estimator_branch():
    """#4 (732jhy): ``beta1`` was undefined in the put branch of the CV + antithetic estimator.
    Lesson: untested branches are unwritten code. Calls AND puts go through every estimator
    branch (plain, antithetic, control variate, both; Asian geometric; Asian arithmetic with and
    without its geometric control variate) and agree with their references within a Bonferroni
    band over all 12 cells.

    References: European closed form ``_bs``; the geometric-Asian closed form ``_geo_asian``.
    For the arithmetic Asian (no closed form) the CV and plain estimators, run on independent
    seeds, must agree within their combined standard error."""
    q, n_fix = 0.02, 12
    seeds = iter(independent_seeds(16, base=4))
    est, se, ref = [], [], []
    for right in ("call", "put"):
        truth = float(_bs(S0, K0, T0, R0, SIG0, q, right))
        for anti in (False, True):
            for cv in (False, True):
                res = mc.price(S0, K0, T0, R0, SIG0, q, right, n_paths=100_000, antithetic=anti,
                               control_variate=cv, seed=next(seeds))
                assert np.isfinite(res.price) and res.stderr > 0
                if cv:
                    assert np.isfinite(res.diagnostics["cv_beta"]), (right, anti)
                est.append(res.price), se.append(res.stderr), ref.append(truth)
        geo = mc.asian_price(S0, K0, T0, R0, SIG0, q, right, average="geometric",
                             n_fixings=n_fix, n_paths=40_000, seed=next(seeds))
        est.append(geo.price), se.append(geo.stderr)
        ref.append(_geo_asian(S0, K0, T0, R0, SIG0, q, right, n_fix))
        a_cv = mc.asian_price(S0, K0, T0, R0, SIG0, q, right, average="arithmetic",
                              n_fixings=n_fix, n_paths=40_000, control_variate=True,
                              seed=next(seeds))
        a_pl = mc.asian_price(S0, K0, T0, R0, SIG0, q, right, average="arithmetic",
                              n_fixings=n_fix, n_paths=40_000, control_variate=False,
                              seed=next(seeds))
        est.append(a_cv.price - a_pl.price), ref.append(0.0)
        se.append(math.hypot(a_cv.stderr, a_pl.stderr))
    assert_mc_within(np.array(est), np.array(se), np.array(ref), n_tests=len(est),
                     label="MC estimator branches (calls and puts)")


# =========================================================================== #5
@pytest.mark.invariant
def test_bug_05_antithetic_se_uses_pair_averages():
    """#5 (732jhy): antithetic SE handled inconsistently. Lesson: the SE of an antithetic estimator
    comes from pair averages (effective M/2 samples), not from the 2M pooled draws.

    (a) Reconstruction: with the same seed the reported SE equals sd(pair means)/sqrt(M/2), and
        ``n_effective`` is M/2. The pooled-draw SE is about 1.4x larger here (asserted > 1.2x),
        so the two formulas are distinguishable.
    (b) Calibration over 200 independent seeds, European and arithmetic Asian: the empirical sd of
        the estimates matches the mean reported SE (ratio band [0.8, 1.2], about 4 sd of the
        sample-sd sampling error)."""
    M, seed = 20_000, 77
    res = mc.price(S0, K0, T0, R0, 0.2, 0.0, "call", n_paths=M, seed=seed, antithetic=True,
                   control_variate=False)
    z = np.random.default_rng(seed).standard_normal(M // 2)
    growth = (R0 - 0.5 * 0.2**2) * T0
    leg = lambda zz: math.exp(-R0 * T0) * np.maximum(S0 * np.exp(growth + 0.2 * zz) - K0, 0.0)
    pairs = 0.5 * (leg(z) + leg(-z))
    assert res.diagnostics["n_effective"] == M // 2
    assert_close(res.price, pairs.mean(), rtol=1e-12, label="antithetic mean")
    assert_close(res.stderr, pairs.std(ddof=1) / math.sqrt(M // 2), rtol=1e-10,
                 label="antithetic SE from pair averages")
    pooled = np.concatenate([leg(z), leg(-z)]).std(ddof=1) / math.sqrt(M)
    assert pooled > 1.2 * res.stderr, (pooled, res.stderr)

    n_rep = 200
    for kind in ("european", "asian"):
        ests, ses = [], []
        for g in independent_seeds(n_rep, base=5 if kind == "european" else 6):
            if kind == "european":
                rr = mc.price(S0, K0, T0, R0, 0.2, 0.0, "call", n_paths=2000, seed=g,
                              antithetic=True, control_variate=False)
            else:
                rr = mc.asian_price(S0, K0, T0, R0, 0.2, 0.0, "call", n_fixings=12,
                                    n_paths=2000, seed=g, antithetic=True,
                                    control_variate=False)
            ests.append(rr.price), ses.append(rr.stderr)
        ratio = np.std(ests, ddof=1) / np.mean(ses)
        assert 0.8 <= ratio <= 1.2, f"{kind}: empirical sd / reported SE = {ratio:.3f}"


# =========================================================================== #6
@pytest.mark.crossval
def test_bug_06_mc_labels_match_the_sampling_scheme():
    """#6 (732jhy): docstrings said Euler, the code sampled exactly. Lesson: know (and label)
    exact vs Euler. dlab's GBM engines say ``exact``, and the label is checked against behaviour:
    a single terminal draw is unbiased even at T = 5, sigma = 80% (where a one-step Euler draw,
    run inline on fresh normals as a negative control, is biased by more than 5 SE), and the
    two-fixing geometric Asian path is exact. Heston MC is labelled full-truncation Euler and the
    Merton MC exact-terminal."""
    T, sig = 5.0, 0.8
    seeds = independent_seeds(3, base=6)
    est, se, ref = [], [], []
    for right, g in zip(("call", "put"), seeds[:2]):
        res = mc.price(S0, K0, T, R0, sig, 0.0, right, n_paths=200_000, antithetic=False,
                       control_variate=False, seed=g)
        assert res.diagnostics["sampling"] == "exact_gbm_terminal"
        est.append(res.price), se.append(res.stderr), ref.append(float(_bs(S0, K0, T, R0, sig,
                                                                         0.0, right)))
    geo = mc.asian_price(S0, K0, T, R0, sig, 0.0, "call", average="geometric", n_fixings=2,
                         n_paths=200_000, antithetic=False, seed=seeds[2])
    est.append(geo.price), se.append(geo.stderr)
    ref.append(_geo_asian(S0, K0, T, R0, sig, 0.0, "call", 2))
    assert_mc_within(np.array(est), np.array(se), np.array(ref), n_tests=3,
                     label="exact GBM sampling")

    # negative control: one Euler step S_T = S (1 + r T + sigma sqrt(T) Z) on fresh normals
    zz = np.random.default_rng(66).standard_normal(200_000)
    pay = math.exp(-R0 * T) * np.maximum(S0 * (1.0 + R0 * T + sig * math.sqrt(T) * zz) - K0, 0.0)
    z_euler = abs(pay.mean() - ref[0]) / (pay.std(ddof=1) / math.sqrt(zz.size))
    assert z_euler > 5.0, f"one-step Euler unexpectedly unbiased (z = {z_euler:.1f})"

    hm = heston.price_mc(S0, K0, 1.0, R0, 0.0, "call", **_HK, v0=0.04, n_paths=2000,
                         n_steps=16, seed=1)
    assert hm.diagnostics["scheme"] == "full_truncation_euler"
    jm = merton.price_mc(S0, K0, 1.0, R0, 0.2, 0.0, "call", lam=0.5, mu_j=-0.1, delta=0.15,
                         n_paths=2000, seed=1)
    assert jm.diagnostics["sampling"] == "exact_terminal"


# =========================================================================== #7
_KS7 = np.array([80.0, 90.0, 100.0, 110.0, 125.0])


@pytest.mark.crossval
@pytest.mark.parametrize("sigma,T,atol,rtol", [
    (0.01, 1.0, 1e-4, 0.0),     # sigma sqrt T = 0.01
    (0.02, 0.25, 2e-3, 0.0),    # sigma sqrt T = 0.01, short-dated
    (2.0, 1.0, 1e-3, 1e-3),     # sigma sqrt T = 2
])
def test_bug_07_fdm_grid_sized_in_sigma_sqrt_t(sigma, T, atol, rtol):
    """#7 (732jhy FDM): dx hard-coded as 1/(2N+1), ignoring sigma and T, so the domain could be far
    too small. Lesson: size the grid in units of sigma sqrt(T). dlab's half-width L is at least
    5 sigma sqrt(T) and covers every strike plus 3 sigma sqrt(T) (read back from ``dx``); prices
    match the closed form at very low and very high total vol for calls and puts; and the error
    falls at order >= ~2 under refinement (CN), so what remains is discretization, not
    truncation."""
    vs = sigma * math.sqrt(T)
    for right in ("call", "put"):
        ref = _bs(S0, _KS7, T, R0, sigma, 0.0, right)
        errs, dxs = [], []
        for ns, nt in ((101, 50), (201, 100), (401, 200)):
            res = fdm.price(S0, _KS7, T, R0, sigma, 0.0, right, n_space=ns, n_time=nt)
            half = res.diagnostics["dx"] * (ns - 1) / 2.0
            assert half >= 5.0 * vs * (1.0 - 1e-12)
            assert half >= (np.max(np.abs(np.log(_KS7 / S0))) + 3.0 * vs) * (1.0 - 1e-12)
            px = np.asarray(res.price)
            if ns == 401:
                assert_close(px, ref, atol=atol, rtol=rtol, label=f"FDM sigma={sigma} {right}")
            errs.append(np.max(np.abs(px - ref))), dxs.append(res.diagnostics["dx"])
        # A domain-truncation floor would flatten this slope toward 0. Measured 2.0 (sigma = 2,
        # 0.02) and ~3 at sigma = 0.01, where the coarsest grid is still pre-asymptotic.
        slope = loglog_slope(dxs, errs)
        assert slope >= 1.7, f"sigma={sigma} {right}: error order {slope:.2f}"


# =========================================================================== #8
@pytest.mark.crossval
@pytest.mark.parametrize("right,S,r,sign", [("call", 100.0, 0.05, -1.0),
                                            ("put", 60.0, 0.10, +1.0)])
def test_bug_08_fdm_theta_has_the_trading_sign(right, S, r, sign):
    """#8 (732jhy FDM): theta returned as +dV/dT. Lesson: fix sign conventions at the API
    boundary. FDM theta is dV/dt = -dV/dT per calendar year (conventions §2, ERRATA BS-03): an ATM
    call decays (theta < 0); a deep-ITM European put at r = 10% legitimately gains (theta > 0).
    Checked against the closed-form theta and against -dV/dT of the FDM's own price. The step
    h = 0.02 T is deliberately wide: the grid rescales with T, so an off-node strike carries an
    O(dx^2) kink error that oscillates in T (finite_difference limitations) and a narrow step
    would difference that noise."""
    T = 1.0
    th = float(fdm.price(S, K0, T, r, SIG0, 0.0, right, greeks=True).greeks.theta)
    assert np.sign(th) == sign, th
    assert_close(th, _bs_theta(S, K0, T, r, SIG0, 0.0, right), atol=2e-3, label="vs closed form")
    h = 2e-2 * T
    fd = -(_px(fdm.price(S, K0, T + h, r, SIG0, 0.0, right))
           - _px(fdm.price(S, K0, T - h, r, SIG0, 0.0, right))) / (2.0 * h)
    assert_close(th, fd, atol=2e-3, label="vs -dV/dT of the FDM price")


# =========================================================================== #9
def _const_v0_heston_mc(S, K, T, r, kappa, theta, xi, rho, v0, n_paths, n_steps, rng):
    """NEGATIVE CONTROL (reference bug #9): the asset leg diffuses with sqrt(v0), not sqrt(v_t)."""
    dt = T / n_steps
    x = np.full(n_paths, math.log(S))
    v = np.full(n_paths, v0)
    for _ in range(n_steps):
        vp = np.maximum(v, 0.0)
        zs = rng.standard_normal(n_paths)
        zv = rho * zs + math.sqrt(1.0 - rho**2) * rng.standard_normal(n_paths)
        x = x + (r - 0.5 * v0) * dt + math.sqrt(v0 * dt) * zs      # <- the bug
        v = v + kappa * (theta - vp) * dt + xi * np.sqrt(vp * dt) * zv
    pay = math.exp(-r * T) * np.maximum(np.exp(x)[:, None] - K[None, :], 0.0)
    return pay.mean(axis=0), pay.std(axis=0, ddof=1) / math.sqrt(n_paths)


@pytest.mark.crossval
def test_bug_09_heston_mc_asset_leg_uses_v_t():
    """#9 (732jhy Heston MC): the asset diffused with sqrt(V0), so the variance path never drove
    the asset. Lesson: cross-validate MC against the closed form. With v0 = 0.01 far below
    theta = 0.09, dlab's MC agrees with the (independently oracle-tested) CF price, while the
    constant-v0 scheme run here on the same budget misses by tens of standard errors.
    The bias budget abs_floor = 0.03 covers full-truncation Euler at dt = 0.01 (measured
    |MC - CF| <= 0.01 here)."""
    K = np.array([90.0, 100.0, 110.0])
    T, r = 1.0, 0.03
    p = dict(kappa=2.0, theta=0.09, xi=0.3, rho=-0.5, v0=0.01)
    cf = np.asarray(heston.price(S0, K, T, r, 0.0, "call", **p).price)
    g1, g2 = independent_seeds(2, base=9)
    good = heston.price_mc(S0, K, T, r, 0.0, "call", **p, n_paths=40_000, n_steps=100, seed=g1)
    assert_mc_within(good.price, good.stderr, cf, n_tests=3, abs_floor=0.03,
                     label="Heston MC (v_t) vs CF")
    bad, bad_se = _const_v0_heston_mc(S0, K, T, r, **p, n_paths=40_000, n_steps=100, rng=g2)
    assert np.min(np.abs(bad - cf) / bad_se) > 20.0, (bad, cf)


# =========================================================================== #10
@pytest.mark.invariant
def test_bug_10_heston_mc_no_nan_when_feller_is_violated():
    """#10 (732jhy Heston MC): naive Euler on the CIR variance goes negative and sqrt makes NaN.
    Lesson: full truncation (or QE), not naive Euler. With 2 kappa theta = 0.08 < xi^2 = 1 the
    variance does go negative (the reported fraction is > 0), yet the price and SE are finite,
    inside the rational bounds, flagged by a Feller warning and close to the CF price. The
    untruncated scheme on the same normals (negative control) produces NaN.
    The bias budget abs_floor = 0.1 is the documented full-truncation Euler bias under Feller
    violation (measured 0.04-0.08 here at 100 steps; heston.price_mc docstring)."""
    K = np.array([90.0, 100.0, 110.0])
    T, r = 1.0, 0.03
    p = dict(kappa=1.0, theta=0.04, xi=1.0, rho=-0.7, v0=0.04)
    res = heston.price_mc(S0, K, T, r, 0.0, "call", **p, n_paths=40_000, n_steps=100, seed=10)
    px, se = np.asarray(res.price), np.asarray(res.stderr)
    assert np.all(np.isfinite(px)) and np.all(np.isfinite(se)) and np.all(se > 0)
    assert res.diagnostics["feller_satisfied"] is False
    assert any("Feller" in w for w in res.diagnostics["warnings"])
    assert res.diagnostics["mean_negative_variance_fraction"] > 0.0
    assert np.all(px >= np.maximum(S0 - K * math.exp(-r * T), 0.0)) and np.all(px <= S0)
    cf = np.asarray(heston.price(S0, K, T, r, 0.0, "call", **p).price)
    assert_mc_within(px, se, cf, n_tests=3, abs_floor=0.1, label="Feller-violated MC vs CF")

    # negative control: naive Euler, sqrt of the raw (possibly negative) variance
    rng = np.random.default_rng(10)
    dt = T / 100
    x, v = np.full(10_000, math.log(S0)), np.full(10_000, p["v0"])
    with np.errstate(invalid="ignore"):
        for _ in range(100):
            zs, zp = rng.standard_normal(10_000), rng.standard_normal(10_000)
            zv = p["rho"] * zs + math.sqrt(1 - p["rho"] ** 2) * zp
            x = x + (r - 0.5 * v) * dt + np.sqrt(v * dt) * zs
            v = v + p["kappa"] * (p["theta"] - v) * dt + p["xi"] * np.sqrt(v * dt) * zv
    assert np.isnan(x).any(), "naive Euler should have produced NaN paths"


# =========================================================================== #11
def _baw_q12(T, r, q, sigma):
    """BAW (1987) quadratic roots (q1 < 0 < q2) with M/K(T) = (2/sigma^2) r/(1 - e^{-rT})."""
    N = 2.0 * (r - q) / sigma**2
    MK = (2.0 / sigma**2) * r / (1.0 - math.exp(-r * T))
    disc = math.sqrt((N - 1.0) ** 2 + 4.0 * MK)
    return 0.5 * (-(N - 1.0) - disc), 0.5 * (-(N - 1.0) + disc)


@pytest.mark.invariant
@pytest.mark.parametrize("right", ["call", "put"])
def test_bug_11_baw_critical_price_value_matching_and_smooth_pasting(right):
    """#11 (rwev BAW gist): the Newton slope used the CDF where the PDF belongs. Lesson: wrong
    derivatives hide behind eventual convergence, so check the root, not the iteration count.
    The reported critical price satisfies the BAW value-matching equation written here
    independently (|residual| <= 1e-9 K); dlab's price function is continuous at the boundary
    (value matching) and its one-sided slope there is +1 (call) / -1 (put) (smooth pasting).
    Newton converged without the bracket fallback."""
    T, r, q, sig = 1.0, 0.05, 0.04, 0.25
    res = apx.price(S0, K0, T, r, sig, q, right, method="baw")
    sb = res.diagnostics["exercise_boundary"]
    assert res.diagnostics["boundary_solver"] == "newton"
    q1, q2 = _baw_q12(T, r, q, sig)
    v = sig * math.sqrt(T)
    d1 = (math.log(sb / K0) + (r - q) * T) / v + 0.5 * v
    eu = float(_bs(sb, K0, T, r, sig, q, right))
    if right == "call":
        assert sb > K0
        resid = (sb - K0) - (eu + (1.0 - math.exp(-q * T) * norm.cdf(d1)) * sb / q2)
        w = 1.0
    else:
        assert 0.0 < sb < K0
        resid = (K0 - sb) - (eu - (1.0 - math.exp(-q * T) * norm.cdf(-d1)) * sb / q1)
        w = -1.0
    assert abs(resid) <= 1e-9 * K0, f"value-matching residual {resid:.3e}"

    def f(s):
        return _px(apx.price(s, K0, T, r, sig, q, right, method="baw"))

    # value matching: continuation value meets intrinsic at the boundary
    assert_close(f(sb * (1.0 - w * 1e-7)), w * (sb * (1.0 - w * 1e-7) - K0), atol=1e-8 * K0,
                 label="value matching")
    # smooth pasting: second-order one-sided slope from the continuation side
    h = 1e-4 * sb
    slope = w * (3.0 * f(sb) - 4.0 * f(sb - w * h) + f(sb - 2.0 * w * h)) / (2.0 * h)
    assert_close(slope, w, atol=1e-6, label="smooth pasting")


# =========================================================================== #12
_SCALE_ENGINES = {
    "baw": lambda s, k: apx.price(s, k, 1.0, 0.05, 0.25, 0.04, "put", method="baw", greeks=True),
    "bjs": lambda s, k: apx.price(s, k, 1.0, 0.05, 0.25, 0.04, "put", method="bjs", greeks=True),
    "binomial_crr": lambda s, k: binomial.price(s, k, 1.0, 0.05, 0.25, 0.04, "put",
                                                style="american", steps=201, greeks=True),
    "binomial_lr": lambda s, k: binomial.price(s, k, 1.0, 0.05, 0.25, 0.04, "put",
                                               style="american", steps=201, method="lr",
                                               greeks=True),
    "finite_difference": lambda s, k: fdm.price(s, k, 1.0, 0.05, 0.25, 0.04, "put",
                                                style="american", n_space=201, n_time=100,
                                                greeks=True),
    "heston": lambda s, k: heston.price(s, k, 1.0, 0.05, 0.04, "put", kappa=2.0, theta=0.06,
                                        xi=0.5, rho=-0.7, v0=0.06, greeks=True),
    "merton": lambda s, k: merton.price(s, k, 1.0, 0.05, 0.25, 0.04, "put", lam=0.5, mu_j=-0.1,
                                        delta=0.15, greeks=True),
    "monte_carlo": lambda s, k: mc.price(s, k, 1.0, 0.05, 0.25, 0.04, "put", n_paths=20_000,
                                         seed=12, greeks=True),
}


@pytest.mark.invariant
@pytest.mark.parametrize("engine", sorted(_SCALE_ENGINES))
def test_bug_12_greeks_homogeneous_under_scaling(engine):
    """#12 (rwev BAW gist): an absolute bump dS = 0.001 is noise on high-priced underlyings.
    Lesson: relative bumps, central differences. Prices are homogeneous of degree 1 in (S, K),
    so scaling both by 1000 must scale price, vega, theta, rho by 1000, gamma by 1/1000 and leave
    delta unchanged, to rounding (rtol 1e-6; measured <= 3e-8 for the bumped Greeks).
    For BAW, a negative control computes gamma with the gist's absolute dS = 0.001 at S ~ 1e5
    and finds O(1) relative errors, while dlab's relative bump is within 1e-6 of a Richardson-
    extrapolated relative central difference of the BAW PRICE (measured <= 2.5e-8). The control
    uses an American put with r > 0, which is never on the European gate (ERRATA ME-26), so the
    engine's bump stencil is exercised; the Phase 1 gate made the earlier q = 0 call exactly
    European, where the check passed trivially on the closed form."""
    lam = 1000.0
    f = _SCALE_ENGINES[engine]
    a, b = f(100.0, 110.0), f(100.0 * lam, 110.0 * lam)
    ga, gb = a.greeks, b.greeks
    assert_close(_px(b) / lam, _px(a), rtol=1e-9, label=f"{engine} price")
    assert_close(gb.delta, ga.delta, rtol=1e-6, atol=1e-12, label=f"{engine} delta")
    assert_close(gb.gamma * lam, ga.gamma, rtol=1e-6, label=f"{engine} gamma")
    for name in ("vega", "theta", "rho"):
        assert_close(getattr(gb, name) / lam, getattr(ga, name), rtol=1e-6,
                     label=f"{engine} {name}")

    if engine == "baw":  # r > 0 put: never European-gated, so the bump stencil is exercised
        errs_abs, errs_rel = [], []
        for s0 in (95.0, 100.0, 105.0, 110.0, 120.0):
            s, k = s0 * lam, 100.0 * lam
            px = lambda x: _px(apx.price(x, k, 1.0, 0.05, 0.25, 0.0, "put", method="baw"))

            def fd_gamma(h):
                return (px(s + h) - 2.0 * px(s) + px(s - h)) / h**2

            truth = (4.0 * fd_gamma(5e-4 * s) - fd_gamma(1e-3 * s)) / 3.0  # Richardson, O(h^4)
            g_abs = fd_gamma(1e-3)  # the gist's absolute bump
            g_rel = float(apx.price(s, k, 1.0, 0.05, 0.25, 0.0, "put", method="baw",
                                    greeks=True).greeks.gamma)
            errs_abs.append(abs(g_abs / truth - 1.0)), errs_rel.append(abs(g_rel / truth - 1.0))
        assert max(errs_rel) < 1e-6, errs_rel
        assert max(errs_abs) > 0.1, f"absolute-bump gamma unexpectedly accurate: {errs_abs}"


# =========================================================================== #13
@pytest.mark.crossval
def test_bug_13_merton_parameterizations_are_explicit():
    """#13 (CodeArmo Merton): ``m`` was the log-jump mean in the simulator but the jump
    multiplier in the closed form. Lesson: name parameterizations explicitly and convert with
    functions. dlab's API takes mu_j everywhere; ``m_from_mu_j`` / ``mu_j_from_m`` round-trip;
    the diagnostics echo m = exp(mu_j + delta^2/2); the series (checked against an independent
    scipy Poisson mixture) and the exact-terminal MC agree when both get mu_j. Negative control:
    feeding m where mu_j belongs moves the series price by many MC standard errors."""
    for mu_j in (-0.3, -0.05, 0.0, 0.2):
        for d in (0.0, 0.1, 0.4):
            m = merton.m_from_mu_j(mu_j, d)
            assert_close(m, math.exp(mu_j + 0.5 * d * d), rtol=1e-15, label="m(mu_j)")
            assert_close(merton.mu_j_from_m(m, d), mu_j, atol=1e-15, label="mu_j(m(mu_j))")
    for m in (0.5, 0.95, 1.0, 1.3):
        assert_close(merton.m_from_mu_j(merton.mu_j_from_m(m, 0.2), 0.2), m, rtol=1e-15,
                     label="m(mu_j(m))")

    K = np.array([80.0, 100.0, 120.0])
    T, r, sig, q = 0.75, 0.05, 0.2, 0.01
    jp = dict(lam=1.0, mu_j=-0.15, delta=0.25)
    ser = merton.price(S0, K, T, r, sig, q, "call", **jp)
    assert_close(ser.diagnostics["mean_gross_jump_m"], math.exp(-0.15 + 0.5 * 0.25**2),
                 rtol=1e-15, label="diagnostics echo m")
    mix = np.array([_merton_mixture(S0, k, T, r, sig, q, **jp) for k in K])
    assert_close(ser.price, mix, rtol=1e-10, atol=1e-12 * S0, label="series vs scipy mixture")
    sim = merton.price_mc(S0, K, T, r, sig, q, "call", **jp, n_paths=400_000, seed=13)
    assert_mc_within(ser.price, sim.stderr, sim.price, n_tests=3, label="series vs MC (mu_j)")

    wrong = np.asarray(merton.price(S0, K, T, r, sig, q, "call", lam=1.0,
                                    mu_j=merton.m_from_mu_j(-0.15, 0.25), delta=0.25).price)
    assert np.min(np.abs(wrong - np.asarray(sim.price)) / np.asarray(sim.stderr)) > 10.0


# =========================================================================== #14
def _code_only(text: str) -> str:
    """Source with comments and string literals removed (prose may mention banned APIs)."""
    toks = [t.string for t in tokenize.generate_tokens(io.StringIO(text).readline)
            if t.type not in (tokenize.COMMENT, tokenize.STRING)]
    return " ".join(toks).replace(" . ", ".")


@pytest.mark.invariant
@pytest.mark.crossval
def test_bug_14_no_np_math_and_merton_weights_at_large_lambda():
    """#14 (CodeArmo Merton): ``np.math.factorial`` (removed in NumPy 2.0) and a fixed 40-term
    truncation. Lessons: no version-fragile APIs; stable Poisson weights with an adaptive,
    mass-checked window. (a) No library module uses np.math / numpy.math or a factorial (code
    tokens only, docstrings excluded). (b) At lam'T = 1000 (where e^{-lam'T} underflows to 0) and
    lam'T ~ 500 the series matches an independent scipy-weighted mixture, the window adapts
    (n_terms grows far beyond 40 and the old 400 cap), and the captured mass is >= 1 - 1e-12."""
    root = pathlib.Path(dlab.__file__).parent
    pat = re.compile(r"\bnp\.math\b|\bnumpy\.math\b|\bfactorial\b")
    offenders = [p.relative_to(root).as_posix() for p in sorted(root.rglob("*.py"))
                 if "tests" not in p.relative_to(root).parts
                 and pat.search(_code_only(p.read_text(encoding="utf-8")))]
    assert not offenders, offenders

    n_terms = {}
    for lam, dlt in ((1.0, 0.03), (500.0, 0.05), (1000.0, 0.03)):
        res = merton.price(S0, K0, 1.0, 0.02, 0.2, 0.0, "call", lam=lam, mu_j=0.0, delta=dlt)
        ref = _merton_mixture(S0, K0, 1.0, 0.02, 0.2, 0.0, lam, 0.0, dlt)
        assert_close(res.price, ref, rtol=1e-9, label=f"Merton lam={lam}")
        d = res.diagnostics
        assert d["poisson_mass_captured"] >= 1.0 - 1e-12 and "truncation_warning" not in d
        lo, hi = d["k_window"]
        lpt = d["lam_prime_T"]
        assert lo <= max(0.0, lpt - 10.0 * math.sqrt(lpt))
        assert hi >= lpt + 10.0 * math.sqrt(lpt)
        n_terms[lam] = d["n_terms"]
    assert n_terms[1.0] < 100 < 400 < n_terms[1000.0]
    assert_close(merton.price(S0, K0, 1.0, 0.02, 0.2, 0.0, "call", lam=1000.0, mu_j=0.0,
                              delta=0.03).price, 37.84711789, atol=1e-7,
                 label="lam'T = 1000 Lewis-Fourier anchor (pricing/test_merton_mc.py)")


# =========================================================================== #15
def test_bug_15_calibration_in_iv_space():
    """#15 (CodeArmo Merton): a single-expiry, ITM-heavy price-space calibration pins sigma* down
    poorly. Lesson (ERRATA MS-34; Phase 7 contract FT7): the cure is the quote DESIGN (IV space,
    vega-weighted, multi-expiry OTM), not the residual space: under iid price noise unweighted price
    LS is the efficient estimator for its own design, and IV space on the same single-expiry ITM
    quotes does not fix it.

    Deterministic check (no seeded "implausible" fit): sandwich SE(sigma) under declared iid noise
    at Merton sigma .15, lam .5, mu_J -.10, delta .15 through ``dlab.calibration.merton``'s spec and
    the harness's ``identifiability``: single expiry T .25 calls K 60..105 (price space, unit
    weights) vs the 27 multi-expiry OTM quotes (IV space, vega weights) is >= 2x worse under both
    tick price noise (0.0062 vs 0.0028) and 1-vol-point IV noise (0.0637 vs 0.0180). References:
    the independent ``_p7_oracle.calib.bug15_sandwich`` (own series, own bisection IVs), rtol 1e-2.
    The seeded RMS study is tests/calibration/test_bug15.py (slow)."""
    from dlab.calibration.least_squares import CalibrationProblem, QuoteSet, identifiability
    from dlab.calibration.merton import merton_model
    from dlab.tests._p7_oracle import calib as oc

    truth = dict(zip(oc.MERTON_NAMES, oc.MERTON_SET_A))
    ref = oc.bug15_sandwich()

    def se_sigma(design, weights, space, noise_space, sd):
        qt = oc.merton_quotes(oc.MERTON_SET_A, design)
        q = QuoteSet.from_arrays(tau=design.tau, K=design.K, F=design.F, DF=design.DF,
                                 right=np.where(design.call, "call", "put"), iv=qt.iv, S=design.S,
                                 weights=weights)
        rep = identifiability(CalibrationProblem(quotes=q, model=merton_model(), space=space), truth,
                              noise_sd=sd, noise_space=noise_space)
        return rep.se["sigma"]

    for noise, sd in (("price", 0.05 / math.sqrt(12.0)), ("iv", 0.01)):
        single = se_sigma(oc.design_bug15_single(), "unit", "price", noise, sd)
        multi = se_sigma(oc.design_set_a(), "vega", "iv", noise, sd)
        single_iv = se_sigma(oc.design_bug15_single(), "vega", "iv", noise, sd)
        assert_close(single, ref[("single", "price_unit", noise)][0], rtol=1e-2, label=f"{noise} single")
        assert_close(multi, ref[("multi", "iv_vega", noise)][0], rtol=1e-2, label=f"{noise} multi")
        assert_close(single_iv, ref[("single", "iv_vega", noise)][0], rtol=1e-2, label=f"{noise} single IV")
        assert single >= 2.0 * multi, (noise, single, multi)          # the design, not the space
        assert single_iv >= 2.0 * multi, (noise, single_iv, multi)    # IV space alone does not fix it
