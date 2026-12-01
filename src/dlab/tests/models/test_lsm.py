"""Validation of ``dlab.models.lsm`` (Longstaff-Schwartz least-squares Monte Carlo, catalog MS.C23).

Goldens never come from the code under test:
- Black-Scholes closed form (scipy.stats.norm, written here) for the European limit;
- the CRR lattice of ``dlab.tests._m04_oracle.lsm_lattice`` (own backward induction, imports nothing from
  dlab) for the Bermudan (50 dates per year) and American values and lattice Greeks;
- a direct numpy re-computation of the discounted-payoff mean from the same normals;
- explicit deterministic formulas (sigma = 0, T = 0, S = 0);
- scipy.special.eval_laguerre for the weighted Laguerre basis.

Longstaff-Schwartz (2001) Table 1: the printed finite-difference column is used only after the oracle
lattice reproduces it (``test_table1_printed_fd_column_confirmed_by_lattice``). The lattice shows that the
printed column is the 50-dates-per-year Bermudan value (|printed - Bermudan| <= 0.006, whereas the
continuous American put is 0.003-0.009 higher), so the LSM estimator is compared with the Bermudan lattice.

Known bias, documented in the module: the out-of-sample estimator is low-biased (a fixed stopping rule is
feasible). Measured on the 20 Table 1 cells at 100,000 antithetic paths, degree 3: mean -0.007, worst
-0.016 against the Bermudan lattice. Tests therefore assert the one-sided bound est <= truth + z SE and
truth - est <= z SE + LOW_BIAS_BUDGET (0.02).
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import eval_laguerre
from scipy.stats import norm

from dlab.models import lsm
from dlab.tests._helpers import assert_close, assert_mc_within, bonferroni_z
from dlab.tests._m04_oracle import lsm_lattice as L

K0, R0 = 40.0, 0.06
LOW_BIAS_BUDGET = 0.02   # measured worst low bias 0.016 (module docstring)

# Longstaff and Schwartz (2001), Table 1, finite-difference column (S, sigma, T) -> value
TABLE1_FD = {
    (36, .2, 1): 4.478, (36, .2, 2): 4.840, (36, .4, 1): 7.101, (36, .4, 2): 8.508,
    (38, .2, 1): 3.250, (38, .2, 2): 3.745, (38, .4, 1): 6.148, (38, .4, 2): 7.670,
    (40, .2, 1): 2.314, (40, .2, 2): 2.885, (40, .4, 1): 5.312, (40, .4, 2): 6.920,
    (42, .2, 1): 1.617, (42, .2, 2): 2.212, (42, .4, 1): 4.582, (42, .4, 2): 6.248,
    (44, .2, 1): 1.110, (44, .2, 2): 1.690, (44, .4, 1): 3.948, (44, .4, 2): 5.647,
}


def bs_price(S, K, T, r, sigma, q=0.0, right="call"):
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if right == "call":
        return S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * math.exp(-q * T) * norm.cdf(-d1)


def assert_low_biased(est, se, truth, *, n_tests=1, budget=LOW_BIAS_BUDGET, label=""):
    """est <= truth + z se (no high bias) and truth - est <= z se + budget (bounded low bias)."""
    z = bonferroni_z(n_tests)
    est, se, truth = (np.asarray(x, dtype=float) for x in (est, se, truth))
    assert np.all(est <= truth + z * se), f"{label}: high bias {est - truth} (se {se})"
    assert np.all(truth - est <= z * se + budget), f"{label}: low bias {truth - est} (se {se})"


# --------------------------------------------------------------------------------------------------
# oracle self-checks
# --------------------------------------------------------------------------------------------------

def test_oracle_lattice_self_check():
    eu = L.crr_price(40, 40, 1, R0, .2, right="put", steps=2000, exercise_every=0)
    assert_close(eu, bs_price(40, 40, 1, R0, .2, right="put"), atol=2e-3)
    one = L.crr_price(36, 40, 1, R0, .2, right="put", steps=2000, exercise_every=2000)
    assert_close(one, bs_price(36, 40, 1, R0, .2, right="put"), atol=2e-3)  # only exercise at T
    berm = L.bermudan_price(36, 40, 1, R0, .2, n_dates=50, per_date=40)
    amer = L.american_price(36, 40, 1, R0, .2, steps=2000)
    assert eu < berm < amer


@pytest.mark.slow
@pytest.mark.replication
def test_table1_printed_fd_column_confirmed_by_lattice():
    """Approximate replication: the printed FD values equal the 50-per-year Bermudan lattice to 0.006 and
    sit below the continuous American lattice (so they are Bermudan values)."""
    berm = np.array([L.bermudan_price(S, K0, T, R0, s, n_dates=50 * T, per_date=50)
                     for (S, s, T) in TABLE1_FD])
    amer = np.array([L.american_price(S, K0, T, R0, s, steps=3000) for (S, s, T) in TABLE1_FD])
    printed = np.array(list(TABLE1_FD.values()))
    assert_close(printed, berm, atol=7e-3, label="printed FD vs Bermudan lattice")
    assert np.mean(amer - printed) > 3e-3        # American is clearly higher on average
    assert np.all(berm < amer)


# --------------------------------------------------------------------------------------------------
# European limit
# --------------------------------------------------------------------------------------------------

def test_european_within_band_of_black_scholes():
    cells = [(36, "put"), (44, "put"), (36, "call"), (44, "call")]
    est, se, truth = [], [], []
    for i, (S, right) in enumerate(cells):
        res = lsm.price(S, K0, 1.0, R0, .3, q=.02, right=right, style="european",
                        n_paths=40_000, n_steps=5, seed=100 + i)
        est.append(res.price)
        se.append(res.stderr)
        truth.append(bs_price(S, K0, 1.0, R0, .3, .02, right))
        assert res.diagnostics["estimator"] == "discounted_payoff_mc"
    assert_mc_within(est, se, truth, n_tests=len(cells), label="european vs BS")


def test_european_equals_discounted_payoff_mc_on_the_same_normals():
    S, T, sig, q, M, seed = 38.0, 0.75, 0.25, 0.01, 10_000, 7
    res = lsm.price(S, K0, T, R0, sig, q, right="put", style="european", n_paths=M, n_steps=1,
                    antithetic=False, seed=seed)
    Z = np.random.default_rng(seed).standard_normal((M, 1))[:, 0]
    ST = S * np.exp((R0 - q - 0.5 * sig**2) * T + sig * math.sqrt(T) * Z)
    pay = math.exp(-R0 * T) * np.maximum(K0 - ST, 0.0)
    assert_close(res.price, pay.mean(), rtol=1e-12)
    assert_close(res.stderr, pay.std(ddof=1) / math.sqrt(M), rtol=1e-10)


def test_call_without_dividends_equals_european():
    kw = dict(n_paths=20_000, n_steps=20, seed=3)
    am = lsm.price(42, K0, 1.0, R0, .25, 0.0, right="call", style="american", **kw)
    eu = lsm.price(42, K0, 1.0, R0, .25, 0.0, right="call", style="european", **kw)
    assert "no_early_exercise" in am.diagnostics
    assert_close(am.price, eu.price, rtol=1e-12)
    assert_mc_within(am.price, am.stderr, bs_price(42, K0, 1.0, R0, .25, 0.0, "call"))


# --------------------------------------------------------------------------------------------------
# American / Bermudan against the lattice
# --------------------------------------------------------------------------------------------------

def test_american_put_against_lattice():
    cells = [(36, .2, 1.0), (40, .4, 1.0), (44, .2, 1.0)]
    est, se, berm, amer = [], [], [], []
    for i, (S, s, T) in enumerate(cells):
        res = lsm.price(S, K0, T, R0, s, n_paths=50_000, n_steps=50, seed=200 + i)
        est.append(res.price)
        se.append(res.stderr)
        berm.append(L.bermudan_price(S, K0, T, R0, s, n_dates=50, per_date=40))
        amer.append(L.american_price(S, K0, T, R0, s, steps=2000))
    assert_low_biased(est, se, berm, n_tests=3, label="LSM vs Bermudan lattice")
    assert_low_biased(est, se, amer, n_tests=3, budget=LOW_BIAS_BUDGET + 0.01,
                      label="LSM vs American lattice")


def test_bermudan_style_matches_bermudan_lattice():
    res = lsm.price(38, K0, 1.0, R0, .3, style="bermudan", n_paths=40_000, n_steps=10, seed=11)
    ref = L.bermudan_price(38, K0, 1.0, R0, .3, n_dates=10, per_date=200)
    assert_low_biased(res.price, res.stderr, ref, label="bermudan 10 dates")
    assert "exercised_at_t0" not in res.diagnostics


def test_american_call_with_dividends_against_lattice():
    S, T, s, q = 44.0, 1.0, .3, .08
    res = lsm.price(S, K0, T, R0, s, q, right="call", n_paths=50_000, n_steps=50, seed=12)
    ref = L.bermudan_price(S, K0, T, R0, s, q, right="call", n_dates=50, per_date=40)
    assert ref > bs_price(S, K0, T, R0, s, q, "call") + 0.05   # early exercise matters here
    assert_low_biased(res.price, res.stderr, ref, label="call q=8%")


@pytest.mark.parametrize("basis", lsm.BASES)
def test_every_basis_prices_the_put(basis):
    res = lsm.price(36, K0, 1.0, R0, .2, basis=basis, n_paths=30_000, n_steps=25, seed=300)
    ref = L.bermudan_price(36, K0, 1.0, R0, .2, n_dates=25, per_date=80)
    assert_low_biased(res.price, res.stderr, ref, n_tests=3, label=basis)
    assert res.diagnostics["regression_rank_min"] == 4
    assert res.diagnostics["basis"] == basis


def test_out_of_sample_below_in_sample_on_average():
    """Small samples, a flexible basis: the in-sample price sees each path's future (high), the
    out-of-sample one uses a feasible rule (low)."""
    d = []
    for seed in range(30):
        r = lsm.price(36, K0, 1.0, R0, .2, n_paths=2000, n_steps=20, basis="monomial", degree=5,
                      seed=seed)
        assert_close(r.diagnostics["out_of_sample_price"], r.price, rtol=1e-15)
        d.append(r.diagnostics["in_sample_price"] - r.price)
    d = np.asarray(d)
    se = d.std(ddof=1) / math.sqrt(d.size)
    assert d.mean() > norm.ppf(0.99) * se, f"in - out = {d.mean():.4f} +/- {se:.4f}"


def test_in_sample_mode_reports_in_sample_estimator():
    r = lsm.price(36, K0, 1.0, R0, .2, n_paths=10_000, n_steps=20, out_of_sample=False, seed=5)
    assert r.diagnostics["estimator"] == "in_sample"
    assert_close(r.price, r.diagnostics["in_sample_price"], rtol=1e-14)
    assert "out_of_sample_price" not in r.diagnostics


@pytest.mark.slow
@pytest.mark.replication
def test_longstaff_schwartz_table1():
    """Approximate replication of LS (2001) Table 1 with the paper's settings (100,000 paths, antithetic,
    50 exercise dates per year, constant plus three weighted Laguerre polynomials), against the oracle
    Bermudan lattice (which reproduces the printed FD column, see the test above)."""
    est, se, berm = [], [], []
    for i, (S, s, T) in enumerate(TABLE1_FD):
        res = lsm.price(S, K0, T, R0, s, n_steps=50 * T, seed=1000 + i)
        est.append(res.price)
        se.append(res.stderr)
        berm.append(L.bermudan_price(S, K0, T, R0, s, n_dates=50 * T, per_date=50))
    est, se, berm = map(np.asarray, (est, se, berm))
    assert_low_biased(est, se, berm, n_tests=len(berm), label="Table 1")
    assert -0.015 < float(np.mean(est - berm)) < 0.005          # small average low bias
    printed = np.array(list(TABLE1_FD.values()))
    assert_low_biased(est, se, printed, n_tests=len(berm), budget=LOW_BIAS_BUDGET + 7e-3,
                      label="Table 1 vs printed FD")


# --------------------------------------------------------------------------------------------------
# Greeks
# --------------------------------------------------------------------------------------------------

def test_delta_gamma_against_lattice_differences():
    S, s, T = 38.0, .25, 1.0
    res = lsm.price(S, K0, T, R0, s, n_paths=50_000, n_steps=25, seed=21, greeks=True)
    g, ses = res.greeks, res.diagnostics["greeks_stderr"]

    def berm(x):
        return L.bermudan_price(x, K0, T, R0, s, n_dates=25, per_date=80)

    hd, hg = 0.01 * S, 0.05 * S
    delta_ref = (berm(S + hd) - berm(S - hd)) / (2 * hd)
    gamma_ref = (berm(S + hg) - 2 * berm(S) + berm(S - hg)) / hg**2
    # abs floors: the frozen rule's low bias (<= 0.02 in price) differenced over the bump
    assert_mc_within(g.delta, ses["delta"], delta_ref, n_tests=2, abs_floor=0.01, label="delta")
    assert_mc_within(g.gamma, ses["gamma"], gamma_ref, n_tests=2, abs_floor=0.005, label="gamma")
    assert g.vega is None and g.theta is None and g.rho is None
    assert set(res.diagnostics["greeks_method"]) == {"delta", "gamma"}


def test_american_greeks_apply_t0_exercise_at_the_bumped_spots():
    """Regression (review): just above the t = 0 exercise boundary a bumped spot S - h lies inside the
    exercise region, where the American value is the intrinsic value, not the frozen-rule continuation
    estimate. Reference: the oracle's 25-date Bermudan with t = 0 exercise, differenced with the same
    bumps (the reported price's definition)."""
    T, s, n = 1.0, .2, 25

    def ref(x):
        return max(K0 - x, L.bermudan_price(x, K0, T, R0, s, n_dates=n, per_date=80))

    est, se, truth, floors = [], [], [], []
    for i, S in enumerate((33.8, 34.4)):
        res = lsm.price(S, K0, T, R0, s, n_paths=60_000, n_steps=n, seed=400 + i, greeks=True)
        assert "exercised_at_t0" not in res.diagnostics
        hd, hg = 0.01 * S, 0.05 * S
        est += [res.greeks.delta, res.greeks.gamma]
        se += [res.diagnostics["greeks_stderr"]["delta"], res.diagnostics["greeks_stderr"]["gamma"]]
        truth += [(ref(S + hd) - ref(S - hd)) / (2 * hd),
                  (ref(S + hg) - 2 * ref(S) + ref(S - hg)) / hg**2]
        floors += [0.01, 0.005]
    for e, sd, t, f in zip(est, se, truth, floors):
        assert_mc_within(e, sd, t, n_tests=len(est), abs_floor=f, label="greeks near t0 boundary")


def test_overflow_gives_nan_and_diagnostic_not_an_exception():
    """Regression (review): unreachable numerics return NaN plus a diagnostic (no OverflowError from the
    discount factor, no LinAlgError from a non-finite regression, no RuntimeWarning)."""
    cases = [dict(S=36.0, K=K0, r=-800.0, right="put"), dict(S=36.0, K=K0, r=800.0, right="call"),
             dict(S=1e200, K=1e-100, r=R0, right="call", basis="monomial"),
             dict(S=1e200, K=1e-100, r=R0, right="call", basis="laguerre")]
    for c in cases:
        c = dict(c)
        S, K, r = c.pop("S"), c.pop("K"), c.pop("r")
        for style in ("bermudan", "european"):
            res = lsm.price(S, K, 1.0, r, .2, .1, style=style, n_paths=2000, n_steps=5, greeks=True,
                            **c)
            assert math.isnan(res.price) and math.isnan(res.stderr), (c, style, res.price)
            assert math.isnan(res.greeks.delta) and math.isnan(res.greeks.gamma)
            assert "non-finite" in res.diagnostics["error"]


def test_greeks_off_by_default():
    r = lsm.price(38, K0, 1.0, R0, .25, n_paths=2000, n_steps=5)
    assert r.greeks is None and "greeks_stderr" not in r.diagnostics


# --------------------------------------------------------------------------------------------------
# diagnostics, labels, reproducibility
# --------------------------------------------------------------------------------------------------

def test_result_labels_and_diagnostics():
    n = 20
    r = lsm.price(36, K0, 1.0, R0, .2, n_paths=20_000, n_steps=n, seed=9)
    d = r.diagnostics
    assert r.measure == "Q-model:lsm" and r.model_id == "lsm"
    assert isinstance(r.price, float) and isinstance(r.stderr, float) and r.stderr > 0
    assert d["regression_rank"].shape == (n,) and d["regression_rank"][-1] == -1
    assert np.all(d["regression_rank"][:-1] == 4)
    b = d["exercise_boundary"]
    assert b.shape == (n,) and d["exercise_times"].shape == (n,)
    assert_close(d["exercise_times"][-1], 1.0, rtol=1e-12)
    assert_close(b[-1], K0, rtol=1e-12)
    ok = b[~np.isnan(b)]
    assert np.all(ok <= K0) and np.all(ok > 25)
    assert np.nanmean(b[-6:-1]) > np.nanmean(b[:5])   # the put boundary rises toward K at expiry
    assert 0.0 < d["early_exercise_fraction"] < 1.0
    assert d["n_effective"] == 10_000


def test_reproducible_with_seed():
    kw = dict(n_paths=5000, n_steps=10)
    a = lsm.price(40, K0, 1.0, R0, .3, seed=42, **kw)
    b = lsm.price(40, K0, 1.0, R0, .3, seed=42, **kw)
    c = lsm.price(40, K0, 1.0, R0, .3, seed=43, **kw)
    assert_close(a.price, b.price, rtol=1e-15)
    assert abs(a.price - c.price) > 1e-9
    d = lsm.price(40, K0, 1.0, R0, .3, seed=np.random.default_rng(42), **kw)
    assert_close(d.price, a.price, rtol=1e-15)
    assert d.diagnostics["seed"] == "generator"
    e = lsm.price(40, K0, 1.0, R0, .3, seed=None, **kw)
    assert e.diagnostics["seed_drawn"] is True
    f = lsm.price(40, K0, 1.0, R0, .3, seed=e.diagnostics["seed"], **kw)
    assert_close(f.price, e.price, rtol=1e-15)


def test_deep_itm_american_put_exercises_now():
    r = lsm.price(10, K0, 1.0, .1, .1, n_paths=4000, n_steps=10, greeks=True)
    assert_close(r.price, 30.0, rtol=1e-12)
    assert r.diagnostics.get("exercised_at_t0") is True
    assert_close(r.greeks.delta, -1.0, rtol=1e-12)


# --------------------------------------------------------------------------------------------------
# basis
# --------------------------------------------------------------------------------------------------

def test_weighted_laguerre_basis_matches_scipy():
    x = np.linspace(0.3, 2.5, 11)
    A = lsm._design(x, "laguerre", 4, None)
    expect = np.column_stack([np.ones_like(x)] + [np.exp(-x / 2) * eval_laguerre(m, x)
                                                  for m in range(4)])
    assert_close(A, expect, rtol=1e-12, atol=1e-14)
    C = lsm._design(x, "chebyshev", 3, (0.3, 2.5))
    z = 2 * (x - 0.3) / 2.2 - 1
    assert_close(C, np.column_stack([np.ones_like(z), z, 2 * z**2 - 1, 4 * z**3 - 3 * z]),
                 rtol=1e-12, atol=1e-14)


# --------------------------------------------------------------------------------------------------
# deterministic cells and input policy
# --------------------------------------------------------------------------------------------------

def test_deterministic_cells():
    # T = 0: payoff
    for style in lsm.STYLES:
        r = lsm.price(36, K0, 0.0, R0, .2, style=style)
        assert_close(r.price, 4.0, rtol=1e-12)
        assert_close(r.stderr, 0.0, atol=1e-15)
        assert r.diagnostics["sampling"] == "deterministic_limit"
    # sigma = 0 put, r > 0: American exercises now (r K > q S); Bermudan at the first date
    am = lsm.price(36, K0, 1.0, R0, 0.0, style="american")
    assert_close(am.price, 4.0, rtol=1e-12)
    be = lsm.price(36, K0, 1.0, R0, 0.0, style="bermudan", n_steps=50, greeks=True)
    assert_close(be.price, K0 * math.exp(-R0 * 0.02) - 36, rtol=1e-12)
    assert_close(be.greeks.delta, -1.0, rtol=1e-12)
    eu = lsm.price(36, K0, 1.0, R0, 0.0, style="european")
    assert_close(eu.price, max(K0 * math.exp(-R0) - 36, 0.0), atol=1e-12)
    # S = 0 put: American exercises now (value K)
    assert_close(lsm.price(0.0, K0, 1.0, R0, .2).price, K0, rtol=1e-12)


def test_nan_input_gives_nan_and_diagnostic():
    r = lsm.price(float("nan"), K0, 1.0, R0, .2, greeks=True)
    assert math.isnan(r.price) and math.isnan(r.stderr) and math.isnan(r.greeks.delta)
    assert r.diagnostics["error"] == "NaN input"


@pytest.mark.parametrize("kw", [
    dict(S=-1.0), dict(K=0.0), dict(T=-0.1), dict(sigma=-0.2), dict(r=math.inf),
    dict(q=-math.inf), dict(S=np.array([36.0, 40.0])), dict(K=np.array([40.0])),
    dict(right="straddle"), dict(style="asian"), dict(basis="hermite"), dict(degree=0),
    dict(degree=13), dict(degree=2.5), dict(n_steps=0), dict(n_paths=3), dict(n_paths=1.5),
    dict(antithetic=1), dict(out_of_sample="yes"), dict(greeks=None), dict(seed=-1),
    dict(seed=1.0), dict(S="36"),
])
def test_input_policy_raises(kw):
    args = dict(S=36.0, K=K0, T=1.0, r=R0, sigma=.2)
    extra = {k: v for k, v in kw.items() if k not in args}
    args.update({k: v for k, v in kw.items() if k in args})
    with pytest.raises(ValueError):
        lsm.price(args["S"], args["K"], args["T"], args["r"], args["sigma"],
                  n_paths=extra.pop("n_paths", 1000), n_steps=extra.pop("n_steps", 5), **extra)


def test_signature_is_frozen_order():
    import inspect
    names = list(inspect.signature(lsm.price).parameters)
    assert names == ["S", "K", "T", "r", "sigma", "q", "right", "style", "n_paths", "n_steps",
                     "basis", "degree", "antithetic", "seed", "out_of_sample", "greeks"]
