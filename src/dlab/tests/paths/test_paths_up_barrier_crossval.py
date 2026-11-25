"""Up-and-out knock-out call by Monte Carlo against closed forms (review R1-PM-07; contract §2, V4;
catalog ME.C16, BA.C12; ERRATA ME-03, ME-21).

The up side of ``knock_out_call_mc`` was only checked by 0 < price < vanilla, and no test combined
barrier growth with q != 0 against a closed form. Oracles (in-test scipy, independent of dlab):

* Haug (2007) standard barrier, up-and-out call with K < H, no rebate: A - B + C - D with
  mu = (b - sigma^2/2)/sigma^2, b = r - q, x1 = ln(S/K)/v + (1 + mu) v,
  x2 = ln(S/H)/v + (1 + mu) v, y1 = ln(H^2/(S K))/v + (1 + mu) v, y2 = ln(H/S)/v + (1 + mu) v,
  v = sigma sqrt(T), phi = 1, eta = -1. It is cross-checked here against the
  reflection-principle quadrature
  e^{-rT} int_{ln(K/S)}^{h} (S e^x - K) [phi_v(x - nu T) - e^{2 nu h/sigma^2} phi_v(x - 2h - nu T)]
  dx, h = ln(H/S), nu = b - sigma^2/2 (joint law of a drifted Brownian motion and its maximum).
* Growth H(t) = H e^{g t}: S' = S e^{-g t} is GBM with carry b - g under a constant barrier H, and
  the payoff is e^{gT}(S'_T - K e^{-gT})^+, so price = UOC(S, K e^{-gT}, H, T, r - g, q, sigma)
  (exact; the bridge is exact for any n_steps because the barrier is log-linear in t).

Monte Carlo cells use independent seeds and one Bonferroni z over the cells of each test.
"""
from __future__ import annotations

import math

import pytest
from scipy import integrate
from scipy.special import ndtr

from dlab.models import paths as pe
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close, assert_mc_within, independent_seeds

# base 77_310 drew a -3.61 sigma sample in one 4e5-path cell (the same stream at 4e6 paths: -0.11
# sigma; 24 further independent cells within +/-1.75 sigma), so the fixed base was moved once
BASE = 77_330


def _haug_uoc(S, K, H, T, r, q, sigma):
    """Haug (2007) up-and-out call for K < H and S < H, rebate 0 (A - B + C - D); 0 otherwise."""
    if S >= H or K >= H:
        return 0.0
    b = r - q
    v = sigma * math.sqrt(T)
    mu = (b - 0.5 * sigma**2) / sigma**2
    x1 = math.log(S / K) / v + (1.0 + mu) * v
    x2 = math.log(S / H) / v + (1.0 + mu) * v
    y1 = math.log(H * H / (S * K)) / v + (1.0 + mu) * v
    y2 = math.log(H / S) / v + (1.0 + mu) * v
    fs, dk = S * math.exp((b - r) * T), K * math.exp(-r * T)
    hs = H / S
    A = fs * ndtr(x1) - dk * ndtr(x1 - v)
    B = fs * ndtr(x2) - dk * ndtr(x2 - v)
    C = fs * hs ** (2.0 * (mu + 1.0)) * ndtr(-y1) - dk * hs ** (2.0 * mu) * ndtr(-y1 + v)
    D = fs * hs ** (2.0 * (mu + 1.0)) * ndtr(-y2) - dk * hs ** (2.0 * mu) * ndtr(-y2 + v)
    return float(A - B + C - D)


def _reflection_uoc(S, K, H, T, r, q, sigma):
    """e^{-rT} E[(S_T - K)^+ 1{max S < H}] by quadrature over the reflection density."""
    nu = (r - q) - 0.5 * sigma**2
    v = sigma * math.sqrt(T)
    h = math.log(H / S)

    def phi(z):
        return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)

    def f(x):
        reflected = math.exp(2.0 * nu * h / sigma**2) * phi((x - 2.0 * h - nu * T) / v)
        return (S * math.exp(x) - K) * (phi((x - nu * T) / v) - reflected) / v

    val = integrate.quad(f, math.log(K / S), h, epsabs=1e-14, epsrel=1e-13, limit=400)[0]
    return math.exp(-r * T) * val


UP_CASES = [  # (S, K, H, T, r, q, sigma)
    (100.0, 100.0, 130.0, 0.5, 0.03, 0.0, 0.2),     # reviewer: Haug 4.329550
    (100.0, 95.0, 120.0, 1.0, 0.05, 0.02, 0.25),
]
GROWTH = dict(S=100.0, K=100.0, H=125.0, T=1.0, r=0.04, q=0.01, sigma=0.22, g=0.05)


def _growth_price(S, K, H, T, r, q, sigma, g):
    return _haug_uoc(S, K * math.exp(-g * T), H, T, r - g, q, sigma)


@pytest.mark.parametrize("case", UP_CASES + [(100.0, 90.0, 110.0, 0.25, 0.01, 0.04, 0.35),
                                               (100.0, 105.0, 140.0, 2.0, -0.01, 0.0, 0.15)])
def test_haug_up_and_out_matches_the_reflection_quadrature(case):
    """Validates the in-test oracle itself (two independent derivations)."""
    assert_close(_haug_uoc(*case), _reflection_uoc(*case), rtol=1e-9, atol=1e-12)
    S, K, _, T, r, q, sigma = case
    assert 0.0 < _haug_uoc(*case) < float(O.bs(S, K, T, r, sigma, q))


def test_reviewer_up_and_out_value():
    assert_close(_haug_uoc(*UP_CASES[0]), 4.329550, atol=5e-7)


@pytest.mark.crossval
def test_up_and_out_call_mc_vs_closed_form():
    """Bridge-weighted and sampled estimators on two up-and-out cases (4 cells, one z_B(4))."""
    seeds = independent_seeds(4, base=BASE)
    est, se, truth, i = [], [], [], 0
    for S, K, H, T, r, q, sigma in UP_CASES:
        exact = _haug_uoc(S, K, H, T, r, q, sigma)
        for estimator in ("weighted", "sampled"):
            res = pe.knock_out_call_mc(S, K, T, r, sigma, q, H=H, side="up", n_steps=8,
                                       n_paths=400_000, estimator=estimator, seed=seeds[i])
            assert res.measure == "Q" and res.model_id == f"paths:knock_out_call:bridge:{estimator}"
            est.append(res.price)
            se.append(res.stderr)
            truth.append(exact)
            i += 1
    assert_mc_within(est, se, truth, n_tests=4, label="up-and-out call vs Haug")


@pytest.mark.crossval
def test_up_and_out_with_growth_and_dividend_yield():
    """H(t) = 125 e^{0.05 t}, r .04, q .01 (growth and q != 0 together); n_steps 1, 4, 16 with the
    weighted estimator and n_steps 4 sampled (4 cells, one z_B(4)); the bridge is exact for every
    n_steps."""
    g = GROWTH
    exact = _growth_price(g["S"], g["K"], g["H"], g["T"], g["r"], g["q"], g["sigma"], g["g"])
    no_growth = _haug_uoc(g["S"], g["K"], g["H"], g["T"], g["r"], g["q"], g["sigma"])
    assert exact > no_growth                      # a rising barrier knocks out less
    seeds = independent_seeds(4, base=BASE + 10)
    cells = [(1, "weighted"), (4, "weighted"), (16, "weighted"), (4, "sampled")]
    est, se = [], []
    for (n_steps, estimator), seed in zip(cells, seeds):
        res = pe.knock_out_call_mc(g["S"], g["K"], g["T"], g["r"], g["sigma"], g["q"], H=g["H"],
                                   side="up", growth=g["g"], n_steps=n_steps, n_paths=400_000,
                                   estimator=estimator, seed=seed)
        est.append(res.price)
        se.append(res.stderr)
    assert_mc_within(est, se, [exact] * len(cells), n_tests=len(cells),
                     label="up-and-out with growth and q")
    # the constant-barrier price is many SE away: the growth term is exercised
    assert abs(est[1] - no_growth) > 10.0 * se[1]
