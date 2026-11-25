"""Exact-arithmetic checks of Phase 5 goldens that were first computed in floating point
(review R5-10, R5-08).

R5-10: the realized-variance goldens on the G01 prices [100, 101, 99, 100] (G01-G03) and the
mid-life MTM built on them (G07) were computed with ``np.diff(np.log(p))``, whose log difference
cancels (ln 101 − ln 100 loses ~2 digits): the stored elapsed σ² 504.03780299626817 was 3.7e-14
relative off and the MTM 35,047.25374533521 — a difference 2500·(½·504 + ½·324 − 400) that cancels
by ~18× — 6.6e-13 off, so a library that evaluates ln(S_i/S_{i−1}) accurately was within 1.5× of
failing an rtol 1e-12 check. The constants are recomputed here with 60-digit ``decimal``
arithmetic (Decimal.ln of the exact price ratios), independent of numpy and of ``dlab``, and must
agree to rtol 1e-15; the oracle's ``log_returns`` must agree with the decimal returns to 1e-15.

R5-08: the B15 basket call (Merton 1973 Theorem 7; S1 = S2 = 100, σ (.2, .3), ρ .5, r 5%, T 1,
w (.5, .5), E 100) has a deterministic golden: conditioning on one asset's normal factor leaves a
Black call in the other, integrated by quad. The oracle conditions on asset 1; this file conditions
on asset 2 (a separate transcription), and both must agree with the stored constant to 1e-12.
The contract's MC documentation value 11.1086 ± 0.0115 (2e6 paths) lies within its band.

G17 flat-edge truncation estimates (found while running the area suite after review fixes): the
stored (20, 400, 0.5) value −6.582863814e-26 came from quad with epsabs 1e-16, ten orders above the
integral, and was 3.2e-5 relative off. Here the wings are integrated cancellation-free: P(k) =
DF∫_0^k N(−d2(x))dx gives ∫_0^{K_lo} P/k² dk = DF∫_0^{K_lo} N(−d2)(1/x − 1/K_lo)dx, and likewise
∫_{K_hi}^∞ C/k² dk = DF∫_{K_hi}^∞ N(d2)(1/K_hi − 1/x)dx, with N from ``log_ndtr`` and the integrand
scaled to O(1) (epsabs 0, epsrel 1e-13). Every stored G17 flat-edge value and the oracle function
must agree to 1e-9.

Sources: Phase 5 interface contract §4.6 (G01-G03, G06/G07), §8.3 (GV-ME-27), §12.4 (goldens
from exact arithmetic); ERRATA VS-01, VS-04, VS-12.
"""
from __future__ import annotations

import math
from decimal import Decimal, localcontext

import numpy as np
import pytest
from scipy import integrate, stats
from scipy.special import log_ndtr

from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

G1 = O.GOLDENS["G01-G03"].values
G6 = O.GOLDENS["G06,G07"].values
B15 = O.GOLDENS["GV-ME-26-28"].values
G17 = O.GOLDENS["G17"].values
S11, T11, R11, Q11, SIG11 = (O.G11[k] for k in ("S", "T", "r", "q", "sigma"))
F11 = S11 * math.exp((R11 - Q11) * T11)
DF11 = math.exp(-R11 * T11)


def _decimal_reference() -> dict[str, float]:
    with localcontext() as ctx:
        ctx.prec = 60
        p = [Decimal(int(x)) for x in G1["prices"]]
        lr = [(p[i + 1] / p[i]).ln() for i in range(len(p) - 1)]
        ss = sum(x * x for x in lr)
        A, E4 = Decimal(252), Decimal(10_000)
        n3 = E4 * A / 3 * ss
        mid0 = Decimal(2500) * (Decimal("0.5") * n3 + Decimal("0.5") * 324 - 400)
        df = (Decimal(-4) / 100 * 5 / 365).exp()
        return {
            "log_returns": [float(x) for x in lr],
            "realized_N3": float(n3), "realized_vol_N3": float(n3.sqrt()),
            "accrual_N3": [float(E4 * A / 3 * x * x) for x in lr],
            "realized_N4": float(E4 * A / 4 * ss), "contract_partial_N6": float(E4 * A / 6 * ss),
            "midlife_r0": float(mid0), "DF_r4_5d": float(df), "midlife_r4_5d": float(mid0 * df),
        }


REF = _decimal_reference()


def test_g01_g03_realized_goldens_are_exact():
    assert all(float(x).is_integer() for x in G1["prices"])
    for key in ("realized_N3", "realized_vol_N3", "realized_N4"):
        assert_close(G1[key], REF[key], rtol=1e-15, label=key)
    assert_close(G1["accrual_N3"], REF["accrual_N3"], rtol=1e-15, label="accrual_N3")


def test_g06_g07_mid_life_goldens_are_exact():
    assert_close(G6["elapsed_A_over_nt"], REF["realized_N3"], rtol=1e-15, label="elapsed")
    assert_close(G6["contract_partial_N6"], REF["contract_partial_N6"], rtol=1e-15, label="N6")
    assert_close(G6["DF_r4_5d"], REF["DF_r4_5d"], rtol=1e-15, label="DF")
    assert_close(G6["midlife_r0"], REF["midlife_r0"], rtol=1e-15, label="midlife r 0")
    assert_close(G6["midlife_r4_5d"], REF["midlife_r4_5d"], rtol=1e-15, label="midlife r 4%")


def test_oracle_log_returns_have_no_log_difference_cancellation():
    """The oracle's ln(S_i/S_{i−1}) agrees with the decimal returns to 1e-15 relative (the
    log-difference form was ~1e-13 off on these prices)."""
    p = np.array(G1["prices"])
    assert_close(O.log_returns(p), REF["log_returns"], rtol=1e-15)
    assert_close(O.realized_variance_pts(p), REF["realized_N3"], rtol=1e-15)
    assert_close(O.realized_accrual_pts(p), REF["accrual_N3"], rtol=1e-15)


def _basket_conditioned_on_asset2(S1, S2, s1, s2, rho, r, T, w1, w2, E) -> float:
    """e^{-rT} E[(w1 S1_T + w2 S2_T − E)+], integrating over asset 2's factor with a Black call in
    asset 1 (asset 1's log is normal given asset 2's factor, sd s1 √(T(1 − ρ²)))."""
    N, phi = stats.norm.cdf, stats.norm.pdf
    v = s1 * math.sqrt(T * (1.0 - rho * rho))

    def given(z):
        st2 = S2 * math.exp((r - 0.5 * s2 * s2) * T + s2 * math.sqrt(T) * z)
        m = math.log(S1) + (r - 0.5 * s1 * s1) * T + s1 * math.sqrt(T) * rho * z
        fwd1 = math.exp(m + 0.5 * v * v)
        k = (E - w2 * st2) / w1
        if k <= 0.0:
            return w1 * fwd1 + w2 * st2 - E
        d1 = (m - math.log(k) + v * v) / v
        return w1 * (fwd1 * N(d1) - k * N(d1 - v))

    z_kink = (math.log(E / (w2 * S2)) - (r - 0.5 * s2 * s2) * T) / (s2 * math.sqrt(T))
    f = lambda z: given(z) * phi(z)  # noqa: E731
    tot = sum(integrate.quad(f, a, b, epsabs=1e-13, epsrel=1e-13, limit=400)[0]
              for a, b in ((-12.0, z_kink), (z_kink, 12.0)))
    return math.exp(-r * T) * tot


def test_b15_basket_golden_is_deterministic_and_matches_two_conditionings():
    args = dict(S1=100.0, S2=100.0, s1=0.20, s2=0.30, rho=0.5, r=0.05, T=1.0, w1=0.5, w2=0.5,
                E=100.0)
    mine = _basket_conditioned_on_asset2(**args)
    assert_close(B15["b15_basket"], mine, rtol=1e-12, label="vs conditioning on asset 2")
    assert_close(O.basket_call_2(**args), mine, rtol=1e-12, label="oracle vs this file")
    # documentation: the contract's MC value 11.1086 +- 0.0115 (2e6 paths) brackets the exact value
    assert abs(B15["b15_mc_basket"] - B15["b15_basket"]) <= 0.0115
    assert B15["b15_basket"] < B15["b15_half_sum"]


def _flat_edge_reference(K, s_lo, s_hi) -> float:
    """-(2/(T DF)) [wing integrals] on the G11 market, cancellation-free (module docstring)."""
    K = np.asarray(K, float)
    lo = K[0] - 0.5 * (K[1] - K[0])
    hi = K[-1] + 0.5 * (K[-1] - K[-2])

    def d2(x, s):
        v = s * math.sqrt(T11)
        return (math.log(F11 / x) - 0.5 * v * v) / v

    def wing(f, pts, at):
        scale = 1.0 / (f(at) * at)
        return sum(integrate.quad(lambda x: scale * f(x), a, b, epsabs=0.0, epsrel=1e-13,
                                  limit=800)[0] for a, b in zip(pts[:-1], pts[1:])) / scale

    w_lo = wing(lambda x: math.exp(log_ndtr(-d2(x, s_lo))) * (1.0 / x - 1.0 / lo),
                sorted({1e-12, min(5.0, lo / 2.0), lo}), lo * (1.0 - 1e-6))
    w_hi = wing(lambda x: math.exp(log_ndtr(d2(x, s_hi))) * (1.0 / hi - 1.0 / x),
                [hi, 1.5 * hi, 4.0 * hi, math.inf], 1.01 * hi)
    return -2.0 / T11 * (w_lo + w_hi)          # the DF of P and C cancels the 1/DF


def _skew(k):
    return float(np.clip(0.2 - 0.15 * math.log(k / F11), 0.08, 0.8))


G17_CASES = [((85.0, 116.0, 1.0), None), ((50.0, 200.0, 5.0), None), ((60.0, 160.0, 2.0), None),
             ((20.0, 400.0, 0.5), None), ("skew_85_116_1", _skew)]


@pytest.mark.parametrize("key, smile", G17_CASES, ids=lambda x: str(x) if x is not None else "")
def test_g17_flat_edge_goldens_and_oracle_match_a_cancellation_free_reference(key, smile):
    K = np.arange(85.0, 116.0, 1.0) if key == "skew_85_116_1" else np.arange(*key)
    s_lo, s_hi = (smile(K[0]), smile(K[-1])) if smile else (SIG11, SIG11)
    ref = _flat_edge_reference(K, s_lo, s_hi)
    assert ref < 0.0
    assert_close(G17[key]["flat_edge"], ref, rtol=1e-9, label=f"G17 {key} golden")
    assert_close(O.flat_edge_truncation(K, F11, T11, DF=DF11, sigma_lo=s_lo, sigma_hi=s_hi), ref,
                 rtol=1e-9, label=f"G17 {key} oracle function")
