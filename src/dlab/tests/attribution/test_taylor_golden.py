"""Golden values for ``dlab.attribution.taylor`` (Phase 3 interface contract §6 acceptance).

Every golden here is either printed in the contract / ERRATA (regenerated there by the lead with the
independent oracle) or regenerated in-test from ``dlab.tests._p3_oracle``; the kernel only receives
oracle Greeks, so nothing is compared with the code under test.

- §9.6 corrected Taylor accuracy table (ERRATA GP-08 clarification, GP-22): full / Level A /
  A + vanna + volga / true Level B at the unrounded inferred parameters, rel 1e-9 against both the
  hard-coded values and the in-test regeneration.
- Pure time decay at the infographic parameters: full −7.9263742834, theta term −7.8866685508.
- GP-11 point: Level B with ε·Δq 0.756237 vs full 0.751987; without ε·Δq 0.920148.
- The infographic combined fixture: raw ν = 15, Θ = −29.2/yr, Δσ = .01, Δt = 1/365 -> 58.00000000000001
  (ERRATA GP-07, GP-20: approx rel 1e-12, never ==).

Sources: Phase 3 interface contract §6; SPEC_GREEK_PNL_ATTRIBUTION §9.4, §9.6, §4.7; ERRATA GP-05,
GP-07, GP-08, GP-11, GP-20, GP-22, GP-26.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.attribution import taylor as T
from dlab.core.result import GreekVector
from dlab.tests import _p3_oracle as O
from dlab.tests._helpers import assert_close, loglog_slope

_FIELDS = ("epsilon", "vanna", "volga", "charm", "veta", "speed", "zomma", "color", "ultima")
SIG = 0.540370243444252        # sqrt(0.292): GP-05 step 1 (unrounded)
TAU = 0.138793726912051        # 0.075 / SIG


def oracle_gv(S, K, tau, r, sigma, q=0.0, right="call"):
    d = O.greeks(S, K, tau, r, sigma, q, right)
    return GreekVector(d["delta"], d["gamma"], d["vega"], d["theta"], d["rho"], {"rho_b": d["rho_b"]},
                       **{f: d[f] for f in _FIELDS}), d


def test_inferred_parameters_typed_here_match_their_definition():
    assert_close(SIG, math.sqrt(0.292), rtol=1e-15)
    assert_close(TAU, 0.075 / math.sqrt(0.292), rtol=1e-15)


# §9.6 rows (ΔS, Δσ) -> full / A / A+vanna+volga / true B (contract §6; ERRATA GP-08 clarification)
TABLE_96 = [
    ((1.0, 0.0), (47.0335339505, 47.1080494399, 47.1080494399, 47.0686160971)),
    ((1.0, 0.01), (61.7295027542, 61.8955529726, 61.9681041618, 61.9286708191)),
    ((5.0, 0.01), (300.6585878377, 301.5910963124, 301.9593975723, 301.7622308585)),
    ((-10.0, 0.0), (-445.0997366269, -449.3921558840, -449.3921558840, -448.9978224565)),
    ((-10.0, 0.05), (-384.0103139020, -375.4546382202, -379.1861723148, -378.7918388872)),
]


def _row(dS, dsig, N=100.0, dt=1 / 365):
    g, d = oracle_gv(100.0, 100.0, TAU, 0.0, SIG)
    full = N * (O.price(100.0 + dS, 100.0, TAU - dt, 0.0, SIG + dsig) - d["value"])
    a = T.taylor_terms(g, dS=dS, dsigma=dsig, dt=dt, N=N, level="A")
    b = T.taylor_terms(g, dS=dS, dsigma=dsig, dt=dt, N=N, level="B")
    avv = a.total + b.components["vanna"] + b.components["volga"]
    # independent regeneration of every column from the oracle Greeks (typed formulas)
    reg_a = N * (d["delta"] * dS + 0.5 * d["gamma"] * dS**2 + d["vega"] * dsig + d["theta"] * dt)
    reg_avv = reg_a + N * (d["vanna"] * dS * dsig + 0.5 * d["volga"] * dsig**2)
    reg_b = reg_avv + N * d["charm"] * dS * dt
    return (full, a.total, avv, b.total), (full, reg_a, reg_avv, reg_b)


@pytest.mark.parametrize("move,expected", TABLE_96)
def test_section_96_corrected_table(move, expected):
    got, regen = _row(*move)
    for label, g, e, r in zip(("full", "A", "A+vanna+volga", "B"), got, expected, regen):
        assert_close(g, e, rtol=1e-9, label=f"{label} vs printed")
        assert_close(g, r, rtol=1e-9, label=f"{label} vs oracle regeneration")


def test_section_96_level_b_counterexamples_gp26():
    """Rows 2-3: Level B residuals −0.199 / −1.104 are worse than Level A's −0.166 / −0.933 (GP-26)."""
    for move, res_a, res_b in (((1.0, 0.01), -0.166, -0.199), ((5.0, 0.01), -0.933, -1.104)):
        (full, a, _, b), _ = _row(*move)
        assert_close(full - a, res_a, atol=6e-4)
        assert_close(full - b, res_b, atol=6e-4)
        assert abs(full - b) > abs(full - a)


def test_rounded_parameters_do_not_reproduce_the_table():
    """GP-08: σ = .540, τ = .139 (the spec caption) give 47.045, not 47.0335."""
    full = 100.0 * (O.price(101.0, 100.0, 0.139 - 1 / 365, 0.0, 0.540) - O.price(100.0, 100.0, 0.139, 0.0, 0.540))
    assert abs(full - 47.0335339505) > 5e-3


def test_pure_time_at_infographic_parameters():
    g, d = oracle_gv(100.0, 100.0, TAU, 0.0, SIG)
    full = 100.0 * (O.price(100.0, 100.0, TAU - 1 / 365, 0.0, SIG) - d["value"])
    tt = T.taylor_terms(g, dS=0.0, dsigma=0.0, dt=1 / 365, N=100.0, level="A")
    assert_close(full, -7.9263742834, rtol=1e-9)
    assert_close(tt.components["theta"], -7.8866685508, rtol=1e-9)
    assert_close(tt.total, tt.components["theta"], rtol=1e-15)
    days = np.array([4.0, 2.0, 1.0, 0.5])
    res = []
    for k in days:
        dt = k / 365
        tk = T.taylor_terms(g, dS=0.0, dsigma=0.0, dt=dt, N=1.0, level="A")
        res.append(O.price(100.0, 100.0, TAU - dt, 0.0, SIG) - d["value"] - tk.total)
    res = np.array(res)
    assert_close(res, [-6.5507e-3, -1.6043e-3, -3.9706e-4, -9.8772e-5], rtol=1e-4)
    slope = loglog_slope(days, res)
    print(f"pure-time Level A residual slope in dt: {slope:.4f} (contract: 2 +/- 0.1)")
    assert abs(slope - 2.0) <= 0.1


def test_gp11_epsilon_term_point():
    """GP-11: K = 95, τ = .5, S 100->101, σ .30->.31, r .05->.051, q .02->.025, Δt = 1 day."""
    g, d = oracle_gv(100.0, 95.0, 0.5, 0.05, 0.30, 0.02)
    dt = 1 / 365
    full = O.price(101.0, 95.0, 0.5 - dt, 0.051, 0.31, 0.025) - d["value"]
    tt = T.taylor_terms(g, dS=1.0, dsigma=0.01, dt=dt, dr=0.001, dq=0.005, level="B")
    assert_close(full, 0.751987, atol=1e-6)
    assert_close(tt.total, 0.756237, atol=1e-6)
    assert_close(tt.total - tt.components["epsilon"], 0.920148, atol=1e-6)
    assert_close(tt.components["epsilon"], d["epsilon"] * 0.005, rtol=1e-14)


def test_infographic_combined_fixture_raw_route():
    g = GreekVector(0.5, 0.02, 15.0, -29.2, None)          # raw per-option Greeks (F-2, F-3)
    tt = T.taylor_terms(g, dS=1.0, dsigma=0.01, dt=1 / 365, N=100.0, level="A")
    assert tt.total == pytest.approx(58.00000000000001, rel=1e-12)
    assert_close(tt.total, 58.0, rtol=1e-12)
    assert_close([tt.components[c] for c in ("delta", "gamma", "vega", "theta")], [50.0, 1.0, 15.0, -8.0],
                 rtol=1e-12)
    # rho is None but not needed at Level A
    assert tt.missing == ()
