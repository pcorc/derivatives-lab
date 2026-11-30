"""R3 with zero option prices (review finding R4-IG-02).

``simulate_bs_world(half_spread=...)`` floors quoted prices at 0 (``n_floored`` recorded), and real deep-OTM quotes
can be 0 too. R3 regresses y/V0; a pair with V0 = 0 must be excluded and counted, never emit a RuntimeWarning
(contract §0.5; this file runs under -W error::RuntimeWarning) and never turn the whole horizon's R3 into NaN.

Expected coefficients: ``numpy.linalg.lstsq`` (``_p8_oracle.ident.ols_lstsq``) on the rows with V0 > 0 of
y/V0 = c0 + c1 (dS/S0)^2 (dsigma has zero variance in the BS world, so its column is dropped, ID4).

Sources: review finding R4-IG-02; SPEC_GREEKS §3.7 R3; Phase 8 interface contract §0.5.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.attribution.identification import identify
from dlab.attribution.panel import build_pairs
from dlab.attribution.synthetic import simulate_bs_world
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import ident as O

A = 252.0
HORIZONS = ("5min", "1d")


@pytest.fixture(scope="module")
def floored():
    w = simulate_bs_world(n=4000, sigma=0.2, mu=0.0, r=0.0, q=0.0, S0=100.0, moneyness=(0.8, 1.3),
                          taus_sessions=(10, 30, 90), horizons=HORIZONS, steps_per_session=78, half_spread=0.05,
                          seed=3)
    ps = build_pairs(w, horizons=HORIZONS, moneyness_edges=[0.8, 0.9, 1.0, 1.1, 1.2, 1.3],
                     maturity_edges=np.array([0.0, 20.0, 60.0, 120.0]) / A)
    return ps


def test_fixture_has_zero_prices(floored):
    for h in HORIZONS:
        assert int(np.count_nonzero(floored.pairs[h]["V0"] == 0.0)) > 0


@pytest.mark.parametrize("cov", ["classical", "HAC", "cluster"])
def test_r3_excludes_zero_price_pairs_without_warning(floored, cov):
    rep = identify(floored, regressions=("R1", "R3"), cov=cov)
    for h in HORIZONS:
        p = floored.pairs[h]
        keep = p["V0"] > 0.0
        r3 = rep.r3[h]
        assert r3["status"] == "ok", r3
        assert r3["n_excluded_zero_V"] == int(np.count_nonzero(~keep)) > 0
        assert r3["nobs"] == int(np.count_nonzero(keep))
        assert r3["columns"] == ("const", "dS2")
        X = np.column_stack([np.ones(int(keep.sum())), (p["dS"][keep] / p["S0"][keep]) ** 2])
        ref = O.ols_lstsq(p["y"][keep] / p["V0"][keep], X)
        assert_close(r3["coefficients"], ref["params"], rtol=1e-9, atol=1e-12, label=f"R3 {h} {cov}")


def test_r3_all_zero_prices_is_nan_with_reason(floored):
    import dataclasses

    p0 = floored.pairs["1d"]
    p = dict(p0)
    p["V0"] = np.zeros_like(p0["V0"])
    ps = dataclasses.replace(floored, horizons=("1d",), pairs={"1d": p},
                             overlap={"1d": floored.overlap["1d"]}, n_dropped={"1d": floored.n_dropped["1d"]})
    rep = identify(ps, regressions=("R1", "R3"), cov="classical")
    r3 = rep.r3["1d"]
    assert r3["status"] == "too_few_pairs"
    assert r3["n_excluded_zero_V"] == p0["V0"].size
    assert np.all(np.isnan(r3["coefficients"]))
