"""CH12 ``calibration.synthetic.model_chain`` (contract §3.2 "CH12 model_chain" row).

Pricers come from the independent oracle (``_p7_oracle.calib`` Black-76 smile, Merton series, Lewis
Heston). The wiring test against ``data.synthetic.bs_chain`` (a Phase 2 API) feeds it the same Phase 1
BSM pricer, so the two chains must agree bit for bit including the seeded noise."""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.calibration.synthetic import model_chain
from dlab.data.schemas import OptionChainSnapshot
from dlab.data.synthetic import SYNTHETIC_ASOF, bs_chain
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import calib as oc

S, R, Q = 100.0, 0.03, 0.01
TAUS = [1.0, 0.25, 0.5]                                     # deliberately unsorted
STRIKES = np.array([80.0, 90.0, 100.0, 110.0, 120.0])


def smile_pricer(K, tau, right):
    """Oracle Black-76 with σ(k) = .2 − .1k + .2k² (F = S e^{(r−q)τ}, DF = e^{−rτ})."""
    F = S * math.exp((R - Q) * tau)
    DF = math.exp(-R * tau)
    k = np.log(K / F)
    return oc.black(F, K, tau, 0.2 - 0.1 * k + 0.2 * k * k, DF, right == "call")


def merton_pricer(K, tau, right):
    return oc.merton_price(S, K, tau, R, Q, *oc.MERTON_CHG1, call=(right == "call"))


def test_rows_quotes_and_provenance():
    snap = model_chain(smile_pricer, S=S, r=R, q=Q, taus=TAUS, strikes=STRIKES)
    assert isinstance(snap, OptionChainSnapshot)
    assert snap.n == 2 * 3 * STRIKES.size
    assert_close(snap.tau, np.repeat([0.25, 0.5, 1.0], 2 * STRIKES.size), rtol=1e-15)
    assert_close(snap.K, np.tile(np.repeat(STRIKES, 2), 3), rtol=1e-15)
    assert list(snap.right[:4]) == ["call", "put", "call", "put"]
    for t in (0.25, 0.5, 1.0):
        for leg in ("call", "put"):
            m = (snap.tau == t) & (snap.right == leg)
            assert_close(snap.mid[m], smile_pricer(STRIKES, t, leg), rtol=1e-15)
    half = 0.5 * 0.02 * snap.mid
    assert_close(snap.bid, snap.mid - half, rtol=1e-15)
    assert_close(snap.ask, snap.mid + half, rtol=1e-15)
    assert np.all(np.isnan(np.asarray(snap.F, float)))      # F unset: the parity fit must recover it
    assert snap.style == "european" and snap.underlying == "SYN" and snap.multiplier == 100.0
    assert snap.asof == SYNTHETIC_ASOF
    diag = snap.diagnostics
    assert diag["seed"] == 0 and diag["seed_drawn"] is False and diag["random_draws"] is False
    assert diag["noise"] == 0.0 and diag["n_floored"] == 0
    assert diag["source"] == "dlab.calibration.synthetic.model_chain"


@pytest.mark.parametrize("pricer,rtol", [(smile_pricer, 1e-12), (merton_pricer, 1e-12)])
def test_noise_free_parity_fit_recovers_the_forward(pricer, rtol):
    snap = model_chain(pricer, S=S, r=R, q=Q, taus=TAUS, strikes=STRIKES)
    fit = snap.parity_forward()
    taus = np.array([0.25, 0.5, 1.0])
    assert list(fit.status) == ["ok"] * 3
    assert_close(fit.F, S * np.exp((R - Q) * taus), rtol=rtol)
    assert_close(fit.DF, np.exp(-R * taus), rtol=rtol)


def test_same_seed_is_bit_identical_and_seed_none_replays():
    kw = dict(S=S, r=R, q=Q, taus=TAUS, strikes=STRIKES, noise=0.01)
    a = model_chain(smile_pricer, seed=7, **kw)
    b = model_chain(smile_pricer, seed=7, **kw)
    assert np.array_equal(a.mid, b.mid) and np.array_equal(a.bid, b.bid) and np.array_equal(a.ask, b.ask)
    c = model_chain(smile_pricer, seed=8, **kw)
    assert not np.array_equal(a.mid, c.mid)
    fresh = model_chain(smile_pricer, seed=None, **kw)
    assert fresh.diagnostics["seed_drawn"] is True and fresh.diagnostics["random_draws"] is True
    replay = model_chain(smile_pricer, seed=fresh.diagnostics["seed"], **kw)
    assert np.array_equal(fresh.mid, replay.mid)
    g = model_chain(smile_pricer, seed=np.random.default_rng(7), **kw)
    assert g.diagnostics["seed"] == "generator" and np.array_equal(g.mid, a.mid)


def test_wiring_matches_bs_chain_with_the_same_pricer_and_noise():
    """Wiring: the BSM pricer of bs_chain (models.black_scholes, Phase 1) through model_chain gives the
    same snapshot, noise and spreads included."""
    from dlab.models import black_scholes

    def bsm(K, tau, right):
        return np.asarray(black_scholes.price(S, K, tau, R, 0.25, Q, right).price, float).reshape(-1)

    kw = dict(rel_spread=0.04, min_spread=0.02, noise=0.005, seed=11, underlying="ABC", multiplier=10.0)
    ref = bs_chain(S, R, Q, 0.25, TAUS, STRIKES, **kw)
    got = model_chain(bsm, S=S, r=R, q=Q, taus=TAUS, strikes=STRIKES, **kw)
    for name in ("tau", "K", "bid", "ask", "mid"):
        assert_close(getattr(got, name), getattr(ref, name), rtol=1e-15, atol=1e-300, label=name)
    assert np.array_equal(got.right, ref.right)
    assert got.underlying == "ABC" and got.multiplier == 10.0
    assert got.diagnostics["seed"] == ref.diagnostics["seed"] == 11


def test_per_expiry_strike_sets_follow_their_expiry():
    sets = [np.array([90.0, 110.0]), np.array([95.0, 100.0, 105.0]), np.array([100.0])]   # for TAUS order
    snap = model_chain(smile_pricer, S=S, r=R, q=Q, taus=TAUS, strikes=sets)
    for t, ks in zip(TAUS, sets):
        assert_close(np.unique(snap.K[snap.tau == t]), ks, rtol=1e-15)


def test_round_off_negative_prices_are_floored_and_counted():
    """HP-33: a worthless wing rounded below zero (−1e-14·S) is floored at 0 and counted."""
    def rounded(K, tau, right):
        out = smile_pricer(K, tau, right)
        return np.where(K == 120.0, -1e-14 * S, out) if right == "put" else out

    snap = model_chain(rounded, S=S, r=R, q=Q, taus=[0.25], strikes=STRIKES)
    assert snap.diagnostics["n_floored"] == 1
    assert np.all(snap.mid >= 0.0) and np.all(snap.bid >= 0.0)


def test_validation():
    base = dict(S=S, r=R, q=Q, taus=TAUS, strikes=STRIKES)
    with pytest.raises(ValueError, match="pricer"):
        model_chain(None, **base)
    for key, bad in (("S", 0.0), ("S", float("nan")), ("r", float("inf")), ("q", True), ("rel_spread", 2.0),
                     ("rel_spread", -0.1), ("min_spread", -1.0), ("noise", -0.1), ("multiplier", 0.0),
                     ("taus", [0.25, 0.25]), ("taus", [0.0, 0.5]), ("taus", []), ("strikes", [100.0, 100.0]),
                     ("strikes", [-1.0, 100.0]), ("seed", -1), ("underlying", ""), ("asof", "2026-01-02")):
        kw = dict(base, **{key: bad})
        with pytest.raises(ValueError, match=key):
            model_chain(smile_pricer, **kw)
    with pytest.raises(ValueError, match="pricer"):
        model_chain(lambda K, t, r: np.full(K.size, np.nan), **base)
    with pytest.raises(ValueError, match="pricer"):
        model_chain(lambda K, t, r: -np.ones(K.size), **base)
    with pytest.raises(ValueError, match="pricer"):
        model_chain(lambda K, t, r: np.ones(K.size + 1), **base)
