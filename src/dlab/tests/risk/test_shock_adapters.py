"""GARCH shock adapter and the GARCH VaR goldens of ``dlab.exposure.p_scenarios`` (Phase 8 contract §10.2).

Rows covered:

* the ``shocks_from_garch`` mapping ds = expm1(Σ_{k<h} returns[:, k]) (in-test numpy on the generator's own
  arrays: a wiring identity, rtol 1e-15), NaN paths counted, drift recorded (log-return mean per session; 0 for a
  zero-mean spec), the generator's seed recorded, path 0 independent of ``n_paths`` and seed replay bitwise
  (VR-G5 rows that are properties of the sample);
* **VR-G2** (GARCH h = 1 from σ²_next 1.5e-4, μ 3e-4, 100 shares at S 100): the sample VaR equals the oracle's
  order statistic of the same P&L (deterministic, rtol 1e-12); F(VaR̂) of the exact conditional-normal law lies in
  α ± 4√(α(1 − α)/n); EŜ is within z_B·SE of the oracle's closed-form ES; the oracle's stored exact values are
  re-derived by recomputation (identities rtol 1e-10);
* **VR-G4** (10 sessions, ω 2e-6, α .08, β .90): the mean and variance of R_10 = log1p(ds) against the oracle
  closed form within z_B·SE; the library VaR at 99% / 97.5% in the two-sample F-band of an independent oracle
  sample (non-slow 2e4 paths; ``slow`` 2e5 paths); the normal shortcut understates the reference VaR.

Golden sources: ``dlab.tests._p8_oracle.risk`` (closed forms, its own GARCH simulation and loop estimators) and
in-test numpy / scipy; never the code under test. The builders of books, snapshots and simulations here are
shared with the other ``tests/risk`` files.

Sources: Phase 8 interface contract §0.3 VR1, VR3, VR4, VR6, §10.1, §10.2 (VR-G2, VR-G4, VR-G5); catalog HP.C15;
ERRATA HP-21, GV-07.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import special

from dlab.core.daycount import DAYS_PER_YEAR
from dlab.core.snapshot import MarketSnapshot
from dlab.exposure.book import Book
from dlab.exposure.p_scenarios import PShockSample, shocks_from_garch, var_es, var_report
from dlab.tests._helpers import assert_close, assert_mc_within
from dlab.tests._p8_oracle import risk as O
from dlab.volforecast import garch

T0 = "2026-11-20T21:00:00Z"
UND = "SPX"
#: one calendar day in years, spelled from the day count (no unit literal)
ONE_DAY = 1.0 / DAYS_PER_YEAR


# --------------------------------------------------------------------------------------------- #
# shared builders (imported by the other tests/risk files)
# --------------------------------------------------------------------------------------------- #
def snapshot(S: float = 100.0, *, r: float = 0.03, q: float = 0.0, iv: float = 0.20, und: str = UND,
             iid: str = "C100") -> MarketSnapshot:
    return MarketSnapshot(T0, {und: S}, r, div_yield={und: q}, implied_vol={iid: iv}, source="risk tests")


def call_book(*, K: float = 100.0, tau: float = 0.25, n: float = 1.0, und: str = UND, iid: str = "C100",
              right: str = "call") -> Book:
    return Book.from_arrays(position_id=["C"], instrument_id=[iid], underlying_id=und, quantity=[n],
                            multiplier=1.0, as_of=T0, right=right, strike=K, expiry=tau)


def equity_book(*, shares: float = 100.0, und: str = UND) -> Book:
    return Book.from_arrays(position_id=["E"], instrument_id=["EQ"], underlying_id=und, quantity=[shares],
                            multiplier=1.0, as_of=T0, kind="equity", right="", style="", strike=np.nan,
                            expiry=np.nan)


GARCH_PARAMS = {"mu": 3e-4, "omega": 2e-6, "alpha[1]": 0.08, "beta[1]": 0.90}


def garch_spec(mean: str = "constant", *, p: int = 1, o: int = 0, q: int = 1) -> garch.GarchSpec:
    return garch.GarchSpec(p=p, o=o, q=q, dist="normal", mean=mean)


def garch_sim(n_sessions: int, n_paths: int, *, seed=20261130, sigma2_0: float | None = 1.5e-4, burn: int = 0,
              params=None, spec=None):
    return garch.simulate(spec or garch_spec(), dict(params or GARCH_PARAMS), n_sessions, n_paths=n_paths,
                          burn=burn, sigma2_0=sigma2_0, seed=seed)


def garch_sample(n_sessions: int = 1, n_paths: int = 20_000, *, h: int | None = None, seed=20261130, **kw):
    sim = garch_sim(n_sessions, n_paths, seed=seed, **kw)
    h = n_sessions if h is None else h
    return shocks_from_garch(sim, underlying=UND, horizon_sessions=h, horizon_years=h * ONE_DAY)


def f_band_ok(F: float, alpha: float, n: int, z: float = 4.0, n2: int | None = None) -> bool:
    """F(VaR̂) ∈ α ± z√(α(1 − α)(1/n + 1/n2)) (one- or two-sample binomial band)."""
    var = alpha * (1.0 - alpha) * (1.0 / n + (0.0 if n2 is None else 1.0 / n2))
    return abs(F - alpha) <= z * math.sqrt(var)


# --------------------------------------------------------------------------------------------- #
# the mapping and the sample's bookkeeping
# --------------------------------------------------------------------------------------------- #
def test_one_day_is_spelled_from_the_oracle_horizon():
    assert_close(ONE_DAY, O.VR_G3_BOOK["h"], rtol=1e-15)


@pytest.mark.parametrize("h", [1, 3, 10])
def test_garch_shock_is_expm1_of_the_summed_log_returns(h):
    sim = garch_sim(10, 64, seed=11)
    s = shocks_from_garch(sim, underlying=UND, horizon_sessions=h, horizon_years=h * ONE_DAY)
    want = np.expm1(sim.returns[:, :h].sum(axis=1))
    assert isinstance(s, PShockSample)
    assert_close(s.spot_shocks, want, rtol=1e-15, atol=1e-300)
    assert s.spot_shocks.shape == (64,) and not s.spot_shocks.flags.writeable
    assert s.n_paths == 64 and s.n_invalid == 0 and s.v_T is None
    assert s.horizon_sessions == h and isinstance(s.horizon_sessions, int)
    assert_close(s.horizon_years, h * ONE_DAY, rtol=1e-15)
    assert s.drift_convention == "log_return_per_session"
    assert_close(s.drift, 3e-4, rtol=1e-15)
    assert s.model_id == "garch11-normal" and s.underlying == UND
    assert s.distribution_measure == "P" and s.measure == "P"
    assert s.seed == 11 and s.diagnostics["generator"]["seed"] == 11


def test_zero_mean_spec_records_zero_drift():
    params = {"omega": 2e-6, "alpha[1]": 0.08, "beta[1]": 0.90}
    sim = garch_sim(2, 8, params=params, spec=garch_spec("zero"))
    s = shocks_from_garch(sim, underlying=UND, horizon_sessions=2, horizon_years=2 * ONE_DAY)
    assert_close(s.drift, 0.0, atol=1e-300)


def test_nan_paths_are_counted_never_dropped():
    sim = garch_sim(3, 6, seed=3)
    R = np.array(sim.returns, copy=True)
    R[1, 0] = np.nan
    R[4, 2] = np.inf
    from types import SimpleNamespace
    duck = SimpleNamespace(returns=R, sigma2=sim.sigma2, spec=sim.spec, params=sim.params, measure="P",
                           diagnostics=dict(sim.diagnostics))
    s = shocks_from_garch(duck, underlying=UND, horizon_sessions=3, horizon_years=3 * ONE_DAY)
    assert s.n_invalid == 2 and s.spot_shocks.size == 6
    assert np.isnan(s.spot_shocks[[1, 4]]).all() and np.isfinite(s.spot_shocks[[0, 2, 3, 5]]).all()
    assert s.valid.tolist() == [True, False, True, True, False, True]
    # a shorter horizon does not touch the bad cell of path 4
    s1 = shocks_from_garch(duck, underlying=UND, horizon_sessions=1, horizon_years=ONE_DAY)
    assert s1.n_invalid == 1 and np.isnan(s1.spot_shocks[1])


def test_path_zero_does_not_depend_on_n_paths_and_seed_replays_bitwise():
    a = garch_sample(5, 3, seed=42)
    b = garch_sample(5, 50, seed=42)
    assert_close(a.spot_shocks[0], b.spot_shocks[0], rtol=1e-15, atol=1e-300)
    c = garch_sample(5, 50, seed=b.seed)
    assert np.array_equal(b.spot_shocks, c.spot_shocks)          # bitwise replay (R3)
    d = garch_sample(5, 50, seed=None)
    assert d.diagnostics["generator"]["seed_drawn"] is True
    e = garch_sample(5, 50, seed=d.seed)
    assert np.array_equal(d.spot_shocks, e.spot_shocks)


# --------------------------------------------------------------------------------------------- #
# VR-G2: GARCH h = 1, conditional normal
# --------------------------------------------------------------------------------------------- #
def test_vr_g2_stored_oracle_values_recompute():
    g = O.GOLDENS["VR-G2"]
    re = O.recompute_golden("VR-G2")
    for a in O.ALPHAS:
        for key in ("logret_quantile", "var", "es"):
            assert_close(re[f"a{a}"][key], g.values[f"a{a}"][key], rtol=1e-10, label=f"{a} {key}")
        assert_close(O.cn_equity_es_quad(3e-4, 1.5e-4, a), g.values[f"a{a}"]["es"], rtol=1e-10)


@pytest.mark.replication
def test_vr_g2_sample_var_es_against_the_exact_conditional_normal_law():
    """Exact mapping (R ~ N(μ, σ²_next) at h = 1): order statistic identity, F-band and ES band."""
    n = 40_000
    s = garch_sample(1, n, seed=20261201)
    res = var_report(equity_book(), snapshot(), s, financing="none", taylor_levels=())
    N = 100.0 * 100.0
    R = np.log1p(s.spot_shocks)
    pnl_oracle = N * np.expm1(R)
    assert_close(res.pnl, pnl_oracle, rtol=1e-12, atol=1e-9)
    mu, s2 = O.VR_G2_SETUP["mu"], O.VR_G2_SETUP["sigma2"]
    for a in O.ALPHAS:
        assert_close(res.var[a], O.var_order_stat(pnl_oracle, a), rtol=1e-12)
        assert_close(res.es[a], O.es_acerbi_tasche(pnl_oracle, a), rtol=1e-12)
        F = float(special.ndtr((math.log1p(-res.var[a] / N) - mu) / math.sqrt(s2)))
        assert f_band_ok(F, a, n), (a, F)
        exact = O.GOLDENS["VR-G2"].values[f"a{a}"]
        assert_mc_within(res.es[a], res.es_se[a], exact["es"], n_tests=len(O.ALPHAS), label=f"ES {a}")


def test_vr_g2_var_es_function_agrees_with_the_report():
    s = garch_sample(1, 5_000, seed=5)
    res = var_report(equity_book(), snapshot(), s, financing="none", taylor_levels=())
    direct = var_es(res.pnl)
    for a in O.ALPHAS:
        assert_close(direct["var"][a], res.var[a], rtol=1e-15)
        assert_close(direct["es"][a], res.es[a], rtol=1e-15)


# --------------------------------------------------------------------------------------------- #
# VR-G4: GARCH 10 sessions
# --------------------------------------------------------------------------------------------- #
G4 = O.VR_G4_SETUP


def _g4_sim(n_paths, seed):
    params = {"mu": G4["mu"], "omega": G4["omega"], "alpha[1]": G4["alpha_g"], "beta[1]": G4["beta"]}
    return garch_sample(G4["H"], n_paths, seed=seed, params=params, sigma2_0=G4["sigma2_1"])


def _g4_check(n_lib, n_ref, seed_lib, seed_ref):
    s = _g4_sim(n_lib, seed_lib)
    R = np.log1p(s.spot_shocks)
    m = O.garch_h_moments(omega=G4["omega"], alpha_g=G4["alpha_g"], beta=G4["beta"], mu=G4["mu"],
                          sigma2_1=G4["sigma2_1"], H=G4["H"])
    se_mean = math.sqrt(m["var"] / n_lib)
    dev = R - R.mean()
    m4 = float(np.mean(dev ** 4))
    se_var = math.sqrt(max(m4 - float(np.var(R)) ** 2, 0.0) / n_lib)
    assert_mc_within([R.mean(), R.var(ddof=1)], [se_mean, se_var], [m["mean"], m["var"]], n_tests=2,
                     label="R_10 moments")
    res = var_report(equity_book(), snapshot(), s, financing="none", taylor_levels=())
    ref = O.garch_simulate_logret(n_ref, omega=G4["omega"], alpha_g=G4["alpha_g"], beta=G4["beta"],
                                  mu=G4["mu"], sigma2_1=G4["sigma2_1"], H=G4["H"], seed=seed_ref)
    N = G4["S0"] * G4["n_shares"]
    loss_ref = -N * np.expm1(ref)
    for a in O.ALPHAS:
        F = float(np.mean(loss_ref >= res.var[a]))
        assert f_band_ok(F, a, n_lib, n2=n_ref), (a, F)
        # the normal shortcut understates the fat-tailed reference VaR (≈ 4%, documentation)
        shortcut = O.GOLDENS["VR-G4"].values["normal_shortcut_var"][f"a{a}"]
        ref_var = O.garch_sample_var_es(ref, a, S0=G4["S0"], n_shares=G4["n_shares"])["var"]
        assert shortcut < ref_var
    return res


def test_vr_g4_moments_and_var_band_non_slow():
    _g4_check(20_000, 200_000, 20261202, 7)


@pytest.mark.slow
def test_vr_g4_moments_and_var_band_2e5_paths():
    _g4_check(200_000, 400_000, 20261203, 8)
