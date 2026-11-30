"""ID-G10: labels, units, S6 approximation labels and the input policy of the Track A lab (contract §7.2; ID8).

Labels (ID8): observed panel fields "traded"; synthetic BS / linear panels S "P", V / iv "Q"; Heston panels V / iv
"Q-model:heston" (test_heston_world_smoke); PairSet Greeks "Q" vs moves labelled by their source fields; the
identification report's mixed ("Q", "P") maps and the "P" planted fixture; every S6-derived item carries
"approximation of S6; estimator unknown (U4)". Units: every labelled field has a unit. The report's
``to_record()`` is JSON-serializable.

Input policy (D-inf, bools refused, no new named exemption): +/-inf raises naming the argument; bools refused;
unsorted ts raises naming ts; an unknown price_type raises naming price_type; NaN marks a missing value; the
argument checks of build_pairs, identify and the synthetic worlds.

Sources: Phase 8 interface contract §0.2 (D-inf), §0.3 ID2, ID6, ID8, §0.5, §7.1, §7.2 (ID-G10).
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from dlab.attribution.identification import S6_LABELS, identify
from dlab.attribution.panel import AttributionPanel, build_pairs
from dlab.attribution.synthetic import (planted_exposure_panel, simulate_bs_world, simulate_heston_world,
                                        simulate_linear_spot_vol_world)
from dlab.core.result import validate_measure

A = 252.0


def _kw(**over):
    ts = np.array(["2026-03-02T15:00", "2026-03-02T15:00", "2026-03-03T15:00", "2026-03-03T15:00"],
                  dtype="datetime64[ns]")
    kw = dict(ts=ts, underlying="XYZ", contract_id=["A", "B", "A", "B"], cp=[1, -1, 1, -1], K=[100.0, 95.0, 100.0, 95.0],
              expiry=np.full(4, np.datetime64("2026-04-17T21:00", "ns")), S=[100.0, 100.0, 101.0, 101.0],
              V=[3.0, 1.5, 3.4, 1.2], price_type="mid", iv=[0.2, 0.22, 0.21, 0.23], r=0.03, b=0.01,
              trading_time=[0.0, 0.0, 1.0, 1.0], trading_tau=[33.0, 33.0, 32.0, 32.0])
    kw.update(over)
    return kw


def _lin(**over):
    kw = dict(s=-0.8, sigma0=0.18, eta_sd=0.0, r=0.0, q=0.0, S0=100.0, moves=(-0.01, 0.01, 0.02),
              moneyness=(0.95, 1.0, 1.05), taus_sessions=(10.0, 30.0), dt=1 / A)
    kw.update(over)
    return kw


# --------------------------------------------------------------------------------------------- labels
def test_labels_units_and_s6_approximation_labels():
    obs = AttributionPanel.from_arrays(**_kw())
    assert set(obs.measures.values()) == {("traded",)}
    for f in obs.measures:
        assert f in obs.units
    w = simulate_linear_spot_vol_world(**_lin())
    assert dict(w.measures) == {"S": ("P",), "V": ("Q",), "iv": ("Q",)}
    ps = build_pairs(w, horizons=("1d",), moneyness_edges=[0.9, 0.975, 1.025, 1.1], maturity_edges=[0.0, 0.1, 1.0])
    for f in ("delta", "gamma", "vega", "theta", "vanna", "volga", "charm", "speed"):
        assert ps.measures[f] == ("Q",)
    assert ps.measures["dS"] == ("P",) and ps.measures["dsigma"] == ("Q",) and ps.measures["y"] == ("Q", "P")
    for key in ps.measures:
        assert key in ps.pairs["1d"] and key in ps.units, key
    rep = identify(ps, spot_vol_beta=-0.8, cov="classical")
    assert rep.measures["r1"] == ("Q", "P") and rep.measures["r4"] == ("P",) and rep.measures["beta"] == ("P",)
    for labels in rep.measures.values():
        for lab in labels:
            assert validate_measure(lab) == lab
    for k in ("R2", "R3", "R5"):
        assert "approximation of S6; estimator unknown (U4)" in S6_LABELS[k]
        assert rep.labels[k] == S6_LABELS[k]
    for f in rep.measures:
        assert f in rep.units
    rec = rep.to_record()
    json.dumps(rec)
    assert rec["measures"]["r2"] == ["Q", "P"]
    pl = identify(planted_exposure_panel(loadings=[0.1, 0.0], n_per_bucket=20, noise_sd=1.0, seed=1), regressions=("R2",))
    assert set(pl.measures.values()) == {("P",)}
    json.dumps(pl.to_record())


def test_results_are_read_only():
    w = simulate_linear_spot_vol_world(**_lin())
    ps = build_pairs(w, horizons=("1d",), moneyness_edges=[0.9, 0.975, 1.025, 1.1], maturity_edges=[0.0, 0.1, 1.0])
    rep = identify(ps, regressions=("R2",), cov="classical")
    with pytest.raises((TypeError, AttributeError)):
        rep.r2["1d"]["gamma_hat"] = 0
    assert not rep.r2["1d"]["gamma_hat"].flags.writeable
    with pytest.raises(AttributeError):
        rep.kind = "x"
    with pytest.raises(AttributeError):
        w.S = w.S


# --------------------------------------------------------------------------------------------- panel input policy
@pytest.mark.parametrize("field, value, match", [
    ("ts", np.array(["2026-03-03T15:00", "2026-03-02T15:00", "2026-03-03T15:00", "2026-03-03T15:00"],
                    dtype="datetime64[ns]"), "ts"),
    ("ts", np.array(["2026-03-02T15:00", "NaT", "2026-03-03T15:00", "2026-03-03T15:00"], dtype="datetime64[ns]"), "ts"),
    ("price_type", "bid", "price_type"),
    ("price_type", ["mid", "mid", "quote", "mid"], "price_type"),
    ("S", [100.0, np.inf, 101.0, 101.0], "S"),
    ("S", [100.0, -1.0, 101.0, 101.0], "S"),
    ("V", [3.0, -np.inf, 3.4, 1.2], "V"),
    ("V", [3.0, -0.1, 3.4, 1.2], "V"),
    ("iv", [0.2, np.inf, 0.21, 0.23], "iv"),
    ("r", np.inf, "r"),
    ("b", [0.01, 0.01, -np.inf, 0.01], "b"),
    ("K", [100.0, np.nan, 100.0, 95.0], "K"),
    ("K", [100.0, 0.0, 100.0, 0.0], "K"),
    ("K", [100.0, 95.0, 101.0, 95.0], "K"),                       # changes within contract A
    ("cp", [1, 0, 1, 0], "cp"),
    ("cp", [True, False, True, False], "cp"),
    ("S", [True, True, True, True], "S"),
    ("r", True, "r"),
    ("contract_id", ["A", "A", "A", "B"], "contract_id"),          # duplicate (A, ts0)
    ("contract_id", ["A", "", "A", "B"], "contract_id"),
    ("expiry", np.full(4, np.datetime64("2026-03-01T00:00", "ns")), "expiry"),
    ("tz", "", "tz"),
    ("trading_tau", [33.0, -1.0, 32.0, 32.0], "trading_tau"),
    ("trading_time", [0.0, 0.0, np.nan, 1.0], "trading_time"),
    ("trading_time", [1.0, 1.0, 0.0, 0.0], "trading_time"),       # decreasing within a contract
])
def test_panel_refusals_name_the_argument(field, value, match):
    with pytest.raises(ValueError, match=match):
        AttributionPanel.from_arrays(**_kw(**{field: value}))


def test_panel_quotes_and_missing_values():
    with pytest.raises(ValueError, match="ask"):
        AttributionPanel.from_arrays(**_kw(bid=[3.1, 1.4, 3.3, 1.1], ask=[3.0, 1.6, 3.5, 1.3]))
    with pytest.raises(ValueError, match="bid"):
        AttributionPanel.from_arrays(**_kw(bid=[np.inf, 1.4, 3.3, 1.1]))
    p = AttributionPanel.from_arrays(**_kw(S=[100.0, np.nan, 101.0, 101.0]))           # NaN = missing
    ps = build_pairs(p, horizons=("1d",), moneyness_edges=[0.8, 1.2], maturity_edges=[0.0, 1.0])
    assert ps.n_pairs("1d") == 1 and ps.diagnostics["dropped"]["1d"]["missing_value"] == 1


# --------------------------------------------------------------------------------------------- build_pairs / identify
def test_build_pairs_argument_checks():
    p = AttributionPanel.from_arrays(**_kw())
    e = dict(moneyness_edges=[0.8, 1.2], maturity_edges=[0.0, 1.0])
    for h in ("1d", (), ("2d",), ("1d", "1d"), (np.timedelta64(-1, "h"),), (5,)):
        with pytest.raises(ValueError, match="horizons"):
            build_pairs(p, horizons=h, **e)
    with pytest.raises(ValueError, match="clock"):
        build_pairs(p, horizons=("1d",), clock="business", **e)
    for bad in ([1.0], [1.2, 0.8], [0.8, np.inf], [True, False]):
        with pytest.raises(ValueError, match="moneyness_edges"):
            build_pairs(p, horizons=("1d",), moneyness_edges=bad, maturity_edges=[0.0, 1.0])
    for spy in (0, np.inf, True, "252"):
        with pytest.raises(ValueError, match="sessions_per_year"):
            build_pairs(p, horizons=("1d",), sessions_per_year=spy, **e)
    with pytest.raises(ValueError, match="panel"):
        build_pairs({"ts": []}, horizons=("1d",), **e)


def test_identify_argument_checks():
    w = simulate_linear_spot_vol_world(**_lin())
    ps = build_pairs(w, horizons=("1d",), moneyness_edges=[0.9, 0.975, 1.025, 1.1], maturity_edges=[0.0, 0.1, 1.0])
    with pytest.raises(ValueError, match="pairs"):
        identify(w)
    for r in ((), ("R7",), "R1", ("R1", "R1")):
        with pytest.raises(ValueError, match="regressions"):
            identify(ps, regressions=r)
    with pytest.raises(ValueError, match="cov"):
        identify(ps, regressions=("R1",), cov="NW")
    with pytest.raises(ValueError, match="multiple_testing"):
        identify(ps, regressions=("R2",), multiple_testing="fdr")
    for a in (0.0, 1.0, True):
        with pytest.raises(ValueError, match="alpha"):
            identify(ps, regressions=("R2",), alpha=a)
    with pytest.raises(ValueError, match="include_higher_order"):
        identify(ps, regressions=("R1",), include_higher_order=1)
    for b in (np.inf, True, "x", [0.1, 0.2]):
        with pytest.raises(ValueError, match="spot_vol_beta"):
            identify(ps, regressions=("R6",), spot_vol_beta=b)


# --------------------------------------------------------------------------------------------- synthetic worlds
BS = dict(n=50, sigma=0.2, mu=0.0, r=0.0, q=0.0, S0=100.0, moneyness=(0.9, 1.1), taus_sessions=(10, 30),
          horizons=("5min", "1d"), steps_per_session=78)


@pytest.mark.parametrize("field, value", [
    ("n", 1), ("n", 10.0), ("n", True), ("sigma", 0.0), ("sigma", np.inf), ("mu", np.nan), ("mu", True),
    ("r", np.inf), ("S0", -1.0), ("moneyness", (1.1, 0.9)), ("moneyness", (0.9, 1.0, 1.1)),
    ("taus_sessions", (0.5,)), ("taus_sessions", (np.inf,)), ("horizons", ("2h",)), ("horizons", "1d"),
    ("steps_per_session", 7), ("steps_per_session", 0), ("session_minutes", 1440.0), ("half_spread", -0.01),
    ("overnight_fraction", 1.5), ("clock", "business"), ("seed", -1), ("seed", 1.0),
])
def test_bs_world_refusals_name_the_argument(field, value):
    with pytest.raises(ValueError, match=field):
        simulate_bs_world(**{**BS, field: value})


@pytest.mark.parametrize("field, value", [
    ("s", np.inf), ("sigma0", 0.0), ("eta_sd", -0.1), ("moves", (-1.0,)), ("moves", ()), ("moves", (np.nan,)),
    ("moneyness", (0.0,)), ("taus_sessions", (0.5,)), ("dt", 0.0), ("dt", True), ("seed", "a"),
])
def test_linear_world_refusals_name_the_argument(field, value):
    with pytest.raises(ValueError, match=field):
        simulate_linear_spot_vol_world(**_lin(**{field: value}))


def test_linear_world_refuses_non_positive_vol_and_heston_world_checks():
    with pytest.raises(ValueError, match="moves"):
        simulate_linear_spot_vol_world(**_lin(s=-20.0, moves=(0.02,)))
    from dlab.models.heston import HestonParams

    hp = HestonParams(kappa=2.0, theta=0.04, xi=0.5, rho=-0.7, v0=0.04)
    kw = dict(params=hp, lam=0.0, mu=0.0, r=0.0, q=0.0, S0=100.0, strikes=[100.0], taus=[0.1], horizons=("1d",),
              n_paths=2)
    for field, value in (("strikes", [0.0]), ("taus", [1 / (2 * A)]), ("n_paths", 0), ("mu", np.inf),
                         ("horizons", ("2d",))):
        with pytest.raises(ValueError, match=field):
            simulate_heston_world(**{**kw, field: value})


def test_planted_fixture_refusals():
    for field, value in (("loadings", [np.inf]), ("loadings", [[[0.1]]]), ("loadings", True), ("n_per_bucket", 1),
                         ("noise_sd", -1.0), ("seed", 2.5)):
        kw = dict(loadings=[0.1, 0.0], n_per_bucket=10, noise_sd=1.0)
        kw[field] = value
        with pytest.raises(ValueError, match=field):
            planted_exposure_panel(**kw)


# --------------------------------------------------------------------------------------------- SkewBeta duck typing
def _bad_skew_betas():
    """Review finding R4-IG-03: SkewBeta-shaped objects that the shared GR2 / ID5 rule refuses."""
    import types

    lab = "Q-model:smile_dynamics:sticky_delta"
    return {
        "no_beta_label": types.SimpleNamespace(rule="sticky_delta", beta=-0.8, measures={}),
        "blank_rule": types.SimpleNamespace(rule="   ", beta=-0.8, measures={"beta": (lab,)}),
        "two_labels": types.SimpleNamespace(rule="sticky_delta", beta=-0.8, measures={"beta": (lab, "P")}),
        "p_label": types.SimpleNamespace(rule="sticky_delta", beta=-0.8, measures={"beta": ("P",)}),
        "other_rule_label": types.SimpleNamespace(rule="sticky_delta", beta=-0.8,
                                                  measures={"beta": ("Q-model:smile_dynamics:sticky_strike",)}),
    }


@pytest.mark.parametrize("name", sorted(_bad_skew_betas()))
def test_identify_refuses_malformed_skew_beta(name):
    w = simulate_linear_spot_vol_world(**_lin())
    ps = build_pairs(w, horizons=("1d",), moneyness_edges=[0.9, 0.975, 1.025, 1.1], maturity_edges=[0.0, 0.1, 1.0])
    with pytest.raises(ValueError, match="spot_vol_beta"):
        identify(ps, regressions=("R2", "R6"), cov="classical", spot_vol_beta=_bad_skew_betas()[name])
