"""``dlab.greeks.surfaces.option_shadow_surface`` (Phase 8 contract §0.3 GR2, §8.1, §8.2 GR-G8, GR-G9, GR-G11).

Shadow Delta / Gamma surfaces of one option under a spot-vol beta s:
Delta_sh = Delta + (s/S) vega, Gamma_sh = Gamma + 2 (s/S) vanna + (s/S)^2 volga (ERRATA GV-05).

* GR-G8: on the Helvia grid (K 7500, sigma .18, r = q = 0, S linspace(7200, 7800, 241), sessions
  geomspace(1, 60, 120)) the ratio Gamma_sh / Gamma lies in [0.635475, 1.378443] at s -0.8 and [0.211026,
  2.060051] at s -2, with no negative cell; it equals the closed form 1 - 2 s d2 sqrt(tau) + s^2 tau d1 d2
  (rtol 1e-12). Goldens: ``dlab.tests._p8_oracle.greeks.shadow_ratio_grid`` recomputed in-test.
* GR-G9: the three shadow cells (call, s -0.8, tau = n/252) and the position gamma_units N Gamma_sh with
  N = -1000 x 100 (display through ``dlab.greeks.units``) against ``_p8_oracle.greeks.shadow_cell`` (rtol 1e-12).
* GR-G11: the long-option Gamma_sh < 0 band edges in ln(S/K) at tau .25 / 1 / 2 (``shadow_band_roots``): just
  inside each edge Gamma_sh < 0, just outside > 0 (offset 1e-6 in ln(S/K)).
* Labels (GR2 / ID5): a float beta -> ("Q", "P") with beta_source "float"; a ``SpotVolBeta`` -> its latest, "P";
  a real ``SkewBeta`` built by ``vol.surface.skew_spot_vol_beta`` -> ("Q", "Q-model:smile_dynamics:<rule>"),
  never "P", with beta_source "skew" and the rule recorded; a duck-typed beta lacking ``.rule`` / ``.measures``,
  or with an empty rule, raises naming spot_vol_beta; no beta raises naming spot_vol_beta.

Sources: Phase 8 contract §0.3 GR2, ID5, §0.5, §8.1, §8.2; SPEC_GREEKS §3.6; ERRATA GV-05, GV-30.
"""
from __future__ import annotations

import inspect
import math
import types

import numpy as np
import pytest

from dlab.core.daycount import SESSIONS_PER_YEAR
from dlab.greeks import surfaces as SF
from dlab.greeks.shadow import trailing_spot_vol_beta
from dlab.greeks.units import ConventionSet
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import greeks as O

A = float(SESSIONS_PER_YEAR)
H = O.HELVIA
S_H = np.linspace(H["S_lo"], H["S_hi"], H["n_S"])
N_H = np.geomspace(H["sessions_lo"], H["sessions_hi"], H["n_sessions"])


def _helvia(beta, **kw):
    return SF.option_shadow_surface(S_H, H["K"], 0.0, 0.0, H["sigma"], 0.0, "call", spot_vol_beta=beta,
                                    y_axis="sessions", y_grid=N_H, **kw)


def test_shadow_fields_constant_and_signature():
    assert SF.SHADOW_FIELDS == ("delta_shadow", "gamma_shadow")
    names = list(inspect.signature(SF.option_shadow_surface).parameters)
    assert names == ["S_grid", "K", "T", "r", "sigma", "q", "right", "spot_vol_beta", "y_axis", "y_grid",
                     "quantity", "multiplier", "fields", "kind", "conventions", "tau_min_minutes",
                     "sessions_per_year"]
    names = list(inspect.signature(SF.book_shadow_surface).parameters)
    assert names == ["book", "snapshot", "spot_vol_beta", "spot_grid", "y_axis", "y_grid", "fields", "kind",
                     "conventions", "policy", "tau_min_minutes", "seed", "sessions_per_year"]


@pytest.mark.parametrize("beta", [-0.8, -2.0])
def test_gr_g8_ratio_range_on_helvia_grid(beta):
    sh = _helvia(beta, kind="raw")["gamma_shadow"].values
    g = SF.option_surface(S_H, H["K"], 0.0, 0.0, H["sigma"], y_axis="sessions", y_grid=N_H, fields=("gamma",),
                          kind="raw")["gamma"].values
    ratio = sh / g
    ref = O.shadow_ratio_grid(beta)
    assert_close(ratio, ref["ratio"], rtol=1e-12)
    assert_close(ratio, ref["closed"], rtol=1e-12, label="closed form 1 - 2 s d2 sqrt(tau) + s^2 tau d1 d2")
    assert_close([ratio.min(), ratio.max()], [ref["ratio_min"], ref["ratio_max"]], rtol=1e-12)
    stored = O.GOLDENS["GR-G8"].values[f"s{beta:g}"]
    assert_close([ratio.min(), ratio.max()], [stored["ratio_min"], stored["ratio_max"]], rtol=1e-11)
    assert int(np.count_nonzero(sh < 0.0)) == ref["negative_cells"] == 0


@pytest.mark.parametrize("S,n", O.SHADOW_CELLS)
def test_gr_g9_shadow_cells(S, n):
    ref = O.shadow_cell(S, n, -0.8)
    raw = SF.option_shadow_surface([S, S + 1.0], H["K"], 0.0, 0.0, H["sigma"], spot_vol_beta=-0.8,
                                   y_axis="sessions", y_grid=[n], kind="raw")
    assert_close(raw["gamma_shadow"].values[0, 0], ref["gamma_shadow"], rtol=1e-12)
    assert_close(raw["delta_shadow"].values[0, 0], ref["delta_shadow"], rtol=1e-12)
    disp = SF.option_shadow_surface([S, S + 1.0], H["K"], 0.0, 0.0, H["sigma"], spot_vol_beta=-0.8,
                                    y_axis="sessions", y_grid=[n], quantity=H["contracts"],
                                    multiplier=H["option_multiplier"])
    assert_close(disp["gamma_units_shadow"].values[0, 0], ref["gamma_shadow_units"], rtol=1e-12)
    assert_close(disp["delta_units_shadow"].values[0, 0], H["contracts"] * H["option_multiplier"]
                 * ref["delta_shadow"], rtol=1e-12)
    g = O.GOLDENS["GR-G9"].values[f"S{S:g}_n{n:g}"]
    assert_close(raw["gamma_shadow"].values[0, 0], g["gamma_shadow"], rtol=1e-11)


def test_display_keys_expand_and_match_units_layer():
    conv = ConventionSet(time_basis=252, futures_multiplier=50.0)
    disp = _helvia(-0.8, quantity=-1000.0, multiplier=100.0, conventions=conv)
    assert list(disp) == ["delta_units_shadow", "delta_dollars_shadow", "delta_futures_shadow",
                          "gamma_units_shadow", "gamma_pnl_1pct_shadow", "gamma_futures_1pct_shadow"]
    raw = _helvia(-0.8, kind="raw")
    N = -100000.0
    SS = S_H[:, None]
    assert_close(disp["delta_dollars_shadow"].values, N * raw["delta_shadow"].values * SS, rtol=1e-13)
    assert_close(disp["delta_futures_shadow"].values, N * raw["delta_shadow"].values / 50.0, rtol=1e-13)
    assert_close(disp["gamma_pnl_1pct_shadow"].values, N * 0.5 * raw["gamma_shadow"].values * (0.01 * SS) ** 2,
                 rtol=1e-13)
    assert "shadow" in disp["gamma_units_shadow"].units
    only = _helvia(-0.8, fields=("gamma_units_shadow",))
    assert list(only) == ["gamma_units_shadow"]


def test_gr_g11_negative_shadow_gamma_band():
    K = 7500.0
    for tau in (0.25, 1.0, 2.0):
        lo, hi = O.shadow_band_roots(tau, -0.8, 0.18)
        stored = O.GOLDENS["GR-G11"].values[f"tau{tau:g}"]
        assert_close([lo, hi], stored, rtol=1e-11)
        x = np.array([lo - 1e-6, lo + 1e-6, 0.5 * (lo + hi), hi - 1e-6, hi + 1e-6])
        surf = SF.option_shadow_surface(K * np.exp(x), K, 0.0, 0.0, 0.18, spot_vol_beta=-0.8, y_axis="tau",
                                        y_grid=[tau], kind="raw", fields=("gamma_shadow",))
        v = surf["gamma_shadow"].values[:, 0]
        assert v[0] > 0.0 and v[1] < 0.0 and v[2] < 0.0 and v[3] < 0.0 and v[4] > 0.0, (tau, v)


def test_float_beta_labels():
    s = _helvia(-0.8, kind="raw")["gamma_shadow"]
    assert s.measure is None and tuple(s.measures["values"]) == ("Q", "P")
    d = s.diagnostics
    assert d["beta_source"] == "float" and d["rule"] is None
    assert_close(d["beta"], -0.8, rtol=1e-15)
    assert d["beta_label"] == "P"
    assert s.vol_move == "sticky_strike"


def test_spot_vol_beta_object_uses_latest():
    rng = np.random.default_rng(7)
    ret = rng.normal(0.0, 0.01, 300)
    spot = 100.0 * np.cumprod(np.r_[1.0, 1.0 + ret])
    iv = 0.2 + np.r_[0.0, np.cumsum(-0.5 * ret + rng.normal(0.0, 0.002, 300))]
    b = trailing_spot_vol_beta(spot, iv, window=60)
    s = _helvia(b, kind="raw")["gamma_shadow"]
    f = _helvia(b.latest, kind="raw")["gamma_shadow"]
    assert_close(s.values, f.values, rtol=1e-15)
    assert tuple(s.measures["values"]) == ("Q", "P")
    assert s.diagnostics["beta_source"] == "spot_vol_beta"


def _skew_beta(rule):
    from dlab.data.synthetic import bs_chain
    from dlab.tests._p7_oracle import surface as SO
    from dlab.vol.surface import build_surface, skew_spot_vol_beta

    S, r, q = 100.0, 0.03, 0.01
    tau = SO.SFG9["tau"]
    F = S * math.exp((r - q) * tau)
    x = np.linspace(-SO.SFG9["half_width"], SO.SFG9["half_width"], SO.SFG9["n_strikes"])

    def sigma(K, t):
        return SO.log_moneyness_skew_sigma(K, S * np.exp((r - q) * t))

    snap = bs_chain(S, r, q, sigma, [tau], F * (1.0 + x), rel_spread=0.02)
    return skew_spot_vol_beta(build_surface(snap), tau, rule=rule)


@pytest.mark.parametrize("rule", ["sticky_moneyness", "sticky_local_vol"])
def test_skew_beta_is_unwrapped_and_relabelled(rule):
    sb = _skew_beta(rule)
    label = f"Q-model:smile_dynamics:{rule}"
    assert tuple(sb.measures["beta"]) == (label,)
    surf = _helvia(sb, kind="raw")
    plain = _helvia(float(sb.beta), kind="raw")
    for f in SF.SHADOW_FIELDS:
        s = surf[f]
        assert tuple(s.measures["values"]) == ("Q", label)
        assert "P" not in s.measures["values"]
        assert s.diagnostics["beta_source"] == "skew" and s.diagnostics["rule"] == rule
        assert s.diagnostics["beta_label"] == label
        assert_close(s.values, plain[f].values, rtol=1e-15)


def test_bad_beta_objects_raise_naming_spot_vol_beta():
    with pytest.raises(ValueError, match="spot_vol_beta"):
        _helvia(None)
    with pytest.raises(TypeError, match="spot_vol_beta"):      # required keyword of the §8.1 signature
        SF.option_shadow_surface(S_H, 7500.0, 0.0, 0.0, 0.18, y_axis="sessions", y_grid=N_H)
    no_rule = types.SimpleNamespace(beta=-0.1, measures={"beta": ("Q-model:smile_dynamics:x",)})
    no_measures = types.SimpleNamespace(beta=-0.1, rule="sticky_moneyness")
    empty_rule = types.SimpleNamespace(beta=-0.1, rule="", measures={"beta": ("Q-model:smile_dynamics:x",)})
    no_beta_label = types.SimpleNamespace(beta=-0.1, rule="sticky_moneyness", measures={"skew": ("Q",)})
    for bad in (no_rule, no_measures, empty_rule, no_beta_label, True, np.inf, np.nan, [-0.8, -0.5], "-0.8"):
        with pytest.raises(ValueError, match="spot_vol_beta"):
            _helvia(bad)


def test_unknown_fields_and_kind_raise():
    with pytest.raises(ValueError, match="fields"):
        _helvia(-0.8, fields=("gamma",))
    with pytest.raises(ValueError, match="fields"):
        _helvia(-0.8, kind="raw", fields=("gamma_units_shadow",))
    with pytest.raises(ValueError, match="kind"):
        _helvia(-0.8, kind="dollars")


def test_zero_beta_is_the_plain_surface():
    sh = _helvia(0.0, kind="raw")
    g = SF.option_surface(S_H, H["K"], 0.0, 0.0, H["sigma"], y_axis="sessions", y_grid=N_H,
                          fields=("delta", "gamma"), kind="raw")
    assert_close(sh["delta_shadow"].values, g["delta"].values, rtol=1e-15)
    assert_close(sh["gamma_shadow"].values, g["gamma"].values, rtol=1e-15)


def test_other_axes_and_clamp_carried():
    s = SF.option_shadow_surface([90.0, 100.0, 110.0], 100.0, 0.5, 0.02, 0.2, 0.01, "put", spot_vol_beta=-0.5,
                                 y_axis="vol_shift", y_grid=[-0.05, 0.0, 0.05], kind="raw")
    assert s["gamma_shadow"].y_name == "vol_shift"
    t = SF.option_shadow_surface([90.0, 100.0], 100.0, 0.5, 0.02, 0.2, spot_vol_beta=-0.5, y_axis="tau",
                                 y_grid=[0.0, 0.1], kind="raw")
    assert t["gamma_shadow"].n_clamped == 2 and np.isfinite(t["gamma_shadow"].values).all()


@pytest.mark.parametrize("name", ["blank_rule", "p_label", "other_rule_label", "two_labels", "no_beta_label"])
def test_malformed_skew_beta_is_refused_like_identify(name):
    """Review finding R4-IG-03: the same refusals as ``identify`` (shared GR2 / ID5 rule)."""
    lab = "Q-model:smile_dynamics:sticky_delta"
    bad = {
        "no_beta_label": types.SimpleNamespace(rule="sticky_delta", beta=-0.8, measures={}),
        "blank_rule": types.SimpleNamespace(rule="   ", beta=-0.8, measures={"beta": (lab,)}),
        "two_labels": types.SimpleNamespace(rule="sticky_delta", beta=-0.8, measures={"beta": (lab, "P")}),
        "p_label": types.SimpleNamespace(rule="sticky_delta", beta=-0.8, measures={"beta": ("P",)}),
        "other_rule_label": types.SimpleNamespace(rule="sticky_delta", beta=-0.8,
                                                  measures={"beta": ("Q-model:smile_dynamics:sticky_strike",)}),
    }[name]
    with pytest.raises(ValueError, match="spot_vol_beta"):
        _helvia(bad)
