"""Plot data and figures of the Track A identification lab (``dlab.viz.identification``; contract §7.1, FG1).

Plot data (numpy only; runs on the numpy-1.26 floor): every builder reads the report it is given (wiring checked
against the report) and the plotted values are checked against independent references where one exists: the R6
scatter against ``_p8_oracle.ident.linear_world`` (rtol 1e-8), the power curves against the oracle's analytic
power and z_B (rtol 1e-12), the A1 bands against the scipy normal quantile. Labels: ``measures`` keys name fields,
every numeric field has a unit, arrays are read-only, the SkewBeta label is carried by the shadow series. Input
policy: wrong object types, planted reports, unknown horizons and missing regressions raise naming the argument.

Figures (skip without matplotlib, "missing extra: matplotlib"): each ``plot_id_*`` returns a Figure, carries its
series gids and saves to a PNG under ``tmp_path`` (never ``docs/``).

Sources: Phase 8 interface contract §0.3 FG1, ID5-ID8, §7.1, §7.2; SPEC_GREEKS §4.5 (A1-A4).
"""
from __future__ import annotations

import types

import numpy as np
import pytest
from scipy.stats import norm

from dlab.attribution.identification import identify
from dlab.attribution.panel import build_pairs
from dlab.attribution.synthetic import (planted_exposure_panel, simulate_bs_world, simulate_heston_world,
                                        simulate_linear_spot_vol_world)
from dlab.core.result import validate_measure
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import ident as O
from dlab.viz import identification as vi

A = 252.0
M_EDGES = [0.875, 0.925, 0.975, 1.025, 1.075, 1.125]
T_EDGES = np.array([0.0, 20.0, 60.0, 120.0]) / A


@pytest.fixture(scope="module")
def reports():
    bs = simulate_bs_world(n=1500, sigma=0.2, mu=0.0, r=0.0, q=0.0, S0=100.0, moneyness=(0.9, 1.1),
                           taus_sessions=(10, 30, 90), horizons=("5min", "1h", "1d"), steps_per_session=78, seed=5)
    bs_rep = identify(build_pairs(bs, horizons=("5min", "1h", "1d"), moneyness_edges=M_EDGES, maturity_edges=T_EDGES),
                      spot_vol_beta=-0.8)
    lin = simulate_linear_spot_vol_world(s=-0.8, sigma0=0.18, eta_sd=0.0, r=0.0, q=0.0, S0=100.0, moves=O.LINEAR_MOVES,
                                         moneyness=O.LINEAR_MONEYNESS, taus_sessions=O.TAUS_SESSIONS, dt=1 / A)
    lin_ps = build_pairs(lin, horizons=("1d",), moneyness_edges=M_EDGES, maturity_edges=T_EDGES)
    lin_rep = identify(lin_ps, regressions=("R2", "R6"), cov="classical", spot_vol_beta=-0.8)
    from dlab.models.heston import HestonParams

    hp = HestonParams(kappa=2.0, theta=0.04, xi=0.5, rho=-0.7, v0=0.04)
    he = simulate_heston_world(params=hp, lam=0.0, mu=0.05, r=0.0, q=0.0, S0=100.0, strikes=[90, 95, 100, 105, 110],
                               taus=np.array([10, 30, 90]) / A, horizons=("1d",), n_paths=100, seed=21)
    he_rep = identify(build_pairs(he, horizons=("1d",), moneyness_edges=M_EDGES, maturity_edges=T_EDGES),
                      spot_vol_beta=-0.8)
    return {"bs": bs_rep, "lin": lin_rep, "lin_pairs": lin_ps, "heston": he_rep}


def _check_labels_units(d):
    import dataclasses

    names = {f.name for f in dataclasses.fields(d)}
    labels = d.measures if hasattr(d, "measures") else {"*": (d.measure,)}
    for k, labs in labels.items():
        assert k == "*" or k in names, k
        for lab in labs:
            assert validate_measure(lab) == lab
    for f in dataclasses.fields(d):
        v = getattr(d, f.name)
        if isinstance(v, np.ndarray):
            assert not v.flags.writeable, f.name
            assert f.name in d.units, f.name
        elif isinstance(v, (float, int, bool)) and f.name not in ("units",):
            assert f.name in d.units, f.name
    assert d.caption and d.footer


def test_a1_reads_r1_loadings_and_bands(reports):
    rep = reports["bs"]
    d = vi.id_a1_recovery_data(rep)
    assert d.horizons == ("5min", "1h", "1d") and d.columns == ("delta", "gamma", "vega", "theta")
    for i, h in enumerate(d.horizons):
        r1 = rep.r1[h]
        assert_close(d.loadings[i, [0, 1, 3]], r1["loadings"], rtol=1e-15)
        assert np.isnan(d.loadings[i, 2]) and d.dropped[i] == ("vega",)
    z = norm.ppf(0.975)
    assert_close(d.band_z, z, rtol=1e-12)
    ok = np.isfinite(d.loadings)
    assert_close(d.lo[ok], (d.loadings - z * d.se)[ok], rtol=1e-12)
    assert_close(d.hi[ok], (d.loadings + z * d.se)[ok], rtol=1e-12)
    assert d.measures["loadings"] == ("Q", "P")
    _check_labels_units(d)
    with pytest.raises(ValueError, match="band_z"):
        vi.id_a1_recovery_data(rep, band_z=0.0)


def test_shadow_scatter_matches_the_oracle(reports):
    d = vi.id_shadow_scatter_data(reports["lin"], horizon="1d")
    ref = O.linear_world()
    assert_close(d.gamma_hat, ref["gamma_hat"], rtol=1e-8)
    assert_close(d.gamma_bs, ref["gamma_bs"], rtol=1e-8)
    assert_close(d.gamma_shadow, ref["gamma_sh"], rtol=1e-8)
    assert_close([d.corr_bs, d.corr_shadow], [ref["corr_bs"], ref["corr_sh"]], rtol=1e-8)
    assert d.improved is True and d.beta == -0.8 and d.beta_label == "P"
    assert d.measures["gamma_shadow"] == ("Q", "P")
    _check_labels_units(d)


def test_shadow_scatter_carries_a_skewbeta_label(reports):
    lab = "Q-model:smile_dynamics:sticky_local_vol"
    skew = types.SimpleNamespace(rule="sticky_local_vol", beta=-0.8, measures={"beta": (lab,)})
    rep = identify(reports["lin_pairs"], regressions=("R2", "R6"), cov="classical", spot_vol_beta=skew)
    d = vi.id_shadow_scatter_data(rep, horizon="1d")
    assert d.beta_label == lab and d.measures["gamma_shadow"] == ("Q", lab) and d.measures["beta"] == (lab,)


def test_a2_and_a4_read_their_reports(reports):
    he = reports["heston"]
    d2 = vi.id_a2_decile_data(he, horizon="1d")
    r5 = he.r5["1d"]
    assert d2.status == r5["status"] == "ok"
    assert_close(d2.decile_corr[np.isfinite(d2.decile_corr)],
                 np.asarray(r5["decile_corr"])[np.isfinite(r5["decile_corr"])], rtol=1e-15)
    np.testing.assert_array_equal(d2.decile_n, r5["decile_n"])
    np.testing.assert_array_equal(d2.decile, np.arange(1, 11))
    _check_labels_units(d2)
    na = vi.id_a2_decile_data(reports["bs"], horizon="1d")
    assert na.status == "not_applicable" and np.all(np.isnan(na.decile_corr)) and na.decile_n.sum() == 0
    d4 = vi.id_a4_world_compare_data(reports["bs"], he, horizon="1d")
    assert_close(d4.bs_gamma_hat, reports["bs"].r2["1d"]["gamma_hat"], rtol=1e-15)
    assert_close(d4.heston_gamma_bs, he.r2["1d"]["gamma_bs"], rtol=1e-15)
    assert_close(d4.heston_corr, he.r2["1d"]["corr_bs"], rtol=1e-15)
    assert np.isnan(d4.bs_loadings[2]) and np.all(np.isfinite(d4.heston_loadings))
    assert "as found" in d4.caption
    _check_labels_units(d4)


def test_power_curves_against_the_oracle():
    d = vi.id_power_data(ms=(9, 15, 45), alpha=0.05)
    assert d.deltas.shape == (121,) and d.power.shape == (3, 121)
    for row, m in zip(d.power, (9, 15, 45)):
        assert_close(row, O.bonferroni_power(d.deltas, m, 0.05), rtol=1e-12)
    assert_close(d.z_B, [O.z_B(m, 0.05) for m in (9, 15, 45)], rtol=1e-12)
    assert d.measure == "P"
    _check_labels_units(d)
    e = vi.id_power_data(ms=[15], alpha=0.01, deltas=[2.0, 4.0])
    assert_close(e.power[0], O.bonferroni_power(np.array([2.0, 4.0]), 15, 0.01), rtol=1e-12)


def test_builder_input_policy(reports):
    with pytest.raises(ValueError, match="report"):
        vi.id_a1_recovery_data({"r1": {}})
    planted = identify(planted_exposure_panel(loadings=[0.1, 0.0], n_per_bucket=20, noise_sd=1.0, seed=1),
                       regressions=("R2",))
    with pytest.raises(ValueError, match="report"):
        vi.id_a1_recovery_data(planted)
    with pytest.raises(ValueError, match="horizon"):
        vi.id_a2_decile_data(reports["heston"], horizon="5min")
    with pytest.raises(ValueError, match="R5"):
        vi.id_a2_decile_data(reports["lin"], horizon="1d")                       # R5 not requested
    with pytest.raises(ValueError, match="heston_report"):
        vi.id_a4_world_compare_data(reports["bs"], "x", horizon="1d")
    for bad in ((), (0,), (15, 15), (True,), "15", tuple(range(1, 10))):
        with pytest.raises(ValueError, match="ms"):
            vi.id_power_data(ms=bad)
    for a in (0.0, 1.0, True):
        with pytest.raises(ValueError, match="alpha"):
            vi.id_power_data(alpha=a)
    with pytest.raises(ValueError, match="deltas"):
        vi.id_power_data(deltas=[np.inf])


# --------------------------------------------------------------------------------------------- figures
def test_figures_render_and_save(reports, tmp_path):
    pytest.importorskip("matplotlib", reason="missing extra: matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    import matplotlib.pyplot as plt

    from dlab.viz.attribution import save_figure

    cases = [
        (vi.plot_id_a1_recovery, vi.id_a1_recovery_data(reports["bs"]), "a1:delta"),
        (vi.plot_id_a2_deciles, vi.id_a2_decile_data(reports["heston"], horizon="1d"), "a2:corr"),
        (vi.plot_id_a4_world_compare, vi.id_a4_world_compare_data(reports["bs"], reports["heston"], horizon="1d"),
         "a4:Black-Scholes world"),
        (vi.plot_id_shadow_scatter, vi.id_shadow_scatter_data(reports["lin"], horizon="1d"), "r6:shadow"),
        (vi.plot_id_power, vi.id_power_data(), "power:15"),
    ]
    for fn, d, gid in cases:
        fig = fn(d)
        assert isinstance(fig, Figure)
        gids = {a.get_gid() for a in fig.findobj() if a.get_gid()}
        assert gid in gids, (fn.__name__, sorted(g for g in gids if g))
        path = save_figure(fig, tmp_path / f"{fn.__name__}.png")
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and path.stat().st_size > 5000
        plt.close(fig)
    with pytest.raises(ValueError, match="IdA1RecoveryData"):
        vi.plot_id_a1_recovery(cases[1][1])
