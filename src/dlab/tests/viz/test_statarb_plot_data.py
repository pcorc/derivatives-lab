"""``dlab.viz.statarb`` plot data and figures (Phase 8 contract §0.3 FG1, §6.1, §6.2; catalog MS.C31, MS.C32).

Plot data are pure numpy, frozen, read-only, labelled "P", with a ``units`` entry for every numeric field and a
caption. Values are checked against the independent oracle ``_p8_oracle.statarb`` (MP edges and density, factor
count, AR(1) / OU fits by ``linregress``) and, for wrappers, against the wrapped library function (wiring). The
figures (matplotlib, the [plot] extra) render, carry their gids and save to ``tmp_path``; without matplotlib that
test skips (``pytest.importorskip("matplotlib")``, the extra). The MASTER Phase 4 tracking data are in
``tests/statarb/test_hedge_tracking.py`` (SA-G19).

Sources: Phase 8 interface contract §0.3 FG1, FG2, §6.1 (viz/statarb.py), §6.2; ERRATA MS-39, MS-40, MC15.
"""
from __future__ import annotations

import ast
import pathlib

import numpy as np
import pytest

import dlab.viz.statarb as VS
from dlab.statarb.cointegration import band_signals, rolling_s_score
from dlab.statarb.factors import corr_pca
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import statarb as O


@pytest.fixture(scope="module")
def planted():
    R = O.planted_factor_returns(300, 40, 3, 0.6, 77)[0]
    return R, corr_pca(R)


@pytest.fixture(scope="module")
def s_score():
    rng = np.random.default_rng(4)
    F = 0.01 * rng.standard_normal((160, 1))
    R = 0.0003 + 1.2 * F + 0.01 * rng.standard_normal((160, 2))
    rs = rolling_s_score(R, F, window=40)
    return rs, band_signals(rs.s)


def _sealed(d):
    assert d.measure == "P"
    for name in d.__dataclass_fields__:
        v = getattr(d, name)
        if isinstance(v, np.ndarray):
            assert not v.flags.writeable, name
            assert name in d.units, name
    assert isinstance(d.caption, str) and "Label P" in d.caption


def test_scree_data(planted):
    R, p = planted
    d = VS.sa_scree_data(p, n_show=10)
    _sealed(d)
    ref = O.mp_count(O.corr_pca(R)["eigenvalues"], 300, n_assets=40)
    assert d.k == ref["k"] == 3
    assert_close(d.lambda_plus, O.mp_edges(40 / 300)[1], rtol=1e-14)
    assert_close(d.eigenvalues, O.corr_pca(R)["eigenvalues"][:10], rtol=1e-10)
    assert_close(d.margins, ref["margins"][:10], rtol=1e-10, atol=1e-12)
    assert_close(d.index, np.arange(1, 11), rtol=1e-15)
    assert "MS-40" in d.caption
    assert VS.sa_scree_data(p, n_show=500).eigenvalues.size == 40
    r = VS.sa_scree_data(p, rescale_bulk=True)
    assert r.diagnostics["rescaled_bulk"] is True and r.sigma2 < 1.0


def test_mp_histogram_data(planted):
    R, p = planted
    d = VS.sa_mp_histogram_data(p, bins=40, n_grid=201)
    _sealed(d)
    lam = O.corr_pca(R)["eigenvalues"]
    q = 40 / 300
    lo, hi = O.mp_edges(q)
    assert_close((d.lambda_minus, d.lambda_plus, d.q), (lo, hi, q), rtol=1e-14)
    assert_close(d.pdf, O.mp_pdf(d.x, q), rtol=1e-13, atol=1e-300)
    mass = float(np.sum(d.density * np.diff(d.bin_edges)))
    inside = np.count_nonzero(lam <= d.bin_edges[-1])
    assert_close(mass, inside / 40, rtol=1e-12, label="histogram mass = share of eigenvalues in range")
    assert d.n_above == int(np.sum(lam > hi)) == 3
    assert_close(d.max_eigenvalue, lam[0], rtol=1e-10)
    assert_close(d.atom, 0.0, atol=1e-300)


def test_s_score_data(s_score):
    rs, bands = s_score
    d = VS.sa_s_score_data(rs, bands, column=1)
    _sealed(d)
    np.testing.assert_array_equal(d.s, np.asarray(rs.s)[:, 1])
    np.testing.assert_array_equal(d.position, np.asarray(bands.position)[:, 1])
    assert dict(d.thresholds) == dict(bands.thresholds) and d.window == 40
    with pytest.raises(ValueError, match="column"):
        VS.sa_s_score_data(rs, bands, column=2)
    with pytest.raises(ValueError, match="bands"):
        VS.sa_s_score_data(rs, rs)
    with pytest.raises(ValueError, match="shape"):
        VS.sa_s_score_data(rs, band_signals(np.asarray(rs.s)[:, 0]))


def test_ou_recovery_data_against_the_linregress_oracle():
    X = O.simulate_ou_exact(3000, 25.2, 0.02, 0.5, 11)
    d = VS.sa_ou_recovery_data(X, kappa=25.2, m=0.02, sigma=0.5, lengths=(60, 250, 1000, 3000, 9000))
    _sealed(d)
    assert_close(d.lengths, [60, 250, 1000, 3000], rtol=1e-15)
    for j, n in enumerate((60, 250, 1000, 3000)):
        ref = O.ou_from_ar1(X[:n])
        assert_close((d.b_hat[j], d.m_hat[j], d.sigma_hat[j], d.kappa_hat[j]),
                     (ref["b"], ref["m"], ref["sigma"], ref["kappa"]), rtol=1e-10, label=f"n {n}")
    b = np.exp(-25.2 / 252)
    nn = d.lengths - 1
    assert_close(d.b_true, b, rtol=1e-15)
    assert_close(d.b_se, np.sqrt((1 - b * b) / nn), rtol=1e-14)
    assert_close(d.b_kendall, b + np.array([O.kendall_bias(b, int(n)) for n in nn]), rtol=1e-14)
    assert "MS-39" in d.caption
    with pytest.raises(ValueError, match="lengths"):
        VS.sa_ou_recovery_data(X[:50], kappa=25.2, m=0.0, sigma=0.5, lengths=(60,))
    with pytest.raises(ValueError, match="kappa"):
        VS.sa_ou_recovery_data(X, kappa=0.0, m=0.0, sigma=0.5)


def test_builders_refuse_bad_inputs(planted):
    _, p = planted
    with pytest.raises(ValueError, match="pca"):
        VS.sa_scree_data(np.ones(3))
    with pytest.raises(ValueError, match="n_show"):
        VS.sa_scree_data(p, n_show=0)
    with pytest.raises(ValueError, match="bins"):
        VS.sa_mp_histogram_data(p, bins=1)


def test_module_rules():
    src = pathlib.Path(VS.__file__).read_text(encoding="utf-8")
    top = [n for n in ast.parse(src).body if isinstance(n, (ast.Import, ast.ImportFrom))]
    mods = [(n.module or "") if isinstance(n, ast.ImportFrom) else n.names[0].name for n in top]
    assert not [m for m in mods if m.split(".")[0] in ("matplotlib", "pandas")], mods
    assert not [m for m in mods if "statarb" in m], "statarb loads inside the builders"
    for name in VS.__all__:
        assert name.startswith(("sa_", "Sa", "plot_sa_")), name
        assert hasattr(VS, name), name


# --------------------------------------------------------------------------------------------- #
# figures (matplotlib: the [plot] extra)
# --------------------------------------------------------------------------------------------- #
def _gids(fig) -> set[str]:
    return {a.get_gid() for a in fig.findobj() if a.get_gid()}


def test_figures_render_and_save(planted, s_score, tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from dlab.viz.attribution import save_figure

    _, p = planted
    rs, bands = s_score
    y, x, beta = O.drifting_beta_pair(n=400)
    X = O.simulate_ou_exact(2000, 25.2, 0.02, 0.5, 11)
    figs = {
        "scree": (VS.plot_sa_scree(VS.sa_scree_data(p)), {"line:edge", "scatter:factors", "caption"}),
        "hist": (VS.plot_sa_mp_histogram(VS.sa_mp_histogram_data(p)), {"line:mp", "hist:eigenvalues"}),
        "s": (VS.plot_sa_s_score(VS.sa_s_score_data(rs, bands)), {"line:s", "line:position", "line:s_open_long"}),
        "ou": (VS.plot_sa_ou_recovery(VS.sa_ou_recovery_data(X, kappa=25.2, m=0.02, sigma=0.5)),
               {"line:b_hat", "line:kendall", "line:kappa_hat"}),
        "track": (VS.plot_sa_hedge_tracking(VS.sa_hedge_tracking_data(y, x, beta_true=beta)),
                  {"line:beta_true", "line:kalman", "line:rolling", "line:static", "line:quantile:0"}),
    }
    for name, (fig, gids) in figs.items():
        missing = gids - _gids(fig)
        assert not missing, (name, missing)
        path = save_figure(fig, tmp_path / f"{name}.png")
        assert path.stat().st_size > 10_000
        plt.close(fig)
    with pytest.raises(ValueError, match="d must be"):
        VS.plot_sa_scree(object())
