"""Figure tests for ``dlab.viz.roughvol`` (Phase 6 contract §8.3; catalog RV.C11): need matplotlib.

Every ``plot_rough_*`` function draws its data object exactly (artists found through their ``gid``): the
plotted x / y arrays equal the data object's (rtol 1e-15, NaN where the data is NaN), the caption is the data
object's (drawn once), series take the categorical slots in fixed order (never cycled) with references in
secondary / muted ink, the log axes are log where the figure says so, every figure renders headless (Agg)
from one seed and saves a PNG to ``tmp_path``, and a wrong data type raises ValueError naming ``d``.

The data objects are built on small synthetic inputs (one seeded ``simulate_rfsv`` run) for speed; their
numbers are pinned against ``_p6_oracle`` in ``test_roughvol_plot_data.py`` (this file tests the drawing).

Sources: Phase 6 interface contract §8.3, §13.4; SPEC_ROUGH_VOLATILITY Phase 4 (synthetic figures);
specs/COMPONENT_CATALOG.md RV.C11.
"""
from __future__ import annotations

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
plt = pytest.importorskip("matplotlib.pyplot")
from matplotlib.colors import to_hex  # noqa: E402  (after importorskip)
from matplotlib.figure import Figure  # noqa: E402

import dlab.viz.roughvol as VR  # noqa: E402
from dlab.roughvol.rfsv import simulate_rfsv  # noqa: E402
from dlab.tests._helpers import assert_close  # noqa: E402
from dlab.viz._style import INK, PALETTE  # noqa: E402
from dlab.viz.attribution import save_figure  # noqa: E402

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
SEED = 20261128
REF = dict(H=0.14, nu=0.3, alpha=5e-4, m=-5.0)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def data():
    daily = simulate_rfsv(800, steps_per_day=1, n_paths=1, seed=SEED, **REF)
    intraday = simulate_rfsv(400, steps_per_day=6, seed=SEED + 1, **REF)
    x = np.asarray(daily.log_sigma[0, 1:])
    rv = np.exp(2.0 * x)
    return {
        "scaling": VR.rough_scaling_data(x, input_scale="log_sigma", deltas=tuple(range(1, 21))),
        "increments": VR.rough_increments_data(x, lags=(1, 5, 25, 125, 250), bins=20),
        "autocov": VR.rough_autocov_data(x, H=0.14, deltas=tuple(range(1, 41))),
        "fsv": VR.rough_fsv_m2_data(deltas=(1, 2, 5, 10, 30)),
        "proxy": VR.rough_proxy_bias_data(intraday, deltas=tuple(range(1, 11))),
        "sigma": VR.rough_sigma_path_data(intraday),
        "vt": VR.rough_vt_data({"rfsv": rv, "iid": np.random.default_rng(SEED).permutation(rv)}, t_max=30),
        "acf": VR.rough_acf_data(x, nlags=20),
        "f_theta": VR.rough_f_theta_data(theta=np.geomspace(1e-3, 4.0, 31)),
        "m_delta": VR.rough_m_delta_data(deltas=tuple(range(1, 31))),
        "kernel": VR.rough_kernel_weights_data(K=200),
    }


PLOTS = {"scaling": VR.plot_rough_scaling, "increments": VR.plot_rough_increments, "autocov": VR.plot_rough_autocov,
         "fsv": VR.plot_rough_fsv_m2, "proxy": VR.plot_rough_proxy_bias, "sigma": VR.plot_rough_sigma_path,
         "vt": VR.plot_rough_vt, "acf": VR.plot_rough_acf, "f_theta": VR.plot_rough_f_theta,
         "m_delta": VR.plot_rough_m_delta, "kernel": VR.plot_rough_kernel_weights}


def _by_gid(fig, prefix):
    out = {}
    for a in fig.findobj(lambda x: isinstance(x.get_gid(), str) and x.get_gid().startswith(prefix)):
        out.setdefault(a.get_gid(), []).append(a)
    return out


def _one(fig, gid):
    found = _by_gid(fig, gid).get(gid, [])
    assert len(found) == 1, (gid, len(found))
    return found[0]


def _norm(text):
    return " ".join(str(text).split())


def _check_line(fig, gid, x, y, color=None):
    line = _one(fig, gid)
    lx = np.asarray(line.get_xdata(), dtype=float)
    ly = np.asarray(line.get_ydata(), dtype=float)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    assert lx.shape == x.shape and ly.shape == y.shape, gid
    assert_close(lx, x, rtol=1e-15, atol=1e-300, label=gid)
    fin = np.isfinite(y)
    assert (np.isfinite(ly) == fin).all(), gid
    assert_close(ly[fin], y[fin], rtol=1e-15, atol=1e-300, label=gid)
    if color is not None:
        assert to_hex(line.get_color()) == color, gid
    return line


@pytest.mark.parametrize("key", sorted(PLOTS))
def test_every_figure_saves_a_png_with_its_caption(data, key, tmp_path):
    fig = PLOTS[key](data[key])
    assert isinstance(fig, Figure)
    cap = _by_gid(fig, "caption")
    assert len(cap) == 1 and len(cap["caption"]) == 1
    assert _norm(cap["caption"][0].get_text()) == _norm(data[key].caption)
    text = _norm(data[key].caption)
    assert "(synthetic" in text or "closed form, no data" in text
    p = save_figure(fig, tmp_path / f"{key}.png")
    assert p.read_bytes()[:8] == PNG_MAGIC and p.stat().st_size > 10_000


@pytest.mark.parametrize("key", sorted(PLOTS))
def test_every_plot_refuses_another_data_type(data, key):
    other = data["fsv"] if key != "fsv" else data["kernel"]
    with pytest.raises(ValueError, match=r"\bd\b"):
        PLOTS[key](other)


def test_scaling_draws_points_lines_and_the_monofractal_line(data):
    d = data["scaling"]
    fig = VR.plot_rough_scaling(d)
    for i in range(d.q_grid.size):
        _check_line(fig, f"points:logm:{i}", d.log_delta, d.log_m[i], PALETTE[i])
        _check_line(fig, f"line:fit:{i}", d.log_delta, d.fitted[i], PALETTE[i])
    _check_line(fig, "points:zeta", d.q_grid, d.zeta, PALETTE[0])
    qh = _check_line(fig, "line:qH", d.q_grid, d.qH, INK["secondary"])
    assert qh.get_linestyle() != "-"


def test_increments_draw_one_histogram_and_normal_per_lag(data):
    d = data["increments"]
    fig = VR.plot_rough_increments(d)
    for j in range(d.lags.size):
        step = _one(fig, f"hist:{j}")
        vals, edges = step.get_data()[:2]
        assert_close(np.asarray(vals), d.density[j], rtol=1e-15, atol=1e-300)
        assert_close(np.asarray(edges), d.edges[j], rtol=1e-15, atol=1e-300)
        _check_line(fig, f"line:normal:{j}", d.centers[j], d.normal_pdf[j], INK["secondary"])
    visible = [ax for ax in fig.findobj(matplotlib.axes.Axes) if ax.get_visible()]
    assert len(visible) == d.lags.size                     # 5 lags on a 2 x 4 grid: 3 hidden


def test_autocov_draws_e8_e9_and_the_loglog_view(data):
    d = data["autocov"]
    fig = VR.plot_rough_autocov(d)
    _check_line(fig, "points:autocov", d.x, d.autocov, PALETTE[0])
    _check_line(fig, "line:e8", d.x, d.e8_fit, INK["secondary"])
    _check_line(fig, "points:logmp", d.x, d.log_mean_product, PALETTE[0])
    _check_line(fig, "line:e9", d.x, d.e9_fit, INK["secondary"])
    _check_line(fig, "points:loglog", d.log_delta, d.log_autocov, PALETTE[0])
    _check_line(fig, "line:loglog", d.log_delta, d.loglog_fit, INK["secondary"])


def test_fsv_m2_on_log_log_axes(data):
    d = data["fsv"]
    fig = VR.plot_rough_fsv_m2(d)
    fsv = _check_line(fig, "line:fsv", d.deltas, d.m2, PALETTE[0])
    _check_line(fig, "line:rfsv", d.deltas, d.rfsv_line, INK["secondary"])
    _check_line(fig, "line:two_var", d.deltas, np.full(d.deltas.shape, d.two_var), INK["muted"])
    assert fsv.axes.get_xscale() == "log" and fsv.axes.get_yscale() == "log"


def test_proxy_bias_draws_one_series_per_proxy(data):
    d = data["proxy"]
    fig = VR.plot_rough_proxy_bias(d)
    for j in range(len(d.kinds)):
        _check_line(fig, f"points:m2:{j}", d.log_delta, d.log_m2[j], PALETTE[j])
        _check_line(fig, f"line:fit:{j}", d.log_delta, d.fitted[j], PALETTE[j])
    texts = [t.get_text() for t in fig.findobj(matplotlib.legend.Legend)[0].get_texts()]
    assert [t.split(" (")[0] for t in texts] == list(d.kinds)


def test_sigma_path_and_vt_and_acf(data):
    d = data["sigma"]
    _check_line(VR.plot_rough_sigma_path(d), "line:sigma", d.times, d.sigma, PALETTE[0])
    v = data["vt"]
    fig = VR.plot_rough_vt(v)
    for j in range(len(v.names)):
        pts = _check_line(fig, f"points:vt:{j}", v.t, v.V[j], PALETTE[j])
        _check_line(fig, f"line:vtfit:{j}", v.t, v.fitted[j], PALETTE[j])
    assert pts.axes.get_xscale() == "log" and pts.axes.get_yscale() == "log"
    a = data["acf"]
    fig = VR.plot_rough_acf(a)
    for key, rho, se in (("level", a.rho_level, a.se_level), ("fd", a.rho_fd, a.se_fd)):
        _check_line(fig, f"points:acf_{key}", a.lags, rho, PALETTE[0])
        _check_line(fig, f"line:upper_{key}", a.lags, a.z * se, INK["secondary"])
        _check_line(fig, f"line:lower_{key}", a.lags, -a.z * se, INK["secondary"])


def test_appendix_c_and_kernel_figures(data):
    f = data["f_theta"]
    fig = VR.plot_rough_f_theta(f)
    line = _check_line(fig, "line:f_theta", f.theta, f.f, PALETTE[0])
    _check_line(fig, "points:marks", f.marks, f.f_marks, INK["secondary"])
    assert line.axes.get_xscale() == "log"
    m = data["m_delta"]
    fig = VR.plot_rough_m_delta(m)
    for j in range(m.windows.size):
        _check_line(fig, f"line:mdelta:{j}", m.log_delta, m.log_m[j], PALETTE[j])
        _check_line(fig, f"line:mfit:{j}", m.log_delta, m.fitted[j], PALETTE[j])
    k = data["kernel"]
    fig = VR.plot_rough_kernel_weights(k)
    for j in range(k.deltas.size):
        w = _check_line(fig, f"line:weights:{j}", k.k + 1.0, k.weights[j], PALETTE[j])
        _check_line(fig, f"line:mass:{j}", k.k + 1.0, k.cum_mass[j], PALETTE[j])
    assert w.axes.get_xscale() == "log" and w.axes.get_yscale() == "log"


def test_too_many_series_to_colour_raise():
    rng = np.random.default_rng(SEED)
    series = {f"s{i}": rng.lognormal(size=200) for i in range(len(PALETTE) + 1)}
    d = VR.rough_vt_data(series, t_max=10)
    with pytest.raises(ValueError, match="never cycled"):
        VR.plot_rough_vt(d)
