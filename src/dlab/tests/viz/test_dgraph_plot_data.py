"""Plot data of ``dlab.viz.dgraph``: the relationship graph and D5 (contract §9.1, §9.2 DG-G6, DG-G7, DG-G8,
DG-G12 data part; ERRATA GV-31, GV-32, GV-33).

Golden source: ``dlab.tests._p8_oracle.dgraph`` (own CRR / Leisen-Reimer lattices and Black-Scholes; the
envelope; the exact edge-11 Kolmogorov distances; the 44-edge table). The D5 builder calls
``dlab.models.binomial.price`` and ``dlab.greeks.bsm.price``, so DG-G6 "dlab binomial.price matches at n 100 /
101 / 400 and LR 101 / 401" is checked here at rtol 1e-10. Order statements (GV-33): the OTM envelope slope in
[−1.15, −0.85] and the LR slope in [−2.15, −1.85]; at the money the even-n n·err tends to the oracle's −2.

Sources: SPEC_GREEKS §4.1, §4.5 D5; Phase 8 interface contract §0.3 DG3, DG5, FG1, §9.1, §9.2; ERRATA GV-31 …
GV-33.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.distributions.sampling import verify_edge, verify_graph
from dlab.tests._helpers import assert_close, loglog_slope
from dlab.tests._p8_oracle import dgraph as O
from dlab.viz import dgraph as G


# --------------------------------------------------------------------------------------------- #
# graph
# --------------------------------------------------------------------------------------------- #
def test_graph_data_counts_styles_and_footer():
    d = G.dg_graph_data()
    assert d.n_nodes == 21 and d.n_edges == 44 and tuple(d.node_names) == O.NODES
    assert d.edge_styles.count("loop") == 7 and d.edge_styles.count("dashed") == 10
    assert d.edge_styles.count("solid") == 27
    assert dict(d.type_counts) == O.type_counts()
    rows = [(int(i), d.node_names[s], d.node_names[t], ty) for i, s, t, ty in
            zip(d.edge_ids, d.edge_source, d.edge_target, d.edge_types)]
    assert tuple(rows) == O.EDGES
    assert set(d.edge_status) == {"not run"} and np.isnan(d.edge_statistic).all()
    assert "GV-31" in d.footer and "e^{−X/λ}" in d.footer and d.footer in d.caption
    assert d.edge_labels[38] == "e^{−X/λ}" and d.edge_printed[38] == "e^{−λX}"
    assert dict(d.measures) == {}                                 # measure-free (pure probability)


def test_graph_layout_is_fixed_and_distinct():
    d = G.dg_graph_data()
    assert d.node_xy.shape == (21, 2) and not d.node_xy.flags.writeable
    pts = {tuple(p) for p in d.node_xy.tolist()}
    assert len(pts) == 21
    gaps = [float(np.hypot(*(a - b))) for i, a in enumerate(d.node_xy) for b in d.node_xy[i + 1:]]
    assert min(gaps) > 0.9                                        # labels never collide
    assert_close(d.node_xy, G.dg_graph_data().node_xy, rtol=1e-15)


def test_graph_data_with_verdicts():
    vs = verify_graph(n=2000, seed=5)
    d = G.dg_graph_data(vs)
    assert d.edge_status.count("pass") == sum(v.passed for v in vs)
    assert_close(d.edge_statistic, [v.statistic for v in vs], rtol=1e-15, atol=1e-300)
    part = G.dg_graph_data([verify_edge(39, n=1000)])
    assert part.edge_status[38] in ("pass", "fail") and part.edge_status.count("not run") == 43
    with pytest.raises(ValueError, match="more than once"):
        G.dg_graph_data([vs[0], vs[0]])
    with pytest.raises(ValueError, match="verdicts"):
        G.dg_graph_data([1, 2])
    with pytest.raises(ValueError, match="verdicts"):
        G.dg_graph_data("all")


# --------------------------------------------------------------------------------------------- #
# D5
# --------------------------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def atm():
    return G.dg_d5_data(steps=tuple(range(10, 402)))


def _otm(Ns):
    p = O.D5_OTM
    return G.dg_d5_data(S=p["S"], K=p["K"], T=p["T"], r=p["r"], q=p["q"], sigma=p["sigma"], envelope_N=Ns)


@pytest.fixture(scope="module")
def otm():
    return _otm((50, 100, 200))                     # non-slow: windows to 400 steps (the N = 400 one is slow)


def _at(d, n):
    return float(d.crr[int(np.flatnonzero(d.steps == n)[0])])


def test_dg_g6_bs_and_lattices_equal_the_oracle(atm):
    assert_close(atm.bs, O.bs_price(**O.D5_ATM), rtol=1e-12)
    for n in (25, 50, 100, 101, 200, 400):
        assert_close(_at(atm, n), O.crr_price(**O.D5_ATM, n=n), rtol=1e-10)
    for n in (101, 401):
        i = int(np.flatnonzero(atm.lr_steps == n)[0])
        assert_close(atm.lr_error[i], O.lr_errors(O.D5_ATM, [n])[0], atol=1e-10)
        assert_close(atm.lr[i], O.lr_price(**O.D5_ATM, n=n), rtol=1e-10)
    assert (atm.lr_steps % 2 == 1).all() and atm.lr_steps.size == 196


def test_atm_even_n_error_tends_to_minus_two(atm):
    last = int(atm.steps[np.flatnonzero(atm.even)[-1]])
    assert last == 400
    ref = last * (O.crr_price(**O.D5_ATM, n=last) - O.bs_price(**O.D5_ATM))
    assert_close(atm.even_n_error_last, ref, rtol=1e-7)
    assert abs(atm.even_n_error_last + 2.0) < 0.01
    odd = atm.n_error[~atm.even]
    assert (odd[-20:] > 0).all() and (atm.n_error[atm.even][-20:] < 0).all()     # odd / even oscillation


def test_atm_envelope_equals_the_oracle(atm):
    assert_close(atm.envelope, [O.crr_envelope(O.D5_ATM, N) for N in (25, 50, 100, 200)], rtol=1e-9)
    assert_close(atm.envelope * atm.envelope_N, 2.0, rtol=0.05)


def test_dg_g7_otm_envelope_and_slopes(otm):
    assert_close(otm.bs, O.GOLDENS["DG-G7"].values["bs_otm"], rtol=1e-12)
    assert_close(otm.envelope, O.recompute_golden("DG-G7")["envelope_otm"][:3], rtol=1e-9)
    assert -1.15 <= otm.envelope_slope <= -0.85
    assert -2.15 <= otm.lr_slope <= -1.85
    # GV-33: the doubling-grid slope of the raw error is misleading off the money (≈ −0.67)
    grid = [25 * 2 ** j for j in range(5)]
    raw = loglog_slope(grid, O.crr_errors(O.D5_OTM, grid))
    assert raw > -0.85


@pytest.mark.slow
def test_dg_g7_full_otm_envelope_to_n_400():
    d = _otm((50, 100, 200, 400))
    assert_close(d.envelope, O.recompute_golden("DG-G7")["envelope_otm"], rtol=1e-9)
    assert -1.15 <= d.envelope_slope <= -0.85 and -2.15 <= d.lr_slope <= -1.85


def test_dg_g8_edge11_panel(atm):
    assert tuple(atm.edge11_n) == (10, 100, 1000)
    assert_close(atm.edge11_distance, O.GOLDENS["DG-G8"].values["p0.5"], rtol=1e-9)
    d3 = G.dg_d5_data(steps=tuple(range(10, 51)), envelope_N=(10, 20), edge11_p=0.3)
    assert_close(d3.edge11_distance, [O.binomial_normal_sup(n, 0.3) for n in (10, 100, 1000)], rtol=1e-9)


def test_d5_labels_units_and_read_only(atm):
    assert set(atm.measures) == {"crr", "crr_error", "n_error", "bs", "lr", "lr_error", "envelope",
                                 "even_n_error_last"}
    assert all(v == ("Q",) for v in atm.measures.values())
    assert "edge11_distance" not in atm.measures                   # measure-free distances
    for f in ("crr", "lr", "envelope", "steps", "even", "edge11_distance"):
        assert not getattr(atm, f).flags.writeable and f in atm.units
    assert "GV-33" in atm.caption and atm.diagnostics["model_ids"]["crr"]


def test_d5_put_and_validation():
    d = G.dg_d5_data(right="put", steps=tuple(range(10, 41)), envelope_N=(10, 20))
    assert_close(d.bs, O.bs_price(**O.D5_ATM, right="put"), rtol=1e-12)
    with pytest.raises(ValueError, match="steps"):
        G.dg_d5_data(steps=(10, 12, 14), envelope_N=(5,))
    with pytest.raises(ValueError, match="steps"):
        G.dg_d5_data(steps=(10, 9))
    with pytest.raises(ValueError, match="right"):
        G.dg_d5_data(right="straddle")
    with pytest.raises(ValueError, match="sigma"):
        G.dg_d5_data(sigma=0.0)
    with pytest.raises(ValueError, match="S"):
        G.dg_d5_data(S=float("nan"))
    with pytest.raises(ValueError, match="envelope_N"):
        G.dg_d5_data(envelope_N=(True,))
    with pytest.raises(ValueError, match="edge11_p"):
        G.dg_d5_data(edge11_p=1.0)
    assert math.isfinite(d.envelope_slope)
