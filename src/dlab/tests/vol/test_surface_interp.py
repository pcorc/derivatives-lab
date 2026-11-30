"""``dlab.vol.surface``: strike interpolants and strike extrapolation (Phase 7 contract §2.2 rows SF-G8
"rho = 0 symmetry", SF-G6 "interpolants (DO-20)", "nodes and extrapolation"; SF6, SF8 c).

Goldens: Heston prices from the oracle's vectorized Gauss-Legendre Lewis pricer
(``_p7_oracle.surface.heston_call_gl`` / ``heston_put_gl``), the oracle bisection IV, the oracle's SF-G6
/ SF-G8 studies (``compute_golden``), and in-test scipy interpolants on the slice nodes. Never values
from the code under test.

Sources: SPEC_heston_pq_box_rates §5; SPEC_DERIVATIVES_LAB §3.9; catalog HP.C06; contract SF6, SF8;
ERRATA DO-20, HP-03, HP-25, HP-33.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.interpolate import CubicSpline, PchipInterpolator

from dlab.data.schemas import OptionChainSnapshot
from dlab.data.synthetic import bs_chain
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import surface as O
from dlab.vol.surface import FLAT_WING_LABEL, INTERPOLATIONS, build_surface

ASOF = "2026-01-02T21:00:00Z"


def _heston_snapshot(cfg, K):
    """Calls and puts at K priced by the oracle Lewis pricer, bid / ask = mid (1 -+ 1%)."""
    p = {k: cfg[k] for k in ("kappa", "theta", "xi", "rho", "v0")}
    S, r, q, T = cfg["S"], cfg["r"], cfg["q"], cfg["T"]
    C = O.heston_call_gl(S, K, T, r, q, **p)
    P = O.heston_put_gl(S, K, T, r, q, **p)
    n = K.size
    mid = np.concatenate([C, P])
    return OptionChainSnapshot(ASOF, "SYN", S, np.full(2 * n, T), np.concatenate([K, K]),
                               np.array(["call"] * n + ["put"] * n), 0.99 * mid, 1.01 * mid,
                               r=r, q=q, mid=mid)


# ------------------------------------------------------------------------------------------- SF-G8
def test_sfg8_rho_zero_smile_is_symmetric_in_k():
    """SF-G8 (HP-03, HP-25): Heston rho = 0, r = q = 0: iv(k) = iv(-k) at k = .05 / .1 / .2 (|diff| <=
    1e-10) and the node IVs equal the oracle's (atol 1e-9)."""
    cfg = O.SFG8
    F = cfg["S"]                                    # r = q = 0
    k = np.asarray(cfg["k"], float)
    K = np.sort(np.concatenate([F * np.exp(-k), [F], F * np.exp(k)]))
    surf = build_surface(_heston_snapshot(cfg, K), forward="snapshot")
    s = surf.slices[0]
    assert s.status == "ok" and s.K.size == 7
    assert_close(s.F, F, rtol=1e-15)
    iv_plus = surf.iv(F * np.exp(k), cfg["T"])
    iv_minus = surf.iv(F * np.exp(-k), cfg["T"])
    assert np.max(np.abs(iv_plus - iv_minus)) <= 1e-10
    g = O.compute_golden("SF-G8")
    assert_close(iv_plus, np.asarray(g["iv_plus"]), atol=1e-9, label="iv(+k)")
    assert_close(iv_minus, np.asarray(g["iv_plus"]), atol=1e-9, label="iv(-k) (OTM put leg)")


# ------------------------------------------------------------------------------------------- SF-G6
@pytest.fixture(scope="module")
def sfg6():
    cfg = O.SFG6
    p = {k: cfg[k] for k in ("kappa", "theta", "xi", "rho", "v0")}
    S, r, q, T = cfg["S"], cfg["r"], cfg["q"], cfg["T"]
    F = S * math.exp((r - q) * T)
    DF = math.exp(-r * T)
    kn = np.linspace(cfg["k_lo"], cfg["k_hi"], cfg["n_nodes"])
    snap = _heston_snapshot(cfg, F * np.exp(kn))
    kf = np.linspace(kn[0], kn[-1], cfg["n_true"])
    Kf = F * np.exp(kf)
    true_iv = O.iv_bisect(O.heston_call_gl(S, Kf, T, r, q, **p), F, Kf, T, DF, True)
    return {"snap": snap, "F": F, "T": T, "kf": kf, "true_iv": true_iv,
            "golden": O.compute_golden("SF-G6"),
            "surf": {kind: build_surface(snap, forward="snapshot", interpolation=kind)
                     for kind in INTERPOLATIONS}}


def _iv_on_grid(surf, kf, T):
    s = surf.slices[0]
    k = np.clip(kf, *s.k_range)                     # the grid ends equal the node ends up to roundoff
    return np.sqrt(surf.total_variance(k, T) / T)


def test_sfg6_nodes_equal_the_oracle_heston_nodes(sfg6):
    for kind, surf in sfg6["surf"].items():
        s = surf.slices[0]
        assert s.status == "ok" and np.all(s.code == "ok"), kind
        assert_close(s.w, np.asarray(sfg6["golden"]["node_w"]), rtol=1e-10, label=kind)


def test_sfg6_linear_has_butterfly_price_findings_at_the_first_three_interior_nodes(sfg6):
    """SF-G6 (DO-20): the linear interpolant's node kinks are price-convexity violations at k = -.275,
    -.2, -.125 (the oracle's flagged check-grid points); one finding per flagged run."""
    surf = sfg6["surf"]["linear"]
    found = [f for f in surf.arbitrage.findings if f.check == "butterfly_price"]
    oracle_k = np.asarray(sfg6["golden"]["linear"]["flagged_k_check_grid"])
    assert oracle_k.size == 3
    assert_close(oracle_k, [-0.275, -0.2, -0.125], atol=1e-12)
    assert_close(sorted(f.k for f in found), oracle_k, atol=1e-12)
    for f in found:
        assert f.slices == (0,) and f.magnitude > f.tol > 0.0
    assert not any(f.check == "butterfly_durrleman" for f in surf.arbitrage.findings)
    assert not surf.arbitrage.passed


@pytest.mark.parametrize("kind", ["pchip", "cubic"])
def test_sfg6_pchip_and_cubic_have_no_butterfly_finding(sfg6, kind):
    surf = sfg6["surf"][kind]
    g = sfg6["golden"][kind]
    assert g["flagged_k_check_grid"] == () and g["min_g_check_grid"] > 0.0
    checks = {f.check for f in surf.arbitrage.findings}
    assert "butterfly_price" not in checks and "butterfly_durrleman" not in checks
    # min g on the check grid: the oracle scan on the slice's own nodes. (The golden min_g is not
    # comparable to digits: every 50th check point is a node, where pchip / cubic w'' jumps, and
    # which side is evaluated depends on 1e-16 roundoff in the node k: pchip 0.1735 vs 0.1958.)
    s = surf.slices[0]
    scan = O.durrleman_scan(s.k, s.w, kind)
    assert_close(surf.arbitrage.min_g[0], scan["min_g"], rtol=1e-9)
    assert surf.arbitrage.min_g[0] > 0.0


@pytest.mark.parametrize("kind", INTERPOLATIONS)
def test_sfg6_iv_error_against_the_true_smile(sfg6, kind):
    """Max IV error vs the true Heston smile on a 4001-point grid <= 1.5 x the oracle's measured value
    (linear 0.745, pchip 0.522, cubic 0.146 vol pts)."""
    err = 100.0 * np.max(np.abs(_iv_on_grid(sfg6["surf"][kind], sfg6["kf"], sfg6["T"])
                                - sfg6["true_iv"]))
    measured = sfg6["golden"][kind]["max_iv_err_vol_pts"]
    assert err <= 1.5 * measured
    assert err >= 0.5 * measured                    # the same interpolant, not a better one


@pytest.mark.parametrize("kind", INTERPOLATIONS)
def test_interpolant_equals_the_declared_scipy_interpolant(kind, sfg6):
    """SF6: "pchip" = PchipInterpolator, "cubic" = natural CubicSpline, "linear" = np.interp on the
    slice nodes (k_i, w_i), value and derivatives (linear: right-segment slope, w'' = 0)."""
    s = sfg6["surf"][kind].slices[0]
    kq = np.linspace(s.k[0], s.k[-1], 97)
    if kind == "pchip":
        ref = PchipInterpolator(s.k, s.w)
        refs = [ref(kq), ref(kq, 1), ref(kq, 2)]
    elif kind == "cubic":
        ref = CubicSpline(s.k, s.w, bc_type="natural")
        refs = [ref(kq), ref(kq, 1), ref(kq, 2)]
    else:
        slopes = np.diff(s.w) / np.diff(s.k)
        j = np.clip(np.searchsorted(s.k, kq, side="right") - 1, 0, slopes.size - 1)
        refs = [np.interp(kq, s.k, s.w), slopes[j], np.zeros_like(kq)]
    for d, ref_d in enumerate(refs):
        assert_close(s.w_at(kq, derivative=d), ref_d, rtol=1e-13, atol=1e-15, label=f"{kind} d{d}")


# ----------------------------------------------------------------------------- nodes and extrapolation
@pytest.mark.parametrize("kind", INTERPOLATIONS)
def test_nodes_reproduced_by_every_interpolant(kind):
    K = np.arange(80.0, 121.0, 5.0)
    snap = bs_chain(100.0, 0.03, 0.01, lambda K, t: 0.2 + 0.1 * (K / 100.0 - 1.0) ** 2, [0.5], K)
    surf = build_surface(snap, interpolation=kind)
    s = surf.slices[0]
    assert surf.model_id == f"vol_surface:{kind}"
    assert_close(s.w_at(s.k), s.w, rtol=1e-15)
    assert_close(surf.iv(s.K, s.tau), s.iv, rtol=1e-15)


def test_extrapolation_none_raises_naming_K_and_the_range():
    snap = bs_chain(100.0, 0.03, 0.01, 0.2, [0.5], np.arange(80.0, 121.0, 5.0))
    surf = build_surface(snap)
    with pytest.raises(ValueError, match=r"K.*range") as exc:
        surf.iv(70.0, 0.5)
    assert "80" in str(exc.value) and "120" in str(exc.value)
    with pytest.raises(ValueError, match="k"):
        surf.total_variance(-1.0, 0.5)
    with pytest.raises(ValueError, match="k"):
        surf.slices[0].w_at(1.0)


@pytest.mark.parametrize("kind", INTERPOLATIONS)
def test_flat_extrapolation_holds_the_edge_iv_with_the_flat_wing_label(kind):
    """``extrapolation="flat"``: w = iv_edge^2 tau beyond each edge, derivatives 0, info measure
    "Q-model:flat_wing" and ``extrapolated`` True; inside the range the label is unchanged."""
    snap = bs_chain(100.0, 0.03, 0.01, lambda K, t: 0.2 - 0.1 * np.log(K / 100.0), [0.5],
                    np.arange(80.0, 121.0, 5.0))
    surf = build_surface(snap, interpolation=kind, extrapolation="flat")
    s = surf.slices[0]
    iv, info = surf.iv(np.array([10.0, 60.0, 100.0, 150.0, 1e4]), 0.5, return_info=True)
    assert_close(iv[[0, 1]], s.iv[0], rtol=1e-15)
    assert_close(iv[[3, 4]], s.iv[-1], rtol=1e-15)
    assert info["measure"].tolist() == [FLAT_WING_LABEL, FLAT_WING_LABEL, "traded", FLAT_WING_LABEL,
                                        FLAT_WING_LABEL]
    assert info["extrapolated"].tolist() == [True, True, False, True, True]
    kq = np.array([s.k[0] - 1.0, s.k[-1] + 1.0])
    assert_close(s.w_at(kq), [s.w[0], s.w[-1]], rtol=1e-15)
    assert_close(s.w_at(kq, derivative=1), [0.0, 0.0], atol=1e-300)
    assert_close(s.w_at(kq, derivative=2), [0.0, 0.0], atol=1e-300)
    assert surf.measures["iv_extrapolated"] == (FLAT_WING_LABEL,)
