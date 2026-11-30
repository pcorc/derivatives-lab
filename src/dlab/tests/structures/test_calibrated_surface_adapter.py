"""CalibratedSurfaceAdapter (Phase 7 contract §0.3 RC3, §7.2 rows "adapter", "adapter plug solve",
"adapter limitation", RC-G4; catalog DO.C03; ERRATA DO-17, DO-26, GP-27).

References are independent of the adapter: the generating ``mock_skew`` marks, the surface's own query
``VolSurface.iv`` (B1, the interpolant the adapter wraps), ``SliceFits.model_smile`` (B2) for calibrated
sources, the Phase 5 oracle Black-Scholes (``_p5_oracle.bs``) + scipy ``brentq`` for the plug, and the
Heston CF pricer (``HestonPricer``) for RC-G4. Comparisons of the adapter with the very query it wraps are
wiring checks (named ``test_wiring_*``), each paired with an independent check.

Heston quotes for RC-G4 come from the ``_p7_oracle.calib`` Lewis pricer + bisection IVs on the mock market
(spot 745.38, r .042, q .0118), never from the code under test.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from scipy.optimize import brentq

from dlab.calibration import least_squares as ls
from dlab.calibration.heston import fit_heston
from dlab.core.result import validate_measure
from dlab.data.synthetic import bs_chain
from dlab.models.heston import FellerWarning
from dlab.structures.fixtures import MOCK_MARKET, TICKET_A, mock_skew, ticket_a_terms
from dlab.structures.marks import CalibratedSurfaceAdapter, ShiftedMarks, VolMarks
from dlab.structures.pricing import BSMarksPricer, HestonPricer
from dlab.structures.roll import solve_plug
from dlab.tests._helpers import assert_close
from dlab.tests._p5_oracle import bs as oracle_bs
from dlab.tests._p7_oracle import calib as oc
from dlab.tests.calibration.test_harness_merton import merton_problem, quotes_from
from dlab.vol.implied import REASON_CODES
from dlab.vol.surface import build_surface

S0, R, Q, T = MOCK_MARKET["spot"], MOCK_MARKET["r"], MOCK_MARKET["q"], MOCK_MARKET["term_years"]
L = TICKET_A["reference"]
BRACKET = (1.01, 1.45)
HESTON_TRUTH = {"kappa": 2.0, "theta": 0.0256, "xi": 0.5, "rho": -0.7, "v0": 0.0256}
RC_G4_TAUS = (0.5, T)                         # T = Ticket A's term (term_years 1.0, the mock clock)


def _ratio(role: str) -> float:
    return next(leg["strike_ratio"] for leg in TICKET_A["legs"] if leg["role"] == role)


# --------------------------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------------------------- #
def _mock_chain():
    sk = mock_skew()
    K = np.linspace(0.5, 1.5, 41) * L
    return bs_chain(S0, R, Q, lambda K_, t: sk(K_), [T], K)


@pytest.fixture(scope="module")
def surface():
    return build_surface(_mock_chain(), interpolation="pchip", extrapolation=None)


@pytest.fixture(scope="module")
def flat_surface():
    return build_surface(_mock_chain(), interpolation="pchip", extrapolation="flat")


@pytest.fixture(scope="module")
def adapter(surface):
    return CalibratedSurfaceAdapter(surface, tau=T)


@pytest.fixture(scope="module")
def merton_slices():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ls.IdentifiabilityWarning)
        return ls.calibrate(merton_problem(), scope="per_slice",
                            x0=dict(zip(oc.MERTON_NAMES, oc.MERTON_CHG1)), n_starts=0)


@pytest.fixture(scope="module")
def heston_fit():
    """RC-G4 quotes: two slices (.5, T) x 15 strikes over 0.7-1.4 L, oracle Lewis IVs, joint refit from
    x0 = truth (n_starts=0). The truth violates Feller (2 kappa theta - xi^2 = -0.1476): one
    FellerWarning."""
    K = np.linspace(0.7, 1.4, 15) * L
    design = oc.QuoteDesign(np.repeat(RC_G4_TAUS, K.size), np.tile(K, len(RC_G4_TAUS)), S=S0, r=R, q=Q)
    iv = np.asarray(oc.heston_quotes(tuple(HESTON_TRUTH.values()), design).iv, float)
    quotes = quotes_from(design, iv, "vega", asof="2026-07-17T20:00:00Z", snapshot_id="oracle:rc_g4")
    with pytest.warns(FellerWarning):
        return fit_heston(quotes, scope="joint", x0=dict(HESTON_TRUTH), n_starts=0)


# --------------------------------------------------------------------------------------------- #
# protocol, construction, labels
# --------------------------------------------------------------------------------------------- #
def test_is_volmarks_with_frozen_attributes(adapter, surface):
    assert isinstance(adapter, VolMarks)
    assert adapter.name == "calibrated_surface" and adapter.kind == "surface"
    assert adapter.tau == T and isinstance(adapter.tau, float)
    assert_close(adapter.forward, S0 * math.exp((R - Q) * T), rtol=1e-12)
    assert adapter.strike_range == surface.strike_range(T)
    assert adapter.model_id == surface.model_id
    with pytest.raises(AttributeError):
        adapter.forward = 1.0
    named = CalibratedSurfaceAdapter(surface, tau=T, name="spy_jul27")
    assert named.name == "spy_jul27"


def test_labels_follow_the_source(adapter, flat_surface, merton_slices, heston_fit):
    assert adapter.measure == "Q-model-free"
    assert CalibratedSurfaceAdapter(flat_surface, tau=T).measure == "Q-model:flat_wing"
    assert CalibratedSurfaceAdapter(merton_slices, tau=0.5).measure == "Q-model:merton"
    h = CalibratedSurfaceAdapter(heston_fit, tau=T)
    assert h.measure == "Q-model:heston" and h.model_id == "heston" and h.strike_range is None
    for a in (adapter, h):
        assert validate_measure(a.measure) == a.measure


def test_bs_marks_pricer_keeps_its_q_label(adapter):
    """GP-27: the price is Black-Scholes at the marks, so the pricer stays "Q"; the marks carry the source
    label."""
    p = BSMarksPricer(spot=S0, r=R, q=Q, T=T, marks=adapter)
    assert p.measure == "Q" and adapter.measure == "Q-model-free"


@pytest.mark.parametrize("bad", [None, 0.2, {"iv": 1}, "surface"])
def test_unusable_source_raises_naming_source(bad):
    with pytest.raises(ValueError, match="source"):
        CalibratedSurfaceAdapter(bad, tau=T)


@pytest.mark.parametrize("tau", [0.0, -1.0, math.nan, math.inf, True, "1.0"])
def test_bad_tau_raises_naming_tau(surface, tau):
    with pytest.raises(ValueError, match="tau"):
        CalibratedSurfaceAdapter(surface, tau=tau)


def test_tau_must_be_a_fitted_slice_for_model_sources(merton_slices):
    with pytest.raises(ValueError, match="tau"):
        CalibratedSurfaceAdapter(merton_slices, tau=0.7)


def test_bad_name_raises(surface):
    with pytest.raises(ValueError, match="name"):
        CalibratedSurfaceAdapter(surface, tau=T, name="")


def test_forward_is_frozen_at_construction(surface, merton_slices):
    """DO-17 / S9: the adapter reads F once (the source's slice forward)."""
    a = CalibratedSurfaceAdapter(surface, tau=T)
    assert_close(a.forward, surface.forward(T), rtol=1e-15)
    m = CalibratedSurfaceAdapter(merton_slices, tau=1.0)
    assert_close(m.forward, 100.0 * math.exp(0.02 * 1.0), rtol=1e-12)      # oracle design F (S 100, r-q .02)


# --------------------------------------------------------------------------------------------- #
# surface sources
# --------------------------------------------------------------------------------------------- #
def test_node_strikes_return_node_ivs(adapter, surface):
    sl = surface.slice_at(T)
    K = np.asarray(sl.K)
    assert_close(adapter(K), np.asarray(sl.iv), rtol=1e-12, label="node IVs")
    # and those are the generating marks (independent of the surface code: BS chain at mock_skew)
    assert_close(adapter(K), mock_skew()(K), rtol=1e-10, label="generating skew")


def test_wiring_between_nodes_is_the_surface_query(adapter, surface):
    K = np.linspace(0.55, 1.45, 37) * L
    assert_close(adapter(K), np.asarray(surface.iv(K, T)), rtol=1e-15, atol=1e-15)


def test_between_nodes_close_to_the_generating_skew(adapter):
    """Independent check of the interpolated marks: PCHIP in k on 41 nodes of a smooth skew is within
    5e-5 vol of the generating marks (a tolerance on interpolation error, not on the code)."""
    K = np.linspace(0.505, 1.495, 199) * L
    assert np.max(np.abs(adapter(K) - mock_skew()(K))) < 5e-5


def test_spot_change_does_not_move_the_marks(adapter):
    K = np.array([0.9, 1.0, 1.1, 1.3]) * L
    a = BSMarksPricer(spot=S0, r=R, q=Q, T=T, marks=adapter)
    b = BSMarksPricer(spot=1.1 * S0, r=R, q=Q, T=T, marks=adapter)
    assert_close(a.leg_sigma(K, role="cap"), b.leg_sigma(K, role="cap"), rtol=1e-15, atol=1e-15)


def test_outside_the_range_raises_naming_k_without_extrapolation(adapter):
    lo, hi = adapter.strike_range
    with pytest.raises(ValueError, match="K"):
        adapter(0.99 * lo)
    with pytest.raises(ValueError, match="K"):
        adapter(np.array([L, 1.01 * hi]))


def test_flat_extrapolation_returns_the_edge_iv(flat_surface):
    a = CalibratedSurfaceAdapter(flat_surface, tau=T)
    lo, hi = a.strike_range
    sl = flat_surface.slice_at(T)
    assert_close(a(0.5 * lo), float(np.asarray(sl.iv)[0]), rtol=1e-12)
    assert_close(a(2.0 * hi), float(np.asarray(sl.iv)[-1]), rtol=1e-12)


# --------------------------------------------------------------------------------------------- #
# R1 shapes and input policy
# --------------------------------------------------------------------------------------------- #
def test_r1_shapes(adapter):
    v = adapter(L)
    assert isinstance(v, float)
    assert adapter(np.array([L])).shape == (1,)
    grid = np.array([[0.9, 1.0], [1.1, 1.2]]) * L
    out = adapter(grid)
    assert out.shape == (2, 2)
    assert_close(out.ravel(), adapter(grid.ravel()), rtol=1e-15, atol=1e-15)
    assert_close(adapter([L, 1.1 * L]), adapter(np.array([L, 1.1 * L])), rtol=1e-15, atol=1e-15)


@pytest.mark.parametrize("bad", [0.0, -L, math.inf, -math.inf, np.array([L, math.inf]), np.array([L, 0.0])])
def test_bad_strikes_raise_naming_k(adapter, merton_slices, bad):
    with pytest.raises(ValueError, match="K"):
        adapter(bad)
    with pytest.raises(ValueError, match="K"):
        CalibratedSurfaceAdapter(merton_slices, tau=0.5)(bad)


def test_nan_propagates(adapter, merton_slices):
    out = adapter(np.array([L, math.nan, 1.1 * L]))
    assert np.isnan(out[1]) and np.isfinite(out[[0, 2]]).all()
    assert math.isnan(adapter(math.nan))
    m = CalibratedSurfaceAdapter(merton_slices, tau=0.5)
    v, info = m.iv_info(np.array([100.0, math.nan]))
    assert np.isnan(v[1]) and np.isfinite(v[0]) and info["code"][1] == "nan_input"


def test_masked_arrays_raise(adapter):
    with pytest.raises(ValueError, match="K"):
        adapter(np.ma.array([L, 1.1 * L], mask=[False, True]))


def test_shifted_adds_dv(adapter):
    K = np.array([0.8, 1.0, 1.2]) * L
    s = adapter.shifted(0.01)
    assert isinstance(s, ShiftedMarks) and isinstance(s, VolMarks)
    assert_close(s(K), adapter(K) + 0.01, rtol=1e-15, atol=1e-15)
    assert_close(s.shifted(-0.01)(K), adapter(K), rtol=1e-15, atol=1e-15)


# --------------------------------------------------------------------------------------------- #
# calibrated (model) sources
# --------------------------------------------------------------------------------------------- #
def test_merton_slice_fits_source_is_model_smile(merton_slices):
    K = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    for tau in (0.25, 0.5, 1.0):
        a = CalibratedSurfaceAdapter(merton_slices, tau=tau)
        assert_close(a(K), np.asarray(merton_slices.model_smile(K, tau)), rtol=1e-12, label=f"tau {tau}")
        assert a.strike_range is None


def test_merton_marks_reproduce_the_oracle_prices(merton_slices):
    """Independent: BS at the adapter's marks equals the oracle Merton series price at the fitted
    parameters (OTM legs, the CH-G1 truth refit; rtol 1e-8)."""
    tau = 0.5
    a = CalibratedSurfaceAdapter(merton_slices, tau=tau)
    K = np.array([85.0, 95.0, 105.0, 115.0])
    call = K >= a.forward
    p = merton_slices.results[1].params
    ref = oc.merton_price(100.0, K, tau, 0.03, 0.01, p["sigma"], p["lam"], p["mu_j"], p["delta"], call=call)
    got = np.where(call, oracle_bs(100.0, K, tau, 0.03, a(K), 0.01, "call"),
                   oracle_bs(100.0, K, tau, 0.03, a(K), 0.01, "put"))
    assert_close(got, ref, rtol=1e-8)


def test_model_source_deep_strike_is_nan_with_the_iv_code(heston_fit):
    """RC3: at K = 0.01 F the Heston price is forward intrinsic to ~1e-12 and its IV is not invertible:
    NaN plus the implied_vol code, never a value."""
    a = CalibratedSurfaceAdapter(heston_fit, tau=T)
    Kd = 0.01 * a.forward
    v, info = a.iv_info(Kd)
    assert math.isnan(v) and math.isnan(a(Kd))
    assert info["code"] != "ok" and info["code"] in REASON_CODES
    arr, info2 = a.iv_info(np.array([Kd, L]))
    assert np.isnan(arr[0]) and np.isfinite(arr[1]) and info2["code"].tolist()[1] == "ok"


# --------------------------------------------------------------------------------------------- #
# plug solve through the adapter (Ticket A)
# --------------------------------------------------------------------------------------------- #
def _reference_plug(sigma_of_k) -> float:
    """Independent plug: brentq on the oracle BS package value
    Pi(K) = C(K_d, sigma_d) + P(K_a, sigma(K_a)) - P(K_b, sigma(K_b)) - C(K, sigma(K)) = m ref."""
    sk = mock_skew()
    Kd, Ka, Kb = _ratio("deep") * L, _ratio("buffer_start") * L, _ratio("buffer_end") * L
    fixed = (oracle_bs(S0, Kd, T, R, sk(Kd), Q, "call") + oracle_bs(S0, Ka, T, R, sigma_of_k(Ka), Q, "put")
             - oracle_bs(S0, Kb, T, R, sigma_of_k(Kb), Q, "put"))
    budget = TICKET_A["multiplier"] * TICKET_A["reference"]

    def g(K):
        return fixed - oracle_bs(S0, K, T, R, sigma_of_k(K), Q, "call") - budget

    return brentq(g, BRACKET[0] * L, BRACKET[1] * L, xtol=1e-12, rtol=1e-15, maxiter=200)


def test_plug_solve_through_the_adapter(adapter, surface):
    terms = ticket_a_terms(term_years=T)
    pricer = BSMarksPricer(spot=S0, r=R, q=Q, T=T, marks=adapter, leg_marks={"deep": mock_skew()})
    lo, hi = adapter.strike_range
    assert lo <= BRACKET[0] * L and BRACKET[1] * L <= hi              # caller keeps the bracket inside
    rr = solve_plug(terms, pricer, bracket=BRACKET)
    ref = _reference_plug(lambda K: float(surface.iv(K, T)))
    assert abs(rr.plug_strike - ref) <= 1e-8 * ref, (rr.plug_strike, ref)
    gen = solve_plug(terms, BSMarksPricer(spot=S0, r=R, q=Q, T=T, marks=mock_skew()), bracket=BRACKET)
    assert abs(rr.plug_strike / gen.plug_strike - 1.0) <= 2e-4                 # within 2 bp
    mono = rr.diagnostics["monotonicity_check"]                                # DO-06 pre-check ran
    assert mono and mono["max_increase"] <= 0.0
    assert rr.measure == "Q"


def test_limitation_default_bracket_raises_naming_k(adapter):
    """Owner question 33: BSMarksPricer does not forward strike_range, so the default (1.01, 3.0) L
    bracket leaves the surface mid-solve (SF6 ValueError naming K)."""
    terms = ticket_a_terms(term_years=T)
    pricer = BSMarksPricer(spot=S0, r=R, q=Q, T=T, marks=adapter, leg_marks={"deep": mock_skew()})
    with pytest.raises(ValueError, match="K"):
        solve_plug(terms, pricer)


def test_limitation_deep_leg_needs_its_own_mark(adapter):
    terms = ticket_a_terms(term_years=T)
    with pytest.raises(ValueError, match="K"):
        solve_plug(terms, BSMarksPricer(spot=S0, r=R, q=Q, T=T, marks=adapter), bracket=BRACKET)


# --------------------------------------------------------------------------------------------- #
# RC-G4: calibrated-surface equivalence for European payoffs
# --------------------------------------------------------------------------------------------- #
def test_rc_g4_fit_recovers_the_truth(heston_fit):
    p = heston_fit.params
    assert_close(np.array([getattr(p, n) for n in HESTON_TRUTH]), np.array(list(HESTON_TRUTH.values())),
                 rtol=1e-8)


def test_rc_g4_legs_agree_with_the_heston_pricer(heston_fit):
    """CF -> IV -> BS through the adapter vs the Heston CF pricer at the fitted parameters: buffer and cap
    leg prices agree to 1e-10 S (two different paths: not tautological)."""
    a = CalibratedSurfaceAdapter(heston_fit, tau=T)
    bsp = BSMarksPricer(spot=S0, r=R, q=Q, T=T, marks=a, leg_marks={"deep": mock_skew()})
    hep = HestonPricer(spot=S0, r=R, q=Q, T=T, **heston_fit.params.as_kwargs())
    for K, right, role in ((_ratio("buffer_start") * L, "put", "buffer_start"),
                           (_ratio("buffer_end") * L, "put", "buffer_end")):
        assert abs(bsp.price(K, right, role=role) - hep.price(K, right, role=role)) <= 1e-10 * S0, role
    Kc = np.linspace(BRACKET[0], BRACKET[1], 9) * L
    assert np.all(np.abs(bsp.price(Kc, "call", role="cap") - hep.price(Kc, "call", role="cap")) <= 1e-10 * S0)
    assert bsp.measure == "Q" and hep.measure == "Q-model:heston" and a.measure == "Q-model:heston"


def test_rc_g4_plug_agrees_with_the_heston_pricer(heston_fit):
    terms = ticket_a_terms(term_years=T)
    a = CalibratedSurfaceAdapter(heston_fit, tau=T)
    bsp = BSMarksPricer(spot=S0, r=R, q=Q, T=T, marks=a, leg_marks={"deep": mock_skew()})
    hep = HestonPricer(spot=S0, r=R, q=Q, T=T, **heston_fit.params.as_kwargs())
    x = solve_plug(terms, bsp, bracket=BRACKET)
    y = solve_plug(terms, hep, bracket=BRACKET)
    assert_close(x.plug_strike, y.plug_strike, rtol=1e-8)
    assert_close(x.cap_vs_level, y.cap_vs_level, rtol=1e-8)


# --------------------------------------------------------------------------------------------- #
# review R4-4: a time-extrapolated tau is labelled as an extrapolated mark (contract §0.5, RC3)
# --------------------------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def time_flat_surface():
    sk = mock_skew()
    K = np.linspace(0.5, 1.5, 41) * L
    ch = bs_chain(S0, R, Q, lambda K_, t: sk(K_), [0.5, T], K)
    return build_surface(ch, interpolation="pchip", extrapolation=None, time_extrapolation="flat")


@pytest.mark.parametrize("tau, expected", [(2.0, "Q-model:flat_wing"), (0.25, "Q-model:flat_wing"),
                                           (0.75, "Q-model-free"), (T, "Q-model-free")])
def test_time_extrapolated_tau_is_labelled_flat_wing(time_flat_surface, tau, expected):
    # §0.5: interpolated surface values "Q-model-free", extrapolated values "Q-model:flat_wing"; a tau
    # outside the expiries [0.5, T] under time_extrapolation="flat" is an extrapolated value
    a = CalibratedSurfaceAdapter(time_flat_surface, tau=tau)
    assert a.measure == expected
    assert a.iv_info(L)[1]["measure"] == expected
    assert a.diagnostics["time_extrapolated"] is (expected == "Q-model:flat_wing")
    # the surface's own per-cell label agrees off the nodes (wiring; a node strike at a slice tau
    # reads "traded" on the surface)
    assert time_flat_surface.iv(1.013 * L, tau, return_info=True)[1]["measure"] == expected
