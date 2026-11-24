"""``dlab.structures.pricing``: the PackagePricer adapters (Phase 4 interface contract §5.1, §5.2).

Covered: protocol conformance and the labels (kind, measure, model_id, vega_kind, vol_basis) of
every adapter, which must equal what ``PricerSpec`` derives and what ``price_positions`` reports
(wiring); R1 shapes; the input policy; put-call parity per leg at K_d, K_a, K_b and 866 with the
per-engine tolerances; the marks spy (adapter half: every strike priced queries the marks, role
routing of ``leg_marks``; ERRATA DO-03); FDM one strike per call (wiring + oracle value; ERRATA
DO-02); ``variance_matched_sigma`` (MC9; raises on a binding floor); HestonPricer diagnostics
(Feller, sqrt(v0) vega, no legacy quadrature arguments; DO-01, HP-28); IV codes of adapter
prices (Phase-1 stale claim: BS deep legs give ``at_lower_bound``); ``implied_smile`` (F6 table,
GP-27 label inheritance).

Goldens come from ``dlab.tests._p4_oracle`` (own BSM, CRR, LR, PDE, Merton series, Lewis Heston)
or integer arithmetic, never from ``dlab.structures`` nor from the wrapped engine; tests that
compare an adapter with the engine it wraps are wiring tests (named ``test_wiring_*``).

Sources: Phase 4 interface contract §5, §0.2 (D-inf, D-measure), §0.3 (S5, S7, S9), §0.5,
§13.4; SPEC §3.2, §3.7, §5.2, §6.1, §6.3; catalog DO.C04, DO.C05, DO.C06; ERRATA DO-01, DO-02,
DO-03, DO-14, DO-15, DO-21, DO-23, DO-26, MC9, HP-01, HP-28, GP-27.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from dlab.exposure.book import Book
from dlab.exposure.pricing import PricerSpec, PricingPolicy, price_positions
from dlab.models import finite_difference
from dlab.structures import _schema as SC
from dlab.structures import marks as MK
from dlab.structures import pricing as PR
from dlab.tests import _p4_oracle as O
from dlab.tests._helpers import assert_close
from dlab.vol.implied import implied_vol

S0, R, Q, T = O.MOCK["spot"], O.MOCK["r"], O.MOCK["q"], O.MOCK["T"]
KD, KA, KB = 0.01 * S0, 1.0 * S0, 0.9 * S0
HES = dict(O.MOCK["heston"])
MER = dict(O.MOCK["merton"])
SIG_M = O.MERTON_SIGMA_DIFF                    # oracle variance matching (input construction)


def mock_skew():
    return MK.LogMoneynessSkew(atm=0.16, slope=0.55, floor=0.09, forward=O.MOCK_F0)


def t1_pricers() -> dict[str, PR.PackagePricer]:
    """The seven T1 pricers of the shared mock (contract §1.4), built in-test."""
    mkt = dict(spot=S0, r=R, q=Q, T=T)
    return {
        "bs_flat": PR.BSMarksPricer(**mkt, marks=MK.FlatVol(0.16), name="bs_flat"),
        "crr801": PR.LatticePricer(**mkt, sigma=0.16, steps=801, method="crr", name="crr801"),
        "lr801": PR.LatticePricer(**mkt, sigma=0.16, steps=801, method="lr", name="lr801"),
        "fdm301": PR.FDMPricer(**mkt, sigma=0.16, n_space=301, n_time=200, name="fdm301"),
        "bs_skew": PR.BSMarksPricer(**mkt, marks=mock_skew(), name="bs_skew"),
        "merton": PR.MertonPricer(**mkt, sigma=SIG_M, **MER, name="merton"),
        "heston": PR.HestonPricer(**mkt, **HES, name="heston"),
    }


PRICERS = t1_pricers()
NAMES = tuple(PRICERS)

LABELS = {   # name -> (kind, measure, model_id, vega_kind, vol_basis, has_marks)
    "bs_flat": ("model", "Q", "black_scholes", "sigma", "bs_iv", False),
    "crr801": ("method-check", "Q", "binomial:crr", "sigma", "bs_iv", False),
    "lr801": ("method-check", "Q", "binomial:lr", "sigma", "bs_iv", False),
    "fdm301": ("method-check", "Q", "finite_difference:crank_nicolson", "sigma", "bs_iv", False),
    "bs_skew": ("model", "Q", "black_scholes", "sigma", "bs_iv", True),
    "merton": ("model", "Q-model:merton", "merton", "sigma", "model:merton:sigma", False),
    "heston": ("model", "Q-model:heston", "heston", "sqrt_v0", "model:heston:sqrt_v0", False),
}


# --------------------------------------------------------------------------------------------- #
# protocol, labels, specs
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", NAMES)
def test_protocol_and_labels(name):
    p = PRICERS[name]
    assert isinstance(p, PR.PackagePricer)
    kind, meas, mid, vk, vb, hm = LABELS[name]
    assert (p.kind, p.measure, p.model_id, p.vega_kind, p.vol_basis, p.has_marks) == \
        (kind, meas, mid, vk, vb, hm)
    assert p.kind in SC.PRICER_KINDS and p.name == name
    assert_close([p.spot, p.r, p.q, p.T], [S0, R, Q, T], rtol=1e-15)
    assert all(type(x) is float for x in (p.spot, p.r, p.q, p.T, p.deep_leg_tol))
    want_tol = SC.DEEP_LEG_RTOL_GRID * S0 if name == "fdm301" else SC.DEEP_LEG_ATOL
    assert_close(p.deep_leg_tol, want_tol, rtol=1e-15)
    if name == "fdm301":
        assert_close(p.deep_leg_tol, 7.4538e-3, rtol=1e-12)      # 1e-5 x S0 (DO-26)


SPEC_PARAMS = {
    "bs_flat": ("black_scholes", {}),
    "bs_skew": ("black_scholes", {}),
    "crr801": ("binomial", {"steps": 801, "method": "crr"}),
    "lr801": ("binomial", {"steps": 801, "method": "lr"}),
    "fdm301": ("finite_difference", {"n_space": 301, "n_time": 200, "scheme": "crank_nicolson",
                                     "rannacher": True}),
    "merton": ("merton", {"sigma": SIG_M, **MER}),
    "heston": ("heston", HES),
}


@pytest.mark.parametrize("name", NAMES)
def test_pricer_spec_matches_adapter_labels(name):
    p = PRICERS[name]
    spec = p.pricer_spec()
    assert isinstance(spec, PricerSpec)
    model, params = SPEC_PARAMS[name]
    assert spec.model == model and dict(spec.params) == params
    assert (spec.measure, spec.model_id, spec.vega_kind, spec.vol_basis) == \
        (p.measure, p.model_id, p.vega_kind, p.vol_basis)


def test_fdm_spec_omits_auto_grid_entries():
    p = PR.FDMPricer(spot=S0, r=R, q=Q, T=T, sigma=0.16, n_space=None, n_time=None)
    assert dict(p.pricer_spec().params) == {"scheme": "crank_nicolson", "rannacher": True}
    p = PR.FDMPricer(spot=S0, r=R, q=Q, T=T, sigma=0.16, n_space=301, n_time=None,
                     scheme="implicit", rannacher=False)
    assert dict(p.pricer_spec().params) == {"n_space": 301, "scheme": "implicit",
                                            "rannacher": False}
    assert p.model_id == "finite_difference:implicit" == p.pricer_spec().model_id


@pytest.mark.parametrize("name", NAMES)
def test_wiring_labels_and_values_equal_price_positions(name):
    """Wiring: a one-row Book priced by ``price_positions`` with ``pricer_spec()`` reports the
    adapter's labels and its value (rtol 1e-12). Golden values are pinned elsewhere."""
    p = PRICERS[name]
    K = 866.0
    book = Book.from_arrays(position_id=["P"], instrument_id=["SPY-C-866"], underlying_id="SPY",
                            quantity=[1.0], as_of="2026-07-17T20:00:00Z", right=["call"],
                            strike=[K], expiry=[T])
    bp = price_positions(book, S=p.spot, tau=p.T, r=p.r, sigma=[p.leg_sigma(K, role="cap")],
                         q=p.q, policy=PricingPolicy(european=p.pricer_spec()))
    assert (bp.measure[0], bp.model_id[0], bp.vega_kind[0], bp.vol_basis[0]) == \
        (p.measure, p.model_id, p.vega_kind, p.vol_basis)
    assert_close(bp.value[0], p.price(K, "call", role="cap"), rtol=1e-12)


# --------------------------------------------------------------------------------------------- #
# R1 shapes
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", NAMES)
def test_r1_every_adapter(name):
    p = PRICERS[name]
    v = p.price(S0, "call")
    assert type(v) is float and math.isfinite(v)
    assert type(p.price(np.float64(S0), "put")) is float
    v1 = p.price(np.array([S0]), "put")
    assert isinstance(v1, np.ndarray) and v1.shape == (1,) and v1.dtype == np.float64
    K22 = np.array([[0.9, 1.0], [1.1, 1.2]]) * S0
    v22 = p.price(K22, "call", role="cap")
    assert v22.shape == (2, 2)
    singles = [p.price(float(k), "call", role="cap") for k in K22.ravel()]
    # the Heston quadrature's node set follows the strike vector: agreement to quadrature level.
    # Each price meets quad_tol (S e^{-qT} + K e^{-rT}) <= 1e-12 x 1.7e3, so array vs scalar is
    # bounded by about 3.4e-9 < 1e-11 S = 7.5e-9 (measured 4.4e-13; R2-F6(e) tightened 1e-9 S)
    tol = dict(atol=1e-11 * S0) if name == "heston" else dict(rtol=1e-12)
    assert_close(v22.ravel(), singles, **tol, label=f"{name} array vs scalar")
    s = p.leg_sigma(S0)
    s1 = p.leg_sigma(np.array([S0]), role="buffer_start")
    assert type(s) is float and isinstance(s1, np.ndarray) and s1.shape == (1,)
    assert p.leg_sigma(K22).shape == (2, 2)
    if p.vol_basis == "bs_iv":
        assert np.isfinite(s) and s > 0
    else:
        assert math.isnan(s) and np.isnan(s1).all()          # model-parameter vol state


@pytest.mark.parametrize("name", NAMES)
def test_nan_strike_propagates_and_bad_strikes_raise(name):
    p = PRICERS[name]
    out = p.price(np.array([S0, np.nan, 0.9 * S0]), "put")
    assert np.isfinite(out[[0, 2]]).all() and np.isnan(out[1])
    assert math.isnan(p.price(float("nan"), "call"))
    for bad in (0.0, -5.0, np.inf, np.array([S0, -np.inf]), None, "745"):
        with pytest.raises(ValueError, match="K"):
            p.price(bad, "call")
        with pytest.raises(ValueError, match="K"):
            p.leg_sigma(bad)
    for bad in ("CALL", "c", None, ["call"], np.array(["call", "put"]), 1):
        with pytest.raises(ValueError, match="right"):
            p.price(S0, bad)
    for bad in ("plug", "", 0, "Deep"):
        with pytest.raises(ValueError, match="role"):
            p.price(S0, "call", role=bad)
        with pytest.raises(ValueError, match="role"):
            p.leg_sigma(S0, role=bad)


@pytest.mark.parametrize("name", NAMES)
def test_masked_strikes_are_refused(name):
    """R2-F3: a masked array of strikes is refused by price and leg_sigma (ValueError naming K).
    Before the fix the skew pricer gave sigma = atm (0.16) to the masked 800 cell while the BS
    engine priced its data strike: 34.2367 = BS(K 800, sigma .16) instead of a NaN or the
    skew's own sigma(800) = 0.156434 (oracle skew)."""
    p = PRICERS[name]
    mk = np.ma.masked_array([700.0, 800.0], mask=[False, True])
    with pytest.raises(ValueError, match="K"):
        p.price(mk, "call")
    with pytest.raises(ValueError, match="K"):
        p.leg_sigma(mk)
    if name == "bs_skew":                                  # a plain array: the skew's own sigma
        assert_close(p.leg_sigma(np.array([700.0, 800.0])),
                     O.skew(np.array([700.0, 800.0]), 0.16, 0.55, 0.09, O.MOCK_F0), rtol=1e-15)
        assert_close(O.skew(800.0, 0.16, 0.55, 0.09, O.MOCK_F0), 0.156434, atol=5e-7)


# --------------------------------------------------------------------------------------------- #
# parity per leg
# --------------------------------------------------------------------------------------------- #
PARITY_TOL = {"bs_flat": dict(rtol=1e-12, atol=1e-10 * S0),
              "bs_skew": dict(rtol=1e-12, atol=1e-10 * S0),
              "crr801": dict(atol=1e-9 * S0), "lr801": dict(atol=1e-9 * S0),
              "fdm301": dict(atol=1e-3 * S0),
              "merton": dict(atol=1e-10 * S0), "heston": dict(atol=1e-9 * S0)}


@pytest.mark.invariant
@pytest.mark.parametrize("name", NAMES)
def test_put_call_parity_per_leg(name):
    """C - P = S e^{-qT} - K e^{-rT} at K_d, K_a, K_b and 866 (contract §5 acceptance; FDM's
    tolerance 1e-3 S is the stated per-engine bound: measured 3.4e-3 at K_d, 5.7e-5 elsewhere)."""
    p = PRICERS[name]
    for K in (KD, KA, KB, 866.0):
        lhs = p.price(K, "call") - p.price(K, "put")
        assert_close(lhs, O.forward_intrinsic(S0, K, T, R, Q), **PARITY_TOL[name],
                     label=f"{name} K={K}")
    Ks = np.array([KD, KA, KB, 866.0])                          # vector path, same identity
    lhs = p.price(Ks, "call") - p.price(Ks, "put")
    want = [O.forward_intrinsic(S0, k, T, R, Q) for k in Ks]
    assert_close(lhs, want, **PARITY_TOL[name], label=f"{name} vector")


# --------------------------------------------------------------------------------------------- #
# marks spy (adapter half; the solve half is B3's test_roll.py)
# --------------------------------------------------------------------------------------------- #
@dataclasses.dataclass(eq=False)
class RecordingMarks:
    """A VolMarks that logs every strike it is asked for, tagged with its label."""
    base: MK.VolMarks
    log: list
    label: str = "base"
    name: str = "recording"

    def __call__(self, K):
        self.log.extend((self.label, float(k)) for k in np.ravel(np.asarray(K, dtype=float)))
        return self.base(K)

    def shifted(self, dv):
        return RecordingMarks(self.base.shifted(dv), self.log, f"{self.label}+{dv}")


def test_marks_spy_every_priced_strike_queries_the_marks():
    """No scalar vol is cached: every price call queries the marks at every strike priced, and
    leg_sigma does the same."""
    log: list = []
    spy = RecordingMarks(mock_skew(), log)
    p = PR.BSMarksPricer(spot=S0, r=R, q=Q, T=T, marks=spy)
    assert p.has_marks
    trial = [866.0, 900.0, 866.0, 862.2231188134665]
    for K in trial:
        p.price(K, "call", role="cap")
    assert len(log) == len(trial)                                # repeats are re-queried
    assert_close([k for _, k in log], trial, rtol=1e-15)
    log.clear()
    p.price(np.array([KD, KA, KB]), "put")
    assert len(log) == 3
    assert_close([k for _, k in log], [KD, KA, KB], rtol=1e-15)
    log.clear()
    p.leg_sigma(KA, role="buffer_start")
    assert len(log) == 1
    assert_close([k for _, k in log], [KA], rtol=1e-15)


def test_marks_spy_role_routing_of_leg_marks():
    """DO-03: ``leg_marks`` overrides apply to their role only (keyed by role, not by right);
    role None and the other roles use the base marks; the cap override sees every trial K."""
    log: list = []
    base = RecordingMarks(mock_skew(), log, "base")
    bumped = base.shifted(0.01)
    p = PR.BSMarksPricer(spot=S0, r=R, q=Q, T=T, marks=base, leg_marks={"cap": bumped})
    for K, right, role in ((KD, "call", "deep"), (KA, "put", "buffer_start"),
                           (KB, "put", "buffer_end"), (866.0, "call", "cap"),
                           (900.0, "call", "cap"), (866.0, "call", None)):
        p.price(K, right, role=role)
    assert [name for name, _ in log] == ["base", "base", "base", "base+0.01", "base+0.01", "base"]
    assert_close([k for _, k in log], [KD, KA, KB, 866.0, 900.0, 866.0], rtol=1e-15)
    sk = mock_skew()
    for K, role, dv in ((KD, "deep", 0.0), (866.0, "cap", 0.01), (866.0, None, 0.0)):
        assert_close(p.leg_sigma(K, role=role), sk(K) + dv, rtol=1e-15, label=str(role))
        assert_close(p.price(K, "call", role=role),
                     O.bs(S0, K, T, R, Q, sk(K) + dv, 1), rtol=1e-12, label=str(role))


def test_bs_marks_pricer_has_marks_and_leg_marks_validation():
    mk = dict(spot=S0, r=R, q=Q, T=T)
    assert not PR.BSMarksPricer(**mk, marks=MK.FlatVol(0.16)).has_marks
    assert not PR.BSMarksPricer(**mk, marks=MK.FlatVol(0.16),
                                leg_marks={"cap": MK.FlatVol(0.16).shifted(0.01)}).has_marks
    assert PR.BSMarksPricer(**mk, marks=MK.FlatVol(0.16),
                            leg_marks={"cap": mock_skew()}).has_marks
    assert PR.BSMarksPricer(**mk, marks=mock_skew().shifted(0.01)).has_marks
    p = PR.BSMarksPricer(**mk, marks=MK.FlatVol(0.16), leg_marks={"deep": MK.FlatVol(1.0)})
    assert dict(p.leg_marks) == {"deep": MK.FlatVol(1.0)}
    with pytest.raises(TypeError):
        p.leg_marks["cap"] = MK.FlatVol(0.2)                        # read-only mapping
    with pytest.raises(ValueError, match="leg_marks"):
        PR.BSMarksPricer(**mk, marks=MK.FlatVol(0.16), leg_marks={"plug": MK.FlatVol(0.2)})
    with pytest.raises(ValueError, match="leg_marks"):
        PR.BSMarksPricer(**mk, marks=MK.FlatVol(0.16), leg_marks={"cap": 0.2})
    with pytest.raises(ValueError, match="leg_marks"):
        PR.BSMarksPricer(**mk, marks=MK.FlatVol(0.16), leg_marks=[("cap", MK.FlatVol(0.2))])
    with pytest.raises(ValueError, match="marks"):
        PR.BSMarksPricer(**mk, marks=0.16)
    assert hash(p) == hash(PR.BSMarksPricer(**mk, marks=MK.FlatVol(0.16),
                                            leg_marks={"deep": MK.FlatVol(1.0)}))
    assert p == PR.BSMarksPricer(**mk, marks=MK.FlatVol(0.16), leg_marks={"deep": MK.FlatVol(1.0)})


# --------------------------------------------------------------------------------------------- #
# validation and with_market
# --------------------------------------------------------------------------------------------- #
def _make(cls, **kw):
    base = dict(spot=S0, r=R, q=Q, T=T)
    extra = {PR.BSMarksPricer: dict(marks=MK.FlatVol(0.16)),
             PR.LatticePricer: dict(sigma=0.16),
             PR.FDMPricer: dict(sigma=0.16, n_space=301, n_time=200),
             PR.MertonPricer: dict(sigma=SIG_M, **MER),
             PR.HestonPricer: dict(HES)}[cls]
    return cls(**(base | extra | kw))


CLASSES = (PR.BSMarksPricer, PR.LatticePricer, PR.FDMPricer, PR.MertonPricer, PR.HestonPricer)


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_market_validation(cls):
    """spot finite > 0, r and q finite, T finite >= 0 (contract §5.1); NaN and +/-inf raise
    (D-inf: market inputs); bools and non-numbers raise; name must be a non-empty string."""
    for field, bad in (("spot", 0.0), ("spot", -1.0), ("spot", np.nan), ("spot", np.inf),
                       ("r", np.nan), ("r", -np.inf), ("q", np.nan), ("q", np.inf),
                       ("T", -1e-9), ("T", np.nan), ("T", np.inf), ("spot", True),
                       ("r", "0.04"), ("T", None)):
        with pytest.raises(ValueError, match=field):
            _make(cls, **{field: bad})
    with pytest.raises(ValueError, match="name"):
        _make(cls, name="")
    p = _make(cls, T=0.0, r=-0.01, q=0.0)                       # T = 0 and r < 0 are allowed
    assert_close(p.T, 0.0, atol=1e-300)
    assert math.isfinite(p.price(S0 * 0.9, "put"))


def test_engine_parameter_validation():
    for kw, field in ((dict(sigma=-0.1), "sigma"), (dict(sigma=np.nan), "sigma"),
                      (dict(steps=0), "steps"), (dict(steps=True), "steps"),
                      (dict(steps=801.0), "steps"), (dict(method="tian"), "method"),
                      (dict(method="lr", steps=800), "odd")):
        with pytest.raises(ValueError, match=field):
            _make(PR.LatticePricer, **kw)
    assert _make(PR.LatticePricer, method="lr", steps=np.int64(801)).steps == 801
    for kw, field in ((dict(n_space=True), "n_space"), (dict(n_space=301.0), "n_space"),
                      (dict(n_space=2), "n_space"), (dict(n_time=0), "n_time"),
                      (dict(scheme="adi"), "scheme"), (dict(rannacher=1), "rannacher"),
                      (dict(sigma=np.inf), "sigma")):
        with pytest.raises(ValueError, match=field):
            _make(PR.FDMPricer, **kw)
    with pytest.raises(TypeError):
        PR.FDMPricer(spot=S0, r=R, q=Q, T=T, sigma=0.16)          # n_space / n_time required
    with pytest.raises(TypeError):
        PR.MertonPricer(spot=S0, r=R, q=Q, T=T, sigma=0.1)        # lam / mu_j / delta required
    for kw, field in ((dict(sigma=-0.1), "sigma"), (dict(lam=-0.5), "lam"),
                      (dict(delta=-0.1), "delta"), (dict(mu_j=np.nan), "mu_j")):
        with pytest.raises(ValueError, match=field):
            _make(PR.MertonPricer, **kw)
    for kw, field in ((dict(kappa=0.0), "kappa"), (dict(theta=-0.01), "theta"),
                      (dict(v0=0.0), "v0"), (dict(xi=-0.1), "xi"), (dict(rho=1.0), "rho"),
                      (dict(rho=-1.0), "rho"), (dict(kappa=np.nan), "kappa")):
        with pytest.raises(ValueError, match=field):
            _make(PR.HestonPricer, **kw)


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_with_market_replaces_market_only(cls):
    p = _make(cls, name="x")
    p2 = p.with_market(spot=1.02 * S0, T=0.5)
    assert type(p2) is cls and p2 is not p
    assert_close([p2.spot, p2.r, p2.q, p2.T], [1.02 * S0, R, Q, 0.5], rtol=1e-15)
    assert_close([p.spot, p.T], [S0, T], rtol=1e-15)             # original unchanged
    for f in dataclasses.fields(p):
        if f.name not in ("spot", "T"):
            assert getattr(p2, f.name) is getattr(p, f.name) or \
                getattr(p2, f.name) == getattr(p, f.name), f.name
    assert_close(p.with_market().spot, S0, rtol=1e-15)
    with pytest.raises(ValueError, match="spot"):
        p.with_market(spot=-1.0)
    if cls is PR.FDMPricer:
        assert_close(p2.deep_leg_tol, SC.DEEP_LEG_RTOL_GRID * 1.02 * S0, rtol=1e-15)


def test_with_market_keeps_the_marks_object():
    m = mock_skew()
    p = PR.BSMarksPricer(spot=S0, r=R, q=Q, T=T, marks=m, leg_marks={"cap": m.shifted(0.01)})
    p2 = p.with_market(r=0.02)
    assert p2.marks is m and p2.leg_marks["cap"] == p.leg_marks["cap"]
    assert_close(p2.marks.forward, O.MOCK_F0, rtol=1e-15)         # F frozen (S9, DO-17)


# --------------------------------------------------------------------------------------------- #
# FDM one strike per call (DO-02)
# --------------------------------------------------------------------------------------------- #
def test_wiring_fdm_prices_one_strike_per_engine_call():
    """Wiring: the vector call equals three single-strike engine calls (rtol 1e-12)."""
    p = PRICERS["fdm301"]
    Ks = np.array([KA, 0.9 * KA, 866.0])
    got = p.price(Ks, "put")
    singles = [finite_difference.price(S0, float(k), T, R, 0.16, Q, "put", n_space=301,
                                       n_time=200).price for k in Ks]
    assert_close(got, singles, rtol=1e-12)


def test_fdm_per_strike_values_vs_oracle():
    """Value check: each strike equals the oracle's own log-space CN PDE (1e-9 abs; measured
    0.0), and the chain-vectorized alternative would be far off (DO-02 clarification)."""
    p = PRICERS["fdm301"]
    Ks = np.array([KA, 0.9 * KA, 866.0])
    got = p.price(Ks, "put")
    want = [O.fdm(S0, float(k), T, R, Q, 0.16, -1, 301, 200) for k in Ks]
    assert_close(got, want, atol=1e-9)
    chain = finite_difference.price(S0, np.array([KD, S0, 0.9 * S0, 866.0]), T, R, 0.16, Q,
                                    "put", n_space=301, n_time=200).price
    per_strike = p.price(np.array([KD, S0, 0.9 * S0, 866.0]), "put")
    assert abs(chain[1] - per_strike[1]) > 0.1                    # chain error -0.2547 at S0


# --------------------------------------------------------------------------------------------- #
# variance-matched Merton sigma (MC9) [H]
# --------------------------------------------------------------------------------------------- #
def test_variance_matched_sigma():
    got = PR.variance_matched_sigma(0.16, lam=0.5, mu_j=-0.08, delta=0.15)
    assert type(got) is float
    assert_close(got, O.variance_matched_sigma(0.16, lam=0.5, mu_j=-0.08, delta=0.15),
                 rtol=1e-11)
    assert_close(got, O.MERTON_SIGMA_DIFF, rtol=1e-11)
    assert_close(got, math.sqrt(0.16 ** 2 - 0.5 * (0.08 ** 2 + 0.15 ** 2)), rtol=1e-15)
    # binding floor: sigma_atm^2 - lam (mu_J^2 + delta^2) < eps raises (no silent floor)
    with pytest.raises(ValueError, match="allow_floor"):
        PR.variance_matched_sigma(0.10, lam=0.5, mu_j=-0.08, delta=0.15)
    with pytest.raises(ValueError, match="allow_floor"):
        PR.variance_matched_sigma(0.0, lam=0.0, mu_j=0.0, delta=0.0)
    assert_close(PR.variance_matched_sigma(0.10, lam=0.5, mu_j=-0.08, delta=0.15,
                                           allow_floor=True), math.sqrt(1e-8), rtol=1e-15)
    assert_close(PR.variance_matched_sigma(0.10, lam=0.5, mu_j=-0.08, delta=0.15, eps=1e-6,
                                           allow_floor=True), 1e-3, rtol=1e-15)
    for kw, field in ((dict(sigma_atm=-0.1), "sigma_atm"), (dict(lam=-1.0), "lam"),
                      (dict(delta=-0.1), "delta"), (dict(mu_j=np.inf), "mu_j"),
                      (dict(eps=0.0), "eps"), (dict(sigma_atm=np.nan), "sigma_atm")):
        args = dict(sigma_atm=0.16, lam=0.5, mu_j=-0.08, delta=0.15) | kw
        with pytest.raises(ValueError, match=field):
            PR.variance_matched_sigma(args.pop("sigma_atm"), **args)


# --------------------------------------------------------------------------------------------- #
# Heston diagnostics (DO-01, HP-28)
# --------------------------------------------------------------------------------------------- #
def test_heston_pricer_diagnostics_and_spec():
    p = PRICERS["heston"]
    assert_close(p.feller, 2 * 2.0 * 0.0256 - 0.5 ** 2, rtol=1e-15)
    assert_close(p.feller, -0.1476, rtol=1e-12)
    assert (p.vega_kind, p.vol_basis) == ("sqrt_v0", "model:heston:sqrt_v0")
    keys = set(p.pricer_spec().params)
    assert keys == {"kappa", "theta", "xi", "rho", "v0"}
    assert not ({"u_max", "n_nodes"} & keys)


# --------------------------------------------------------------------------------------------- #
# IV codes on adapter prices (S7 is B1's blotter rule; here the raw engine codes)
# --------------------------------------------------------------------------------------------- #
def test_bs_deep_leg_iv_code_is_at_lower_bound():
    """Phase-1 stale claim (ERRATA Phase 4 clarification): under BS the deep call equals the
    sigma = 0 bound exactly in float, so implied_vol returns code at_lower_bound with sigma 0.0:
    Ticket-A inception (K 7.4538, T 1, sigma_leg 0.567913) and the Ticket-B F5 deep leg (K 7.39,
    T 307/365, sigma_leg 0.550489)."""
    tA = PRICERS["bs_skew"]
    f5 = MK.LogMoneynessSkew(atm=0.155, slope=0.55, floor=0.09, forward=O.F5_FORWARD)
    tB = PR.BSMarksPricer(spot=O.F5["spot"], r=O.F5["r"], q=O.F5["q"], T=307 / 365, marks=f5)
    assert_close(O.F5_FORWARD, O.forward(745.38, 0.042, 0.0118, 307 / 365), rtol=1e-15)
    for p, K, sig in ((tA, KD, O.MOCK_MARKS[0.01]), (tB, 7.39, O.F5_SIGMAS[0])):
        assert_close(p.leg_sigma(K, role="deep"), sig, rtol=1e-12)
        iv, info = implied_vol(p.price(K, "call", role="deep"), p.spot, K, p.T, p.r, p.q,
                               "call", return_info=True)
        assert np.asarray(info["code"]).reshape(1)[0] == "at_lower_bound"
        assert float(np.asarray(iv).reshape(1)[0]) == pytest.approx(0.0, abs=1e-300)


def test_skew_atm_put_iv_and_marks_round_trip():
    p = PRICERS["bs_skew"]
    iv, info = implied_vol(p.price(S0, "put"), S0, S0, T, R, Q, "put", return_info=True)
    assert np.asarray(info["code"]).reshape(1)[0] == "ok"
    assert_close(float(np.asarray(iv).reshape(1)[0]), O.SKEW_ATM_PUT_IV, rtol=1e-12)
    assert f"{float(np.asarray(iv).reshape(1)[0]):.7f}" == "0.1626576"
    # round trip of sigma(K) to 1e-10 wherever the oracle vega exceeds 1e-6 S
    Ks = np.linspace(0.3, 3.0, 136) * S0
    for right, cp in (("call", 1), ("put", -1)):
        px = p.price(Ks, right)
        iv, info = implied_vol(px, S0, Ks, T, R, Q, right, return_info=True)
        iv = np.asarray(iv, dtype=float).reshape(Ks.size)
        sig = O.skew(Ks, 0.16, 0.55, 0.09, O.MOCK_F0)
        vega = np.array([O.bs_greeks(S0, k, T, R, Q, s, cp)["vega"] for k, s in zip(Ks, sig)])
        sel = vega > 1e-6 * S0
        assert sel.sum() >= 60                                   # 76 of 136 strikes qualify
        assert_close(iv[sel], sig[sel], atol=1e-10, label=right)


# --------------------------------------------------------------------------------------------- #
# implied smiles (F6)
# --------------------------------------------------------------------------------------------- #
SMILE_KEYS = {"bs_flat": "flat", "bs_skew": "skew", "merton": "merton", "heston": "heston"}


@pytest.mark.parametrize("name", list(SMILE_KEYS))
def test_implied_smile_f6_values(name):
    """F6 table (contract §5.2): calls at K/S0 = 0.70 / 1.00 / 1.30 inverted with implied_vol,
    vs the oracle (own prices, own Brent inversion) to 1e-8."""
    p = PRICERS[name]
    ratios = (0.7, 1.0, 1.3)
    sm = PR.implied_smile(p, np.array(ratios) * S0)
    want = [O.SMILES[SMILE_KEYS[name]][x] for x in ratios]
    assert_close(sm.iv, want, atol=1e-8, label=name)
    printed = {"flat": ("0.16000", "0.16000", "0.16000"),
               "skew": ("0.19404", "0.16266", "0.13957"),
               "merton": ("0.20093", "0.15033", "0.14374"),
               "heston": ("0.23315", "0.14774", "0.10908")}[SMILE_KEYS[name]]
    assert tuple(f"{v:.5f}" for v in sm.iv) == printed
    assert list(sm.codes) == ["ok", "ok", "ok"]
    assert sm.measure == p.measure                                 # GP-27: inherits the label
    assert_close(sm.ratios, ratios, rtol=1e-15)


def test_implied_smile_result_structure_and_default_grid():
    p = PRICERS["bs_skew"]
    Ks = np.asarray(SC.SMILE_RATIOS) * S0
    sm = PR.implied_smile(p, Ks)
    assert isinstance(sm, PR.SmileResult)
    for f in ("strikes", "ratios", "prices", "iv", "codes"):
        a = getattr(sm, f)
        assert isinstance(a, np.ndarray) and a.shape == (61,) and not a.flags.writeable, f
    assert_close(sm.strikes, Ks, rtol=1e-15)
    assert_close(sm.prices, [O.bs(S0, k, T, R, Q, O.skew(k, .16, .55, .09, O.MOCK_F0), 1)
                             for k in Ks], rtol=1e-12)
    assert_close(sm.iv, O.skew(Ks, 0.16, 0.55, 0.09, O.MOCK_F0), atol=1e-10)
    assert set(sm.units) >= {"strikes", "ratios", "prices", "iv"}
    for k in ("strikes", "ratios", "prices", "iv"):
        assert isinstance(sm.units[k], str) and sm.units[k]
    with pytest.raises(TypeError):
        sm.units["iv"] = "x"
    with pytest.raises(dataclasses.FrozenInstanceError):
        sm.measure = "P"                                          # type: ignore[misc]
    s1 = PR.implied_smile(p, S0)                                  # scalar -> (1,)
    assert s1.iv.shape == (1,)
    with pytest.raises(ValueError, match="strikes"):
        PR.implied_smile(p, np.ones((2, 2)) * S0)
    with pytest.raises(ValueError, match="K|strikes"):
        PR.implied_smile(p, [S0, -1.0])
    with pytest.raises(ValueError, match="pricer"):
        PR.implied_smile("bs", [S0])


def test_implied_smile_nan_where_not_ok():
    """A price outside the no-arbitrage bounds inverts to a non-ok code and iv NaN."""
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class Broken(PR.BSMarksPricer):
        def price(self, K, right, *, role=None):
            v = super().price(K, right, role=role)
            return v + 2.0 * self.spot                            # above S e^{-qT}

    p = Broken(spot=S0, r=R, q=Q, T=T, marks=MK.FlatVol(0.16))
    sm = PR.implied_smile(p, np.array([0.9, 1.0]) * S0)
    assert np.isnan(sm.iv).all() and all(c != "ok" for c in sm.codes)


def test_module_exports():
    assert set(PR.__all__) == {"PackagePricer", "BSMarksPricer", "LatticePricer", "FDMPricer",
                               "MertonPricer", "HestonPricer", "DeepLegCheck", "deep_leg_check",
                               "SmileResult", "implied_smile", "variance_matched_sigma"}
