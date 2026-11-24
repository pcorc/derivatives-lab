"""``dlab.structures.bridge``: a structure as a four-row Book priced through the Phase 3 adapter
(Phase 4 interface contract §3.1, S7, S8, S10; gates G1 and G1b).

Two kinds of pricer drive these tests:

* TEST-LOCAL protocol stubs (gate G1; contract §13.2), kept after G2 because they prove the
  bridge is duck-typed against the ``PackagePricer`` attributes only: ``SkewStub`` (BS engine,
  the ORACLE skew function ``_p4_oracle.skew`` as marks) and ``ModelStub`` (a Merton / Heston
  ``PricerSpec``).
* The REAL fixture pricers (gate G1b): ``fixtures.f5_pricer()``, ``fixtures.mock_pricers()``.

Every F5 / Ticket-A-inception test is parametrized over ``kind`` in ("stub", "fixture"), so each
golden check runs once per pricer kind. Goldens come only from ``_p4_oracle`` (independent closed
forms, lattices, PDE, Merton series, the repo Lewis oracle) or from in-test central differences of
those oracle prices; never from ``dlab.structures`` or from the engine a pricer wraps. Tests that
compare the Book path with the engine or adapter it wraps are wiring tests (``test_wiring_*`` or
said so in the docstring); each is paired with an oracle value check here.

Sources: contract §0.3 S7, S8, S10, §0.5, §3.1, §3.3, §13.2 (G1b); SPEC_DEFINED_OUTCOME_STRUCTURES
§3.6, §5.5; catalog DO.C10, DO.C12; ERRATA DO-22 (no gamma_usd), GP-27 (IV inherits the price's
label), HP-28 (Heston sqrt(v0) vega), DO-05 / DO-25 (F5 numbers), DO-26 + Phase-1 deep-leg IV
clarification (deep-leg engine codes).
"""
from __future__ import annotations

import dataclasses
import math
import re
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import pytest

from dlab.core.instruments import check_id
from dlab.core.result import GreekVector
from dlab.exposure.aggregation import aggregate
from dlab.exposure.book import NO_FUND, UNSTRUCTURED, Book
from dlab.exposure.pricing import PricerSpec, PricingPolicy
from dlab.greeks import bsm
from dlab.greeks.units import ConventionSet
from dlab.models import heston, merton
from dlab.structures import _schema as S
from dlab.structures import bridge as B
from dlab.structures import fixtures as FX
from dlab.structures.definitions import BufferCapTerms, Leg, LegRow, SetStructure
from dlab.tests import _p4_oracle as O
from dlab.tests._helpers import assert_close
from dlab.vol.implied import implied_vol

TB, TA, F5, MOCK = O.TICKET_B, O.TICKET_A, O.F5, O.MOCK
N_B = TB["contracts"] * O.CONTRACT_MULTIPLIER                  # 20,600 share-equivalents
F5_VALUATION = "2026-07-18"
F5_T = 307 / 365
GAMMA_USD = re.compile(r"\bgamma_usd\b")
KINDS = ("stub", "fixture")
both_kinds = pytest.mark.parametrize("kind", KINDS)


# --------------------------------------------------------------------------------------------- #
# test-local protocol stubs (never in dlab/structures)
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SkewStub:
    """PackagePricer stub: BS engine with sigma(K) = oracle skew (F frozen)."""

    spot: float
    r: float
    q: float
    T: float
    atm: float
    slope: float
    floor: float
    forward: float
    name: str = "stub_bs_skew"
    kind: str = "model"
    measure: str = "Q"
    model_id: str = "black_scholes"
    vega_kind: str = "sigma"
    vol_basis: str = "bs_iv"
    has_marks: bool = True
    deep_leg_tol: float = 1e-6

    def leg_sigma(self, K, *, role=None):
        return O.skew(K, self.atm, self.slope, self.floor, self.forward)

    def price(self, K, right, *, role=None):
        return bsm.price(self.spot, K, self.T, self.r, self.leg_sigma(K, role=role), self.q,
                         right).price

    def pricer_spec(self):
        return PricerSpec("black_scholes")

    def with_market(self, *, spot=None, r=None, q=None, T=None):
        new = {k: v for k, v in dict(spot=spot, r=r, q=q, T=T).items() if v is not None}
        return dataclasses.replace(self, **new)


@dataclass(frozen=True)
class ModelStub:
    """PackagePricer stub for a model-parameter engine (Merton / Heston spec)."""

    spot: float
    r: float
    q: float
    T: float
    spec: PricerSpec
    name: str = "stub_model"
    kind: str = "model"
    has_marks: bool = False
    deep_leg_tol: float = 1e-6

    @property
    def measure(self):
        return self.spec.measure

    @property
    def model_id(self):
        return self.spec.model_id

    @property
    def vega_kind(self):
        return self.spec.vega_kind

    @property
    def vol_basis(self):
        return self.spec.vol_basis

    def leg_sigma(self, K, *, role=None):
        k = np.asarray(K, dtype=float)
        return math.nan if k.ndim == 0 else np.full(k.shape, np.nan)

    def price(self, K, right, *, role=None):
        raise NotImplementedError("not used by the bridge")

    def pricer_spec(self):
        return self.spec


def f5_stub(**kw) -> SkewStub:
    args = dict(spot=F5["spot"], r=F5["r"], q=F5["q"], T=F5_T, atm=F5["skew"]["atm"],
                slope=F5["skew"]["slope"], floor=F5["skew"]["floor"], forward=O.F5_FORWARD,
                name="stub_f5")
    args.update(kw)
    return SkewStub(**args)


def mock_skew_stub(**kw) -> SkewStub:
    args = dict(spot=MOCK["spot"], r=MOCK["r"], q=MOCK["q"], T=1.0, atm=MOCK["skew"]["atm"],
                slope=MOCK["skew"]["slope"], floor=MOCK["skew"]["floor"], forward=O.MOCK_F0,
                name="stub_mock_skew")
    args.update(kw)
    return SkewStub(**args)


MERTON_SPEC = PricerSpec("merton", {"sigma": O.MERTON_SIGMA_DIFF, **MOCK["merton"]})
HESTON_SPEC = PricerSpec("heston", dict(MOCK["heston"]))


def f5_pricer_of(kind: str):
    """The F5 BS-skew pricer: the test-local stub (G1) or ``fixtures.f5_pricer()`` (G1b)."""
    return f5_stub() if kind == "stub" else FX.f5_pricer()


def mock_skew_pricer_of(kind: str):
    """The mock BS-skew pricer at T = 1: the stub or ``fixtures.mock_pricers()["bs_skew"]``."""
    return mock_skew_stub() if kind == "stub" else FX.mock_pricers()["bs_skew"]


def model_pricer_of(kind: str, model: str):
    """A Merton / Heston pricer on the F5 market (mock model parameters, T = 307/365)."""
    if kind == "stub":
        spec = MERTON_SPEC if model == "merton" else HESTON_SPEC
        return ModelStub(spot=F5["spot"], r=F5["r"], q=F5["q"], T=F5_T, spec=spec, name=model)
    return FX.mock_pricers()[model].with_market(T=F5_T)


def ticket_b(**kw) -> SetStructure:
    legs = tuple(Leg(K, r, s) for K, r, s in zip(TB["strikes"], TB["rights"], TB["sides"]))
    args = dict(legs=legs,
                reference=TB["reference"], multiplier=TB["multiplier"], contracts=TB["contracts"],
                trade_date=TB["trade_date"], expiry=TB["expiry"],
                strike_setting_level=TB["strike_setting_level"])
    args.update(kw)
    return SetStructure(**args)


def ticket_a_inception(**kw) -> SetStructure:
    terms = BufferCapTerms(reference=TA["reference"], multiplier=TA["multiplier"],
                           contracts=TA["contracts"], trade_date=TA["trade_date"],
                           expiry=TA["expiry"], term_years=1.0, **kw)
    return SetStructure.from_terms(terms, O.T1["bs_skew"]["plug"])


def f5_as_of():
    return ticket_b().resolve_clock(F5_T, valuation=F5_VALUATION).as_of


def _us(text: str) -> np.datetime64:
    return np.datetime64(text, "us")


# --------------------------------------------------------------------------------------------- #
# structure_book (S10)
# --------------------------------------------------------------------------------------------- #
def test_structure_book_shape_and_ids_on_ticket_b_at_f5():
    s = ticket_b()
    clock = s.resolve_clock(F5_T, valuation=F5_VALUATION)
    book = B.structure_book(s, as_of=clock.as_of, T=F5_T)
    assert isinstance(book, Book) and book.n == 4
    assert_close(book.quantity, [206.0, 206.0, -206.0, -206.0], rtol=1e-15)
    assert_close(book.units, np.array([1, 1, -1, -1]) * N_B, rtol=1e-15)
    assert_close(book.multiplier, np.full(4, O.CONTRACT_MULTIPLIER), rtol=1e-15)
    assert_close(book.strike, TB["strikes"], rtol=1e-15)
    assert book.right.tolist() == ["call", "put", "put", "call"]
    assert set(book.kind.tolist()) == {"option"} and set(book.style.tolist()) == {"european"}
    assert set(book.underlying_id.tolist()) == {"SPY"}
    assert book.fund_id.tolist() == [NO_FUND] * 4                   # None -> Book sentinels
    assert book.structure_id.tolist() == [UNSTRUCTURED] * 4
    assert book.position_id.tolist() == [f"structure:{r}" for r in S.LEG_ROLES]
    assert book.instrument_id.tolist() == ["SPY-20270521-C-7.39", "SPY-20270521-P-739.17",
                                           "SPY-20270521-P-665.25", "SPY-20270521-C-865.49"]
    for col in (book.position_id, book.instrument_id):
        assert len(set(col.tolist())) == 4
        for x in col.tolist():
            check_id(x, "id", required=True)
    assert (book.as_of == _us("2026-07-18T20:00")).all()
    tau, src = book.tau_at(clock.as_of)
    assert_close(tau, np.full(4, 307 / 365), rtol=1e-12)
    assert (src == "expiry_at").all()
    assert (book.expiry_at == _us("2027-05-21T20:00")).all() and np.isnan(book.expiry).all()


def test_structure_book_carries_fund_and_structure_ids():
    s = ticket_b(fund_id="WEX", structure_id="FMAY")
    book = B.structure_book(s, as_of=f5_as_of(), T=F5_T)
    assert book.fund_id.tolist() == ["WEX"] * 4 and book.structure_id.tolist() == ["FMAY"] * 4
    assert book.position_id.tolist() == [f"FMAY:{r}" for r in S.LEG_ROLES]


def test_structure_book_term_years_clock():
    s = ticket_b(term_years=1.0)
    T = 1.0 - 60 / 365
    clock = s.resolve_clock(T, t_elapsed=60 / 365)
    book = B.structure_book(s, as_of=clock.as_of, T=T)
    assert_close(book.expiry, np.full(4, T), rtol=1e-15)
    assert np.isnat(book.expiry_at).all()
    tau, src = book.tau_at(clock.as_of)
    assert (src == "option.expiry").all()
    assert_close(tau, np.full(4, T), rtol=1e-15)


def test_structure_book_term_years_clock_refuses_a_T_off_the_structure_clock():
    """Review R1-01 regression. A term-years book carries expiry = T, so ``book.tau_at(as_of)``
    equals T for every as_of and the tau post-condition alone can never fail. The book must
    check T against the structure's own clock, T_term - year_fraction(trade_instant, as_of), as
    the dates clock does (ClockError "mismatch"). Expected values by integer days: the shared mock
    (term_years 1.0) 300 days after the trade has T_remaining = 1 - 300/365 = 65/365."""
    s = ticket_a_inception()                                    # term_years 1.0
    late = s.trade_instant + np.timedelta64(300, "D")           # 2027-05-13T20:00
    with pytest.raises(S.ClockError) as exc:                    # wrong T at the trade instant
        B.structure_book(s, as_of=s.trade_instant, T=0.5)
    e = exc.value
    assert e.kind == "mismatch"
    assert e.clock == "term_years"
    assert_close(e.values["T"], 0.5, rtol=1e-15)
    assert_close(e.values["T_remaining"], 1.0, rtol=1e-15)
    assert_close(e.values["t_elapsed"], 0.0, atol=1e-300)
    with pytest.raises(S.ClockError) as exc:                    # the inception T, 300 days on
        B.structure_book(s, as_of=late, T=1.0)
    e = exc.value
    assert e.kind == "mismatch"
    assert e.clock == "term_years"
    assert_close(e.values["T"], 1.0, rtol=1e-15)
    assert_close(e.values["T_remaining"], 65 / 365, rtol=1e-13)
    assert_close(e.values["t_elapsed"], 300 / 365, rtol=1e-14)
    assert e.values["as_of"] == _us("2027-05-13T20:00")
    book = B.structure_book(s, as_of=late, T=65 / 365)          # the structure's own T passes
    assert_close(book.expiry, np.full(4, 65 / 365), rtol=1e-15)
    # a t_elapsed-only stamp off a whole day (us-rounded, <= 1.6e-14 years) stays consistent
    T_half = 1.0 - 60.5 / 365
    clock = s.resolve_clock(T_half, t_elapsed=60.5 / 365)
    assert clock.as_of == _us("2026-09-16T08:00")
    book = B.structure_book(s, as_of=clock.as_of, T=T_half)
    assert_close(book.expiry, np.full(4, T_half), rtol=1e-15)


@both_kinds
def test_price_structure_term_years_clock_refuses_a_pricer_T_off_the_clock(kind):
    """Review R1-01 regression through ``price_structure``: the mock pricer (T = 1) at an as_of
    300 days after the trade, and a T = 0.5 pricer at the trade instant, both raise ClockError
    "mismatch" on the term-years clock (they used to return the package value at the pricer's T:
    737.1062820 and 750.5799301 per share). The pricer at the clock's T = 65/365 prices."""
    s = ticket_a_inception()
    p = mock_skew_pricer_of(kind)
    late = s.trade_instant + np.timedelta64(300, "D")
    with pytest.raises(S.ClockError) as exc:
        B.price_structure(s, p, as_of=late)
    assert exc.value.kind == "mismatch"
    assert exc.value.clock == "term_years"
    assert_close(exc.value.values["T_remaining"], 65 / 365, rtol=1e-13)
    with pytest.raises(S.ClockError) as exc:
        B.price_structure(s, p.with_market(T=0.5), as_of=s.trade_instant)
    assert exc.value.kind == "mismatch"
    assert exc.value.clock == "term_years"
    assert_close(exc.value.values["T_remaining"], 1.0, rtol=1e-15)
    sp = B.price_structure(s, p.with_market(T=65 / 365), as_of=late)
    assert_close(sp.book.expiry, np.full(4, 65 / 365), rtol=1e-15)
    assert sp.diagnostics["clock"] == "term_years"


def test_instrument_ids_do_not_depend_on_the_expiry_input_type():
    import datetime as dt

    ids = set()
    for expiry in ("2027-05-21", dt.date(2027, 5, 21), np.datetime64("2027-05-21"),
                   "2027-05-21T20:00:00Z"):
        s = ticket_b(expiry=expiry)
        book = B.structure_book(s, as_of=f5_as_of(), T=F5_T)
        ids.add(tuple(book.instrument_id.tolist()))
        assert "SPY-20270521-P-739.17" in book.instrument_id.tolist()
    assert len(ids) == 1
    s = ticket_a_inception()
    book = B.structure_book(s, as_of=s.trade_instant, T=1.0)
    assert book.instrument_id.tolist() == ["SPY-20270716-C-7.4538", "SPY-20270716-P-745.38",
                                           "SPY-20270716-P-670.842", "SPY-20270716-C-862.2231188"]


def test_structure_book_post_condition_and_input_checks():
    s = ticket_b()
    as_of = f5_as_of()
    with pytest.raises(S.ClockError) as exc:
        B.structure_book(s, as_of=as_of, T=0.85)
    assert exc.value.kind == "mismatch" and exc.value.clock == "dates"
    assert_close(exc.value.values["T"], 0.85, rtol=1e-15)
    assert_close(exc.value.values["book_tau"], 307 / 365, rtol=1e-12)
    with pytest.raises(S.ClockError):                                # stamped at the trade instant
        B.structure_book(s, as_of=s.trade_instant, T=F5_T)
    with pytest.raises(ValueError, match="as_of"):
        B.structure_book(s, as_of="2026-07-18", T=F5_T)             # an instant is required
    for bad in (math.nan, -1.0, True, None, "0.8"):
        with pytest.raises(ValueError, match="T"):
            B.structure_book(s, as_of=as_of, T=bad)
    with pytest.raises(ValueError, match="structure"):
        B.structure_book("ticket", as_of=as_of, T=F5_T)


# --------------------------------------------------------------------------------------------- #
# policy and snapshot
# --------------------------------------------------------------------------------------------- #
@both_kinds
def test_structure_policy_and_snapshot(kind):
    s, p = ticket_b(), f5_pricer_of(kind)
    as_of = f5_as_of()
    pol = B.structure_policy(p)
    assert isinstance(pol, PricingPolicy) and pol.european == PricerSpec("black_scholes")
    snap = B.structure_snapshot(s, p, as_of=as_of)
    assert snap.as_of == as_of and snap.source == "dlab.structures"
    assert_close(snap.spot["SPY"], F5["spot"], rtol=1e-15)
    assert_close([snap.rate, snap.div_yield["SPY"]], [F5["r"], F5["q"]], rtol=1e-15)
    ids = B.structure_book(s, as_of=as_of, T=F5_T).instrument_id.tolist()
    assert list(snap.implied_vol) == ids
    assert_close([snap.implied_vol[i] for i in ids], O.F5_SIGMAS, rtol=1e-12)
    assert_close([snap.implied_vol[i] for i in ids], [0.550489, 0.157879, 0.166861, 0.144429],
                 atol=1e-6)
    for model in ("merton", "heston"):
        m = model_pricer_of(kind, model)
        assert dict(B.structure_snapshot(s, m, as_of=as_of, source="test").implied_vol) == {}
    with pytest.raises(ValueError, match="pricer_spec"):
        B.structure_policy(object())


# --------------------------------------------------------------------------------------------- #
# price_structure: F5 values, blotter, IV codes (S7)
# --------------------------------------------------------------------------------------------- #
@both_kinds
def test_price_structure_f5_values_vs_oracle(kind):
    s, p = ticket_b(), f5_pricer_of(kind)
    sp = B.price_structure(s, p, as_of=f5_as_of())
    assert isinstance(sp, B.StructurePricing)
    assert sp.values.shape == (4,) and not sp.values.flags.writeable
    assert_close(sp.values, O.F5_LEG_VALUES, atol=1e-9)
    assert_close(sp.values, [730.885247, 30.765857, 10.384814, 9.758225], atol=1e-6)
    assert type(sp.package_value) is float
    assert_close(sp.package_value, O.F5_PACKAGE["price"], atol=1e-9)
    assert_close(sp.package_value, 741.508065, atol=1e-6)
    assert sp.measure == "Q" and sp.model_id == "black_scholes"
    assert sp.vega_kind == "sigma" and sp.vol_basis == "bs_iv"
    assert sp.package_greeks is None and sp.exposure is None and sp.dollar_greeks is None
    assert isinstance(sp.book, Book) and sp.prices.value.shape == (4,)
    rows = sp.blotter
    assert isinstance(rows, tuple) and [r.role for r in rows] == list(S.LEG_ROLES)
    assert all(isinstance(r, LegRow) for r in rows)
    assert_close([r.vol_input for r in rows], O.F5_SIGMAS, rtol=1e-12)
    assert_close([r.vol_input for r in rows], [0.550489, 0.157879, 0.166861, 0.144429],
                 atol=1e-6)
    assert_close([r.price for r in rows], O.F5_LEG_VALUES, atol=1e-9)
    assert_close([r.value_usd for r in rows],
                 np.array(TB["sides"]) * np.array(O.F5_LEG_VALUES) * N_B, rtol=1e-12)
    assert_close([r.ratio_vs_level for r in rows], np.array(TB["strikes"]) / 739.17, rtol=1e-15)
    assert_close([r.ratio_vs_reference for r in rows], np.array(TB["strikes"]) / 734.53,
                 rtol=1e-15)
    assert all(r.measure == "Q" and r.model_id == "black_scholes" for r in rows)
    assert isinstance(sp.units, MappingProxyType) and isinstance(sp.diagnostics, MappingProxyType)
    for key in ("values", "package_value", "delta", "vega", "rho_b", "dollar_greeks.vega",
                "dollar_greeks.delta_dollars"):
        assert key in sp.units, key
    assert sp.diagnostics["dropped_extras"] == () and sp.diagnostics["missing_dollar_keys"] == ()
    assert sp.diagnostics["pricer_name"] == p.name and sp.diagnostics["pricer_kind"] == "model"
    other = B.price_structure(s, p, as_of=f5_as_of())
    assert sp != other                                              # eq=False


@both_kinds
def test_blotter_iv_s7_codes_f5(kind):
    sp = B.price_structure(ticket_b(), f5_pricer_of(kind), as_of=f5_as_of())
    deep, *rest = sp.blotter
    assert deep.iv is None
    assert deep.iv_code == S.IV_CODE_DEEP_SUPPRESSED == "deep_leg_suppressed"
    assert deep.iv_engine_code == "at_lower_bound"
    for row, sig in zip(rest, O.F5_SIGMAS[1:]):
        assert row.iv_code == row.iv_engine_code == "ok"
        assert_close(row.iv, sig, atol=1e-10)
        assert_close(row.iv, O.bs_iv(row.price, F5["spot"], row.strike, F5_T, F5["r"], F5["q"],
                                     row.right), atol=1e-10)


@both_kinds
def test_blotter_iv_s7_codes_ticket_a_inception(kind):
    s = ticket_a_inception()
    sp = B.price_structure(s, mock_skew_pricer_of(kind), as_of=s.trade_instant)
    deep = sp.blotter[0]
    assert_close(deep.vol_input, O.MOCK_MARKS[0.01], rtol=1e-12)
    assert_close(deep.vol_input, 0.567913, atol=1e-6)
    assert deep.iv is None and deep.iv_code == "deep_leg_suppressed"
    assert deep.iv_engine_code == "at_lower_bound"
    assert_close(deep.price, O.MOCK_FORWARD_INTRINSIC, atol=1e-9)
    assert_close(sp.package_value, O.MOCK_BUDGET, atol=1e-8 * 745.38)   # inception identity
    for row in sp.blotter[1:]:
        assert row.iv_code == "ok"
        assert_close(row.iv, row.vol_input, atol=1e-10)


@both_kinds
def test_as_of_propagates_on_a_t_elapsed_only_clock(kind):
    s = ticket_b()
    p = f5_pricer_of(kind)
    clock = s.resolve_clock(p.T, t_elapsed=60 / 365)
    assert clock.valuation is None
    sp = B.price_structure(s, p, as_of=clock.as_of, greeks=True)
    assert (sp.book.as_of == _us("2026-07-18T20:00")).all()
    assert sp.exposure.as_of == _us("2026-07-18T20:00")
    assert sp.diagnostics["as_of"] == _us("2026-07-18T20:00")
    assert_close(sp.package_value, O.F5_PACKAGE["price"], atol=1e-9)


# --------------------------------------------------------------------------------------------- #
# Greeks (S8): raw package Greeks and dollar Greeks only from exposure.aggregate
# --------------------------------------------------------------------------------------------- #
@both_kinds
def test_f5_package_and_dollar_greeks_vs_oracle(kind):
    sp = B.price_structure(ticket_b(), f5_pricer_of(kind), as_of=f5_as_of(), greeks=True)
    g, P = sp.package_greeks, O.F5_PACKAGE
    assert isinstance(g, GreekVector) and g.vega_kind == "sigma"
    for f in ("delta", "gamma", "vega", "theta", "rho", "epsilon"):
        assert type(getattr(g, f)) is float
        assert_close(getattr(g, f), P[f], rtol=1e-10, label=f)
    assert_close(g.extras["rho_b"], P["rho_b"], rtol=1e-10)
    assert_close(g.delta, 0.584192, atol=1e-6)
    for f in ("vanna", "volga", "charm", "veta", "speed", "zomma", "color", "ultima"):
        assert getattr(g, f) is None                                 # not computed: stays None
    S0 = F5["spot"]
    want = {"delta_dollars": P["delta"] * S0 * N_B,
            "gamma_pnl_1pct": 0.5 * P["gamma"] * (0.01 * S0) ** 2 * N_B,
            "vega": P["vega"] * 0.01 * N_B,
            "theta": P["theta"] / 365.0 * N_B,
            "rho": P["rho"] * 0.01 * N_B,
            "rho_b": P["rho_b"] * 0.01 * N_B,
            "epsilon": P["epsilon"] * 0.01 * N_B}
    d = sp.dollar_greeks
    assert isinstance(d, MappingProxyType) and set(d) == set(want)
    assert set(d) <= set(S.DOLLAR_KEYS)
    for k, v in want.items():
        assert type(d[k]) is float
        assert_close(d[k], v, rtol=1e-10, label=k)
    assert f"{d['delta_dollars']:,.2f}" == "8,970,160.86"
    assert f"{d['gamma_pnl_1pct']:,.2f}" == "-788.49"
    assert f"{d['vega']:,.2f}" == "-19,234.89"
    assert f"{d['theta']:,.2f}" == "1,476.68"
    t = sp.exposure.table("structure")
    assert_close(t.raw_net["delta"][0], N_B * P["delta"], rtol=1e-12)
    assert sp.exposure.measures == ("Q",) and sp.exposure.vol_bases == ("bs_iv",)
    assert "sigma" in sp.units["vega"] and "sigma" in sp.units["dollar_greeks.vega"]
    cash = B.price_structure(ticket_b(), f5_pricer_of(kind), as_of=f5_as_of(), greeks=True,
                             conventions=ConventionSet(gamma="cash_1pct"))
    assert "gamma_pnl_1pct" not in cash.dollar_greeks
    assert_close(cash.dollar_greeks["cash_gamma_1pct"], P["gamma"] * S0 ** 2 * 0.01 * N_B,
                 rtol=1e-10)
    assert_close(cash.dollar_greeks["cash_gamma_1pct"], 200.0 * d["gamma_pnl_1pct"], rtol=1e-12)


@both_kinds
def test_package_greeks_extras_rho_b_kept_others_dropped(kind, monkeypatch):
    real = B.price_positions

    def with_extra(book, **kw):
        bp = real(book, **kw)
        if bp.greeks is not None:
            g = bp.greeks
            extras = dict(g.extras)
            extras["se_delta"] = np.full(4, 0.1)
            bp = dataclasses.replace(bp, greeks=dataclasses.replace(g, extras=extras))
        return bp

    monkeypatch.setattr(B, "price_positions", with_extra)
    sp = B.price_structure(ticket_b(), f5_pricer_of(kind), as_of=f5_as_of(), greeks=True)
    assert set(sp.package_greeks.extras) == {"rho_b"}
    assert sp.diagnostics["dropped_extras"] == ("se_delta",)
    per_leg = [O.bs_greeks(F5["spot"], K, F5_T, F5["r"], F5["q"], sig, cp)["rho_b"]
               for K, cp, sig in zip(TB["strikes"], TB["rights"], O.F5_SIGMAS)]
    assert_close(sp.package_greeks.extras["rho_b"], math.fsum(
        side * x for side, x in zip(TB["sides"], per_leg)), rtol=1e-10)


@both_kinds
def test_nan_leg_greek_propagates_to_the_package_and_is_listed(kind, monkeypatch):
    real = B.price_positions

    def nan_gamma(book, **kw):
        bp = real(book, **kw)
        g = bp.greeks
        gamma = np.array(g.gamma, dtype=float)
        gamma[2] = np.nan
        return dataclasses.replace(bp, greeks=dataclasses.replace(g, gamma=gamma))

    monkeypatch.setattr(B, "price_positions", nan_gamma)
    sp = B.price_structure(ticket_b(), f5_pricer_of(kind), as_of=f5_as_of(), greeks=True)
    assert math.isnan(sp.package_greeks.gamma)
    assert_close(sp.package_greeks.delta, O.F5_PACKAGE["delta"], rtol=1e-10)
    assert math.isnan(sp.dollar_greeks["gamma_pnl_1pct"])
    assert "gamma_pnl_1pct" in sp.diagnostics["missing_dollar_keys"]


def test_nan_engine_value_propagates_without_raising():
    class NanSigma(SkewStub):
        def leg_sigma(self, K, *, role=None):
            v = super().leg_sigma(K, role=role)
            return math.nan if role == "buffer_end" else v

    stub = NanSigma(**{f.name: getattr(f5_stub(), f.name) for f in dataclasses.fields(SkewStub)})
    sp = B.price_structure(ticket_b(), stub, as_of=f5_as_of())
    assert math.isnan(sp.values[2]) and math.isnan(sp.package_value)
    row = sp.blotter[2]
    assert row.iv is None and math.isnan(row.price) and math.isnan(row.value_usd)
    assert_close(sp.values[[0, 1, 3]], np.array(O.F5_LEG_VALUES)[[0, 1, 3]], atol=1e-9)


# --------------------------------------------------------------------------------------------- #
# wiring: Book path = direct engine; model engines (wiring tests, not goldens)
# --------------------------------------------------------------------------------------------- #
@both_kinds
def test_wiring_book_path_equals_direct_bs_engine(kind):
    s, p = ticket_b(), f5_pricer_of(kind)
    sp = B.price_structure(s, p, as_of=f5_as_of())
    direct = [bsm.price(p.spot, K, p.T, p.r, p.leg_sigma(K), p.q, cp).price
              for K, cp in zip(s.strikes, s.rights)]
    assert_close(sp.values, direct, rtol=1e-13)


@both_kinds
@pytest.mark.parametrize("model", ["merton", "heston"])
def test_wiring_model_engines_book_path_equals_direct_engine(model, kind):
    """Wiring: the Book path equals direct engine calls with the pricer's own spec parameters
    (merton lam / mu_j / delta explicit; heston by keywords, no quadrature overrides). The values
    are pinned against the oracle in ``test_g1b_every_mock_pricer_book_path_vs_oracle``."""
    s = ticket_b()
    p = model_pricer_of(kind, model)
    spec = p.pricer_spec()
    sp = B.price_structure(s, p, as_of=f5_as_of())
    assert dict(B.structure_snapshot(s, p, as_of=f5_as_of()).implied_vol) == {}
    prm = spec.params
    if model == "merton":
        direct = [merton.price(p.spot, K, p.T, p.r, prm["sigma"], p.q, cp, lam=prm["lam"],
                               mu_j=prm["mu_j"], delta=prm["delta"]).price
                  for K, cp in zip(s.strikes, s.rights)]
    else:
        assert "u_max" not in prm and "n_nodes" not in prm
        direct = [heston.price(p.spot, K, p.T, p.r, q=p.q, right=cp, **prm).price
                  for K, cp in zip(s.strikes, s.rights)]
    assert_close(sp.values, direct, rtol=1e-12)
    assert sp.measure == spec.measure == f"Q-model:{model}"
    assert sp.vol_basis == spec.vol_basis
    assert all(r.measure == spec.measure for r in sp.blotter)        # IV inherits (GP-27)
    assert all(math.isnan(r.vol_input) for r in sp.blotter)
    assert sp.blotter[0].iv is None and sp.blotter[0].iv_code == "deep_leg_suppressed"


@both_kinds
def test_heston_package_greeks_carry_sqrt_v0_vega(kind):
    s = ticket_b()
    p = model_pricer_of(kind, "heston")
    sp = B.price_structure(s, p, as_of=f5_as_of(), greeks=True)
    assert sp.vega_kind == "sqrt_v0" and sp.package_greeks.vega_kind == "sqrt_v0"
    assert "sqrt_v0" in sp.units["vega"] and "sqrt_v0" in sp.units["dollar_greeks.vega"]
    assert math.isfinite(sp.package_greeks.vega) and math.isfinite(sp.dollar_greeks["vega"])
    assert sp.exposure.vol_bases == ("model:heston:sqrt_v0",)


# --------------------------------------------------------------------------------------------- #
# G1b: every real mock pricer through the Book path vs the independent oracle
# --------------------------------------------------------------------------------------------- #
def _oracle_leg(key: str, K: float, cp: str) -> float:
    """Independent per-leg value at the mock market (T = 1) for each T1 pricer key: closed form,
    the oracle's own CRR / LR rollbacks, the log-space CN PDE, the Merton Poisson series and the
    repo Lewis oracle (golden; never dlab)."""
    S0, r, q, T, sig = MOCK["spot"], MOCK["r"], MOCK["q"], MOCK["T"], MOCK["flat_sigma"]
    if key == "bs_flat":
        return O.bs(S0, K, T, r, q, sig, cp)
    if key == "bs_skew":
        k = MOCK["skew"]
        return O.bs(S0, K, T, r, q, float(O.skew(K, k["atm"], k["slope"], k["floor"],
                                                  O.MOCK_F0)), cp)
    if key == "crr801":
        return O.crr(S0, K, T, r, q, sig, MOCK["lattice_steps"], cp)
    if key == "lr801":
        return O.lr(S0, K, T, r, q, sig, MOCK["lattice_steps"], cp)
    if key == "fdm301":
        f = MOCK["fdm"]
        return O.fdm(S0, K, T, r, q, sig, cp, n_space=f["n_space"], n_time=f["n_time"],
                     rannacher_steps=f["rannacher_steps"])
    if key == "merton":
        me = MOCK["merton"]
        return O.merton_series(S0, K, T, r, q, O.MERTON_SIGMA_DIFF, me["lam"], me["mu_j"],
                               me["delta"], cp)
    h = MOCK["heston"]
    assert key == "heston"
    return O.heston_lewis(S0, K, T, r, q, h["kappa"], h["theta"], h["xi"], h["rho"], h["v0"], cp)


# per-share abs tolerance of the Book path vs the oracle (measured: BS 8.5e-14, CRR / LR / FDM
# 0.0, Merton 4.8e-14, Heston adaptive vs Lewis 3.4e-13)
ORACLE_ATOL = {"bs_flat": 1e-10, "bs_skew": 1e-10, "crr801": 1e-9, "lr801": 1e-9,
               "fdm301": 1e-9, "merton": 1e-10, "heston": 1e-9}


def test_g1b_every_mock_pricer_book_path_vs_oracle():
    """Ticket-A inception structure (plug 862.2231188, T = 1) priced through the Book path by each
    real T1 pricer: leg values and package vs the independent oracle; blotter IVs (S7) vs the
    oracle BS inversion of the oracle price; labels per row (GP-27)."""
    s = ticket_a_inception()
    S0, r, q, T = MOCK["spot"], MOCK["r"], MOCK["q"], MOCK["T"]
    pricers = FX.mock_pricers()
    assert set(pricers) == set(ORACLE_ATOL)
    for key, p in pricers.items():
        sp = B.price_structure(s, p, as_of=s.trade_instant)
        ora = [_oracle_leg(key, K, cp) for K, cp in zip(s.strikes, s.rights)]
        assert_close(sp.values, ora, atol=ORACLE_ATOL[key], label=key)
        assert_close(sp.package_value, math.fsum(sd * v for sd, v in zip(s.sides, ora)),
                     atol=2 * ORACLE_ATOL[key], label=key)
        assert (sp.measure, sp.model_id, sp.vega_kind, sp.vol_basis) == \
            (p.measure, p.model_id, p.vega_kind, p.vol_basis), key
        assert sp.diagnostics["pricer_name"] == key and sp.diagnostics["pricer_kind"] == p.kind
        deep, *rest = sp.blotter
        # S7: the deep leg never reports an IV, whatever the engine's raw code (measured: BS and
        # Merton at_lower_bound, CRR / LR / Heston low_vega, FDM "ok" at 3.36e-3 above the bound)
        assert deep.iv is None and deep.iv_code == S.IV_CODE_DEEP_SUPPRESSED, key
        _, info = implied_vol(deep.price, S0, deep.strike, T, r, q, "call", return_info=True)
        assert deep.iv_engine_code == str(np.asarray(info["code"]).reshape(-1)[0]), key
        if p.vol_basis == "bs_iv" and p.kind == "model":             # BS deep legs (pinned)
            assert deep.iv_engine_code == "at_lower_bound", key
        for row, v in zip(rest, ora[1:]):
            assert row.iv_code == row.iv_engine_code == "ok", (key, row.role)
            assert_close(row.iv, O.bs_iv(v, S0, row.strike, T, r, q, row.right), atol=1e-10,
                         label=f"{key}:{row.role}")
        for row in sp.blotter:
            assert row.measure == p.measure and row.model_id == p.model_id, key
            assert not (row.iv is None and row.iv_code == "ok"), key
            if p.vol_basis == "bs_iv":
                assert_close(row.vol_input, p.leg_sigma(row.strike, role=row.role), rtol=1e-15)
            else:
                assert math.isnan(row.vol_input), key


def test_g1b_wiring_every_mock_pricer_book_path_equals_its_adapter():
    """Wiring: the Book path values equal each adapter's own price() (the numbers are pinned
    against the oracle in ``test_g1b_every_mock_pricer_book_path_vs_oracle``)."""
    s = ticket_a_inception()
    for key, p in FX.mock_pricers().items():
        sp = B.price_structure(s, p, as_of=s.trade_instant)
        direct = [p.price(K, cp, role=role) for K, cp, role in zip(s.strikes, s.rights, s.roles)]
        assert_close(sp.values, direct, rtol=1e-12, label=key)
        assert sp.measure == p.measure and sp.model_id == p.model_id, key
        snap = B.structure_snapshot(s, p, as_of=s.trade_instant)
        assert (len(snap.implied_vol) == 4) == (p.vol_basis == "bs_iv"), key


def _f5_model_package(model: str, *, S: float, x: float | None = None) -> float:
    """Oracle package value per share of Ticket B at the F5 market (T = 307/365) under the mock
    Merton (x = diffusion sigma) or Heston (x = sqrt(v0)) parameters."""
    r, q = F5["r"], F5["q"]
    legs = zip(TB["strikes"], TB["rights"], TB["sides"])
    if model == "merton":
        me = MOCK["merton"]
        sig = O.MERTON_SIGMA_DIFF if x is None else x
        return math.fsum(sd * O.merton_series(S, K, F5_T, r, q, sig, me["lam"], me["mu_j"],
                                              me["delta"], cp) for K, cp, sd in legs)
    h = MOCK["heston"]
    v0 = h["v0"] if x is None else x * x
    return math.fsum(sd * O.heston_lewis(S, K, F5_T, r, q, h["kappa"], h["theta"], h["xi"],
                                         h["rho"], v0, cp) for K, cp, sd in legs)


@pytest.mark.parametrize("model", ["merton", "heston"])
def test_g1b_model_engine_package_greeks_vs_oracle_differences(model):
    """Real Merton / Heston pricers at the F5 market: the package value, delta, gamma and the
    vega of the engine's own vega_kind (Merton per 1.00 of the diffusion sigma; Heston per 1.00
    of sqrt(v0), ERRATA HP-28) against central differences of the oracle package value
    (measured |dlab - FD|: delta 6.6e-10 / 1.8e-9, gamma 4.0e-10 / 9.4e-10, vega 1.2e-7 / 2.1e-5;
    a per-v0 Heston vega would be about -46 instead of -14.78). Dollar keys come from aggregate."""
    p = model_pricer_of("fixture", model)
    sp = B.price_structure(ticket_b(), p, as_of=f5_as_of(), greeks=True)
    S0 = F5["spot"]
    assert_close(sp.package_value, _f5_model_package(model, S=S0), atol=1e-9)
    h = 0.01                                                           # currency
    up, mid, dn = (_f5_model_package(model, S=S0 + d) for d in (h, 0.0, -h))
    delta_fd = (up - dn) / (2 * h)
    gamma_fd = (up - 2 * mid + dn) / (h * h)
    g = sp.package_greeks
    assert_close(g.delta, delta_fd, atol=1e-7)
    assert_close(g.gamma, gamma_fd, atol=1e-7)
    x0, hx, vtol = ((O.MERTON_SIGMA_DIFF, 1e-5, 1e-5) if model == "merton"
                    else (math.sqrt(MOCK["heston"]["v0"]), 1e-4, 1e-4))
    vega_fd = (_f5_model_package(model, S=S0, x=x0 + hx)
               - _f5_model_package(model, S=S0, x=x0 - hx)) / (2 * hx)
    assert_close(g.vega, vega_fd, atol=vtol)
    assert g.vega_kind == p.vega_kind
    d = sp.dollar_greeks
    assert sp.diagnostics["missing_dollar_keys"] == ()
    assert set(d) == set(S.DOLLAR_KEYS) - {"cash_gamma_1pct"}
    assert all(math.isfinite(v) for v in d.values())
    assert_close(d["delta_dollars"], delta_fd * S0 * N_B, rtol=1e-7)
    assert_close(d["vega"], vega_fd * 0.01 * N_B, rtol=1e-5)
    assert sp.exposure.measures == (p.measure,) and sp.exposure.vol_bases == (p.vol_basis,)
    assert p.vega_kind in sp.units["vega"] and p.vega_kind in sp.units["dollar_greeks.vega"]


@pytest.mark.parametrize("key", ["crr801", "fdm301"])
def test_g1b_method_engine_greeks_populated(key):
    """Lattice / PDE pricers with greeks=True: every dollar key present and finite (none missing),
    vega per 1.00 sigma, structure delta = N x package delta; the package delta agrees with the
    BS-flat oracle to the method's accuracy (sanity, measured |diff| 1.2e-5 CRR, 1.7e-4 FDM)."""
    s = ticket_a_inception()
    p = FX.mock_pricers()[key]
    sp = B.price_structure(s, p, as_of=s.trade_instant, greeks=True)
    d = sp.dollar_greeks
    assert sp.diagnostics["missing_dollar_keys"] == ()
    assert set(d) == set(S.DOLLAR_KEYS) - {"cash_gamma_1pct"}
    assert all(math.isfinite(v) for v in d.values())
    assert sp.package_greeks.vega_kind == "sigma" and "sigma" in sp.units["dollar_greeks.vega"]
    N_A = TA["contracts"] * O.CONTRACT_MULTIPLIER
    assert_close(sp.exposure.table("structure").raw_net["delta"][0], N_A * sp.package_greeks.delta,
                 rtol=1e-12)
    bs_delta = math.fsum(sd * O.bs_greeks(MOCK["spot"], K, 1.0, MOCK["r"], MOCK["q"],
                                          MOCK["flat_sigma"], cp)["delta"]
                         for K, cp, sd in zip(s.strikes, s.rights, s.sides))
    assert_close(sp.package_greeks.delta, bs_delta, atol=1e-3)
    assert sp.exposure.vol_bases == ("bs_iv",) and sp.exposure.measures == ("Q",)


# --------------------------------------------------------------------------------------------- #
# labels, pricer checks, hygiene
# --------------------------------------------------------------------------------------------- #
def test_a_book_mixing_bs_and_heston_rows_raises_in_aggregate():
    """Mixing is impossible through the bridge (one pricer per structure); a hand-built book that
    mixes vol bases raises in aggregate (Phase 3 L11; regression for DO.C10)."""
    book = Book.from_arrays(position_id=["a", "b"], instrument_id=["SPY-C-700", "SPY-C-800"],
                            underlying_id="SPY", quantity=[1.0, -1.0],
                            as_of="2026-07-18T20:00Z", right="call", strike=[700.0, 800.0],
                            expiry=0.84, structure_id="S")
    g = GreekVector(delta=np.array([0.6, 0.3]), vega=np.array([200.0, 150.0]))
    with pytest.raises(ValueError, match="vol"):
        aggregate(book, g, spot=745.38, measure=np.array(["Q", "Q-model:heston"]),
                  vega_kind=np.array(["sigma", "sqrt_v0"]),
                  vol_basis=np.array(["bs_iv", "model:heston:sqrt_v0"]),
                  levels={"structure": ("fund_id", "structure_id")})


def test_price_structure_checks_the_pricer():
    s = ticket_b()

    @dataclass(frozen=True)
    class Partial:
        spot: float = 745.38
        name: str = "partial"

    with pytest.raises(ValueError, match="leg_sigma"):
        B.price_structure(s, Partial(), as_of=f5_as_of())
    wrong = dataclasses.replace(f5_stub(), measure="Q-model:other")
    with pytest.raises(ValueError, match="measure"):
        B.price_structure(s, wrong, as_of=f5_as_of())
    with pytest.raises(ValueError, match="spot"):
        B.price_structure(s, f5_stub(spot=math.nan), as_of=f5_as_of())
    with pytest.raises(S.ClockError):
        B.price_structure(s, f5_stub(T=0.85), as_of=f5_as_of())
    with pytest.raises(S.ClockError):                                 # real pricer, wrong T
        B.price_structure(s, FX.f5_pricer().with_market(T=0.85), as_of=f5_as_of())
    with pytest.raises(ValueError, match="conventions"):
        B.price_structure(s, f5_stub(), as_of=f5_as_of(), conventions="365")
    with pytest.raises(ValueError, match="greeks"):
        B.price_structure(s, f5_stub(), as_of=f5_as_of(), order=2)


@both_kinds
def test_no_gamma_usd_key_anywhere(kind):
    sp = B.price_structure(ticket_b(), f5_pricer_of(kind), as_of=f5_as_of(), greeks=True)
    keys = [*sp.units, *sp.dollar_greeks, *sp.diagnostics]
    for row in sp.blotter:
        keys += list(row.units)
    keys += [f.name for f in dataclasses.fields(B.StructurePricing)]
    assert not [k for k in keys if GAMMA_USD.search(k)]


def test_structure_pricing_validates_measure():
    sp = B.price_structure(ticket_b(), f5_stub(), as_of=f5_as_of())
    with pytest.raises(ValueError, match="measure"):
        dataclasses.replace(sp, measure="P")
    with pytest.raises(ValueError, match="values"):
        dataclasses.replace(sp, values=np.zeros(3))
