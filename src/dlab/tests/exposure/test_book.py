"""Tests for dlab.exposure.book.Book (Phase 3 contract §1.6; catalog GP.C04, GP.C05; L6, L7, L9).

The Book is the columnar, validated position table that exposure and attribution consume. These
tests pin construction (from rows and from arrays), the normalization rules (sentinels, equity
columns, absent beta), every validation rule (each names the first offending position_id),
select / with_quantity, tau_at under the three tau sources, and group_codes (including the 1e5-row,
4-key overflow check of §1.6).
"""
from __future__ import annotations

import dataclasses
import datetime as dt

import numpy as np
import pytest

from dlab.core.daycount import year_fraction
from dlab.core.instruments import Equity, Option
from dlab.data.schemas import BookRow
from dlab.exposure.book import COLUMNS, NO_FUND, UNSTRUCTURED, Book
from dlab.tests._helpers import assert_close

T_FRI = "2026-11-20T21:00:00Z"
T_MON = "2026-11-23T21:00:00Z"
EXP_6M = np.datetime64("2026-11-20T21:00:00", "us") + np.timedelta64(182 * 86400 + 43200, "s")


def _arrays(**over):
    base = dict(position_id=["P1", "P2", "P3"], instrument_id=["C100", "P95", "SH"],
                underlying_id="A", quantity=[10.0, -5.0, 300.0], as_of=T_FRI,
                kind=["option", "option", "equity"], right=["call", "put", ""],
                style=["european", "european", "european"], strike=[100.0, 95.0, np.nan],
                expiry=[0.5, 0.5, np.nan])
    base.update(over)
    return base


def _book(**over) -> Book:
    return Book.from_arrays(**_arrays(**over))


# ============================================================================ construction

def test_from_arrays_columns_dtypes_defaults_and_read_only():
    b = _book()
    assert b.n == 3 and len(b) == 3
    for name in ("position_id", "instrument_id", "underlying_id", "fund_id", "structure_id",
                 "kind", "right", "style", "beta_measure"):
        assert getattr(b, name).dtype.kind == "U", name
    for name in ("strike", "expiry", "quantity", "multiplier", "beta_u"):
        assert getattr(b, name).dtype == np.float64, name
    for name in ("expiry_at", "as_of"):
        assert getattr(b, name).dtype == np.dtype("datetime64[us]"), name
    assert b.beta_source.dtype == object
    for name in COLUMNS:
        arr = getattr(b, name)
        assert arr.shape == (3,) and not arr.flags.writeable, name
    with pytest.raises(ValueError):
        b.quantity[0] = 1.0
    assert list(b.fund_id) == [NO_FUND] * 3 and list(b.structure_id) == [UNSTRUCTURED] * 3
    assert list(b.multiplier) == [100.0, 100.0, 1.0]          # None -> 100 options, 1 equity
    assert list(b.underlying_id) == ["A", "A", "A"]           # scalars broadcast to n
    assert_close(b.units, [1000.0, -500.0, 300.0], rtol=1e-15)
    assert list(b.is_option) == [True, True, False] and list(b.is_equity) == [False, False, True]
    assert np.all(np.isnat(b.expiry_at))
    assert np.all(b.as_of == np.datetime64("2026-11-20T21:00:00", "us"))
    # equity rows carry no right / style / strike / expiry; absent beta -> "" measure, None source
    assert b.right[2] == "" and b.style[2] == "" and np.isnan(b.strike[2])
    assert list(b.beta_measure) == ["", "", ""] and list(b.beta_source) == [None] * 3
    assert np.all(np.isnan(b.beta_u))


def test_from_arrays_copies_its_inputs():
    q = np.array([10.0, -5.0, 300.0])
    b = _book(quantity=q)
    q[0] = 99.0
    assert b.quantity[0] == 10.0


def test_from_rows_matches_from_arrays_and_resolves_instruments():
    opt_call = Option("call", 100.0, 0.5)                                  # no ids: row ids added
    opt_put = Option("put", 95.0, 0.5, instrument_id="P95", underlying_id="A")
    rows = [BookRow(opt_call, 10, instrument_id="C100", underlying_id="A", as_of=T_FRI,
                    position_id="P1"),
            BookRow(opt_put, -5, instrument_id="P95", underlying_id="A", as_of=T_FRI,
                    position_id="P2"),
            BookRow(None, 300, instrument_id="SH", underlying_id="A", as_of=T_FRI,
                    position_id="P3")]
    a, b = Book.from_rows(rows), _book()
    assert a == b
    for name in COLUMNS:
        x, y = getattr(a, name), getattr(b, name)
        if x.dtype.kind == "f":
            assert np.array_equal(x, y, equal_nan=True), name
        elif x.dtype.kind == "M":
            assert np.array_equal(x.view(np.int64), y.view(np.int64)), name
        else:
            assert list(x) == list(y), name


def test_from_rows_equity_instrument_ids_sentinels_and_default_position_id():
    rows = [BookRow(Equity("A"), 50, instrument_id="A.SH", underlying_id="A", as_of=T_FRI,
                    fund_id="F1"),
            BookRow(Option("call", 100.0, np.nan, expiry_at=EXP_6M), 2, instrument_id="C",
                    underlying_id="A", as_of=T_FRI, structure_id="S1",
                    beta_u=1.1, beta_source="ols:252d", beta_measure="P-forecast:ols")]
    b = Book.from_rows(rows)
    assert list(b.position_id) == ["F1|-|A.SH", "-|S1|C"]                  # resolved_position_id
    assert list(b.kind) == ["equity", "option"]
    assert list(b.fund_id) == ["F1", NO_FUND] and list(b.structure_id) == [UNSTRUCTURED, "S1"]
    assert b.multiplier[0] == 1.0 and b.multiplier[1] == 100.0
    assert b.expiry_at[1] == EXP_6M and np.isnan(b.expiry[1])
    assert b.beta_u[1] == 1.1 and b.beta_source[1] == "ols:252d"
    assert b.beta_measure[1] == "P-forecast:ols" and b.beta_measure[0] == ""


def test_from_rows_refuses_non_rows_array_contracts_and_foreign_instruments():
    with pytest.raises(ValueError, match="empty"):
        Book.from_rows([])
    with pytest.raises(ValueError, match="BookRow"):
        Book.from_rows([{"quantity": 1}])
    # BookRow itself refuses an array contract (review R5-7: one contract per row) ...
    with pytest.raises(ValueError, match="array strike.*one contract per row"):
        BookRow(Option("call", [100.0, 105.0], 0.5), 1, instrument_id="C", underlying_id="A",
                as_of=T_FRI)
    with pytest.raises(ValueError, match="array expiry.*one contract per row"):
        BookRow(Option("call", 100.0, [0.5, 1.0]), 1, instrument_id="C", underlying_id="A",
                as_of=T_FRI)
    # ... and Book.from_rows keeps its own check as defence in depth (a row mutated after build)
    arr = BookRow(Option("call", 100.0, 0.5), 1, instrument_id="C", underlying_id="A", as_of=T_FRI)
    object.__setattr__(arr, "instrument", Option("call", [100.0, 105.0], 0.5))
    with pytest.raises(ValueError, match="array strike"):
        Book.from_rows([arr])
    arr_t = BookRow(Option("call", 100.0, 0.5), 1, instrument_id="C", underlying_id="A", as_of=T_FRI)
    object.__setattr__(arr_t, "instrument", Option("call", 100.0, [0.5, 1.0]))
    with pytest.raises(ValueError, match="array expiry"):
        Book.from_rows([arr_t])

    @dataclasses.dataclass(frozen=True)
    class Swap:                                   # satisfies the Instrument protocol shape only
        underlying_id: str = "A"
        multiplier: float = 1.0
        instrument_id: str | None = None

        def revalue(self, snapshot, *, model=None, greeks=False, **params):  # pragma: no cover
            raise NotImplementedError

    row = BookRow(None, 1, instrument_id="SW", underlying_id="A", as_of=T_FRI)
    object.__setattr__(row, "instrument", Swap())             # BookRow itself refuses it
    with pytest.raises(ValueError, match="Swap"):
        Book.from_rows([row])


def test_empty_book_raises():
    with pytest.raises(ValueError, match="empty"):
        Book.from_arrays(position_id=[], instrument_id=[], underlying_id=[], quantity=[],
                         as_of=T_FRI)


def test_direct_construction_validates_like_from_arrays():
    b = _book()
    cols = {name: getattr(b, name) for name in COLUMNS}
    again = Book(**cols)
    assert again == b
    cols["quantity"] = np.array([1.0, np.nan, 2.0])
    with pytest.raises(ValueError, match="P2"):
        Book(**cols)


# ============================================================================ validation

@pytest.mark.parametrize("over, pid, text", [
    (dict(kind=["option", "future", "equity"]), "P2", "kind"),
    (dict(right=["call", "straddle", ""]), "P2", "right"),
    (dict(style=["european", "bermudan", "european"]), "P2", "style"),
    (dict(strike=[100.0, 0.0, np.nan]), "P2", "strike"),
    (dict(strike=[100.0, np.nan, np.nan]), "P2", "strike"),
    (dict(expiry=[0.5, -0.1, np.nan]), "P2", "expiry"),
    (dict(expiry=[0.5, np.nan, np.nan]), "P2", "expiry"),
    (dict(multiplier=[100.0, 0.0, 1.0]), "P2", "multiplier"),
    (dict(multiplier=[100.0, np.nan, 1.0]), "P2", "multiplier"),
    (dict(quantity=[10.0, np.nan, 300.0]), "P2", "quantity"),
    (dict(position_id=["P1", "P2", "P2"]), "P2", "unique"),
    (dict(instrument_id=["C100", "", "SH"]), "P2", "instrument_id"),
    (dict(instrument_id=["C100", " P95", "SH"]), "P2", "instrument_id"),
    (dict(underlying_id=["A", "<A>", "A"]), "P2", "underlying_id"),
    (dict(fund_id=["F1", "<cash>", "F1"]), "P2", "fund_id"),
    (dict(strike=[100.0, 95.0, 100.0]), "P3", "equity"),
    (dict(right=["call", "put", "call"]), "P3", "equity"),
    (dict(beta_u=[1.1, np.nan, np.nan]), "P1", "beta_source"),
    (dict(beta_u=[1.1, np.nan, np.nan], beta_source="x", beta_measure="Q"), "P1", "beta_measure"),
])
def test_validation_names_the_first_offending_position(over, pid, text):
    with pytest.raises(ValueError, match=text) as exc:
        _book(**over)
    assert pid in str(exc.value)


@pytest.mark.parametrize("name", ["strike", "expiry", "quantity", "multiplier", "beta_u"])
def test_infinite_numeric_inputs_raise(name):
    vals = {"strike": [100.0, np.inf, np.nan], "expiry": [0.5, np.inf, np.nan],
            "quantity": [10.0, -np.inf, 1.0], "multiplier": [100.0, np.inf, 1.0],
            "beta_u": [np.inf, np.nan, np.nan]}
    with pytest.raises(ValueError, match=name):
        _book(**{name: vals[name]})


def test_sentinels_are_accepted_only_in_their_own_column():
    b = _book(fund_id=[NO_FUND, "F1", None], structure_id=[UNSTRUCTURED, None, "S"])
    assert list(b.fund_id) == [NO_FUND, "F1", NO_FUND]
    assert list(b.structure_id) == [UNSTRUCTURED, UNSTRUCTURED, "S"]
    with pytest.raises(ValueError, match="structure_id"):
        _book(structure_id=[NO_FUND, None, None])
    with pytest.raises(ValueError, match="position_id"):
        _book(position_id=[UNSTRUCTURED, "P2", "P3"])
    with pytest.raises(ValueError, match="instrument_id"):
        _book(instrument_id=[None, "P95", "SH"])


def test_expiry_at_rules():
    at = [EXP_6M, "2027-05-22T09:00:00Z", None]
    b = _book(expiry=[np.nan, np.nan, np.nan], expiry_at=at)          # NaN expiry ok with expiry_at
    assert b.expiry_at[0] == b.expiry_at[1] == EXP_6M and np.isnat(b.expiry_at[2])
    with pytest.raises(ValueError, match="time of day"):
        _book(expiry_at=["2027-05-22", None, None])
    with pytest.raises(ValueError, match="time of day"):
        _book(expiry_at=np.array(["2027-05-22", "NaT", "NaT"], dtype="datetime64[D]"))
    with pytest.raises(ValueError, match="P3"):                        # equity has no expiry
        _book(expiry_at=[None, None, EXP_6M])
    with pytest.raises(ValueError, match="as_of"):
        _book(as_of=np.datetime64("NaT", "us"))
    with pytest.raises(ValueError, match="time of day"):
        _book(as_of="2026-11-20")


def test_beta_normalization_and_measures():
    b = _book(beta_u=[1.1, np.nan, 0.9], beta_source=["ols", "ignored", "ols"],
              beta_measure=["P", "P", "P-forecast:garch"])
    assert list(b.beta_measure) == ["P", "", "P-forecast:garch"]
    assert list(b.beta_source) == ["ols", None, "ols"]


# ============================================================================ methods

def test_select_by_mask_and_index():
    b = _book()
    s = b.select(np.array([True, False, True]))
    assert list(s.position_id) == ["P1", "P3"] and s.n == 2
    assert not s.quantity.flags.writeable
    s2 = b.select([2, 0])
    assert list(s2.position_id) == ["P3", "P1"]
    assert list(b.select(np.array([1])).position_id) == ["P2"]          # n = 1 stays a Book
    with pytest.raises(ValueError, match="empty"):
        b.select(np.zeros(3, bool))
    with pytest.raises(ValueError, match="duplicate"):
        b.select([0, 0])
    with pytest.raises(ValueError):
        b.select([5])
    with pytest.raises(ValueError):
        b.select(np.array([True, False]))


def test_with_quantity_revalidates_and_keeps_the_rest():
    b = _book()
    w = b.with_quantity([1.0, 0.0, -2.0])
    assert list(w.quantity) == [1.0, 0.0, -2.0] and list(b.quantity) == [10.0, -5.0, 300.0]
    assert list(w.position_id) == list(b.position_id)
    assert_close(w.units, [100.0, 0.0, -2.0], rtol=1e-15)
    with pytest.raises(ValueError, match="P2"):
        b.with_quantity([1.0, np.nan, 2.0])
    with pytest.raises(ValueError, match="shape"):
        b.with_quantity([1.0, 2.0])


def test_tau_at_sources():
    at = [EXP_6M, None, None]
    b = _book(expiry=[np.nan, 0.25, np.nan], expiry_at=at)
    tau, src = b.tau_at(T_FRI)
    assert_close(tau[:2], [0.5, 0.25], rtol=1e-15)
    assert np.isnan(tau[2])
    assert list(src) == ["expiry_at", "option.expiry", ""]
    tau_mon, _ = b.tau_at(T_MON)
    assert_close(tau_mon[0], 0.5 - 3.0 / 365.0, rtol=1e-15)
    assert_close(tau_mon[1], 0.25, rtol=1e-15)                     # a year fraction is fixed
    with pytest.raises(ValueError, match="P2"):
        b.tau_at(T_FRI, tau_source="expiry_at")
    with pytest.raises(ValueError, match="P1"):
        b.tau_at(T_FRI, tau_source="option.expiry")
    b2 = _book(expiry=[0.5, 0.5, np.nan], expiry_at=[EXP_6M, EXP_6M, None])
    t_exp, s_exp = b2.tau_at(T_FRI, tau_source="option.expiry")
    assert list(s_exp) == ["option.expiry", "option.expiry", ""]
    late = np.datetime64("2027-06-01T00:00:00", "us")
    t_late, _ = b2.tau_at(late, tau_source="expiry_at")             # expired: negative tau
    assert_close(t_late[0], year_fraction(late, EXP_6M, allow_negative=True), rtol=1e-15)
    assert t_late[0] < 0.0
    with pytest.raises(ValueError, match="tau_source"):
        b.tau_at(T_FRI, tau_source="roll")
    with pytest.raises(ValueError, match="time of day"):
        b.tau_at("2026-11-20")


# ============================================================================ group_codes

def test_group_codes_empty_keys_single_key_and_labels():
    b = _book(underlying_id=["B", "A", "B"], fund_id=["F2", "F1", "F1"])
    codes, labels = b.group_codes(())
    assert codes.dtype == np.int64 and list(codes) == [0, 0, 0] and labels.shape == (1, 0)
    codes, labels = b.group_codes(("underlying_id",))
    assert list(codes) == [1, 0, 1] and labels.dtype == object
    assert labels[:, 0].tolist() == ["A", "B"] and isinstance(labels[0, 0], str)
    codes, labels = b.group_codes(("fund_id", "underlying_id"))
    got = {tuple(labels[c]): i for i, c in enumerate(codes)}
    assert sorted(got) == [("F1", "A"), ("F1", "B"), ("F2", "B")]
    with pytest.raises(ValueError, match="unknown"):
        b.group_codes(("desk",))


def test_group_codes_datetime_key_with_nat_bucket():
    b = _book(expiry=[np.nan, 0.25, np.nan], expiry_at=[EXP_6M, None, None])
    codes, labels = b.group_codes(("underlying_id", "expiry_at"))
    assert labels.shape == (2, 2)
    assert codes[1] == codes[2]                                       # NaT rows share a bucket
    nat_label = labels[codes[2], 1]
    assert isinstance(nat_label, np.datetime64) and np.isnat(nat_label)
    assert labels[codes[0], 1] == EXP_6M


def test_group_codes_4_keys_1e5_rows_match_a_tuple_dict_without_overflow():
    rng = np.random.default_rng(7)
    n = 100_000
    k1 = np.array([f"f{i}" for i in rng.integers(0, n, n)])
    k2 = np.array([f"u{i}" for i in rng.integers(0, n, n)])
    k3 = np.array([f"s{i}" for i in rng.integers(0, n, n)])
    pid = np.array([f"p{i}" for i in range(n)])
    b = Book.from_arrays(position_id=pid, instrument_id=pid, underlying_id=k2, fund_id=k1,
                         structure_id=k3, quantity=1.0, as_of=T_FRI, kind="equity", style="")
    keys = ("fund_id", "underlying_id", "structure_id", "position_id")
    codes, labels = b.group_codes(keys)
    ref: dict[tuple, int] = {}
    for t in zip(k1.tolist(), k2.tolist(), k3.tolist(), pid.tolist()):
        ref.setdefault(t, len(ref))
    assert labels.shape == (len(ref), 4)
    assert codes.min() == 0 and codes.max() == len(ref) - 1
    # the same partition: label of each row's code equals the row's own key tuple
    rows = np.stack([k1, k2, k3, pid], axis=1)
    assert np.array_equal(labels[codes].astype(str), rows)
    # and a 3-key level (many collisions possible) matches the dict partition
    codes3, labels3 = b.group_codes(keys[:3])
    ref3: dict[tuple, list] = {}
    for i, t in enumerate(zip(k1.tolist(), k2.tolist(), k3.tolist())):
        ref3.setdefault(t, []).append(i)
    assert labels3.shape[0] == len(ref3)
    for members in list(ref3.values())[:2000]:
        assert len(set(codes3[members].tolist())) == 1


def test_equality_repr_and_pickle():
    import pickle

    b = _book()
    assert b == _book() and b != _book(quantity=[1.0, 2.0, 3.0])
    assert "n=3" in repr(b) and len(repr(b)) < 300
    c = pickle.loads(pickle.dumps(b))
    assert c == b and not c.strike.flags.writeable
    with pytest.raises(TypeError):
        hash(b)


def test_as_of_accepts_datetime_and_per_row_arrays():
    t = dt.datetime(2026, 11, 20, 21, tzinfo=dt.timezone.utc)
    b = _book(as_of=[t, T_FRI, np.datetime64("2026-11-20T21:00:00", "us")])
    assert np.all(b.as_of == np.datetime64("2026-11-20T21:00:00", "us"))


# ============================================================================ shared fixtures

def test_p3_books_fixtures_are_consistent():
    """The shared fixtures of tests/_p3_books.py (contract §12.1) against the oracle."""
    from math import fsum

    from dlab.tests import _p3_books as bk
    from dlab.tests import _p3_oracle as orc

    a = bk.book_a()
    assert list(a.position_id) == ["P1", "P2", "P3"] and list(a.kind) == ["option"] * 2 + [
        "equity"]
    assert_close(a.units, [1000.0, -500.0, 300.0], rtol=1e-15)
    fri, mon = bk.book_a_snapshots()
    assert_close(fri.dt_to(mon), 3.0 / 365.0, rtol=1e-15)
    tau_mon, _ = bk.book_a(bk.T_MON).tau_at(bk.T_MON)
    assert_close(tau_mon[:2], 0.5 - 3.0 / 365.0, rtol=1e-14)
    assert_close(mon.mark_of("A-C-100"),
                 orc.price(102.0, 100.0, 0.5 - 3.0 / 365.0, 0.0505, 0.205, 0.02, "call"),
                 rtol=1e-14)
    b = bk.fund_b()
    assert b.n == 4 and set(b.underlying_id.tolist()) == {"A", "B"}
    assert_close(bk.snapshot_fund_b().mark_of("B-C-420"), 13.759577826622973, rtol=1e-12)
    # four-leg structure: leg dV (N applied), book value and net delta of contract §7
    thu, fri4 = bk.four_leg_snapshots()
    assert_close(thu.dt_to(fri4), 1.0 / 365.0, rtol=1e-15)
    fl = bk.four_leg_book()
    tau0, _ = fl.tau_at(bk.T_THU)
    tau1, _ = fl.tau_at(bk.T_FRI)
    assert_close(tau0[:4], 1.0, rtol=1e-15)
    assert_close(tau1[:4], 1 - 1 / 365, rtol=1e-14)
    opt = fl.is_option
    m0, m1 = thu.mark_of(fl.instrument_id[opt]), fri4.mark_of(fl.instrument_id[opt])
    dv = fl.units[opt] * (m1 - m0)
    assert_close(dv, [20.152, -14.106, 6.007, -2.085], atol=5e-4)
    assert_close(fsum(dv), 9.968, atol=5e-4)
    assert_close(fsum(fl.units[opt] * m0), 150.31, atol=5e-3)
    d0 = orc.delta(100.0, fl.strike[opt], 1.0, 0.04, 0.18, 0.013, fl.right[opt])
    assert_close(fsum(fl.units[opt] * d0), 37.706, atol=5e-4)
    E = bk.four_leg_near_zero_shares()
    assert_close(E, -33.228, atol=5e-4)
    nz = bk.four_leg_near_zero_book()
    net = fsum(dv) + nz.units[~nz.is_option][0] * (100.3 - 100.0)
    assert abs(net) <= 1e-12 * fsum(abs(nz.units[opt] * m0))
    assert list(fl.structure_id) == ["4LEG"] * 5
    # Hull, infographic, specs
    h = bk.hull_snapshot()
    assert_close(h.mark_of("H-C"), orc.price(49.0, 50.0, 20 / 52, 0.05, 0.2, 0.0, "call"),
                 rtol=1e-15)
    ib, g, spot = bk.infographic_book()
    assert ib.n == 1 and g.delta.shape == (1,) and spot == 100.0 and ib.multiplier[0] == 1.0
    assert bk.heston_spec().vol_basis == "model:heston:sqrt_v0"
    assert bk.merton_spec().vol_state == 0.2
    # events case: trades reconcile n0 -> n1 and lie in (t0, t1]
    ev = bk.events_case()
    n0 = dict(zip(ev.book0.position_id.tolist(), ev.book0.quantity.tolist()))
    n1 = dict(zip(ev.book1.position_id.tolist(), ev.book1.quantity.tolist()))
    flow: dict[str, float] = {}
    for t in ev.trades:
        flow[t.position_id] = flow.get(t.position_id, 0.0) + t.quantity
        assert ev.snap0.as_of < t.time <= ev.snap1.as_of
    for pid in set(n0) | set(n1):
        if pid == "EV-EXP":                                 # expires at t1, no closing trade
            assert pid not in flow and pid not in n1
            continue
        assert_close(flow.get(pid, 0.0), n1.get(pid, 0.0) - n0.get(pid, 0.0), atol=1e-15,
                     label=pid)
    links = {t.position_id: t.link_id for t in ev.trades}
    assert links["EV-ROLL-OLD"] == links["EV-ROLL-NEW"] == "ROLL-1"
    exp_row = list(ev.book0.position_id).index("EV-EXP")
    assert ev.book0.expiry_at[exp_row] == ev.snap1.as_of
    assert_close(ev.snap1.mark_of("E-C-98-EXP"), 3.0, rtol=1e-15)    # payoff at t1, S1 = 101
