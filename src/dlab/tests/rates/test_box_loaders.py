"""File-based box quote fixtures and the record loader (Phase 7 contract §8.2 "loaders"; HP §8 Phase 3, HP.C14).

``fixtures/box_quotes_synthetic.json`` holds synthetic records (every source, tier, side and QC flag; firm,
last-sale, box-index and dealer-run quotes at three payoff settlements; one future-dated quote). The test
types the same set by hand, checks the loader field by field, and runs the waterfall on it against the
oracle's ``reference_waterfall`` and hand-computed rates.

Sources: contract §0.3 BX2, BX4, BX5, BX6, §8.1 ``box_quotes_from_records``, ``BOX_RECORD_FIELDS``, §8.2;
SPEC_heston_pq_box_rates §8 Phase 3 (file-based fixtures); catalog HP.C14.
"""
from __future__ import annotations

import json
import math
import pathlib

import numpy as np
import pytest

from dlab.rates import box_spreads as bx
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import rates as O

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "box_quotes_synthetic.json"
ASOF = np.datetime64("2026-11-20T21:00", "us")
P = np.datetime64("2026-11-23T21:00", "us")
S1 = np.datetime64("2026-12-18T14:30", "us")
S2 = np.datetime64("2027-03-19T14:30", "us")
S3 = np.datetime64("2027-06-18T14:30", "us")
T = lambda s: np.datetime64(s, "us")          # noqa: E731
QSB, COB, IDX, RUN, OC = "quoted_spread_book", "complex_order_book", "box_index", "dealer_run", "option_chain"
LC = "leg_combined"

# (k1, k2, side, price, source, firmness, timestamp, premium, payoff, assembly, style, flags)
HAND = [
    (4000, 5000, "bid", 996.50, QSB, "firm", T("2026-11-20T20:59"), P, S1, None, None, ()),
    (4000, 5000, "ask", 996.70, QSB, "firm", T("2026-11-20T20:58:30"), P, S1, None, None, ()),
    (4000, 5000, "bid", 996.55, COB, "firm", T("2026-11-20T20:59:30"), P, S1, None, None, ()),
    (4000, 5000, "mid", 996.60, COB, "firm", T("2026-11-20T20:59:30"), P, S1, None, None, ()),
    (4000, 5000, "bid", 996.90, QSB, "firm", T("2026-11-18T20:00"), T("2026-11-19T21:00"), S1, None, None, ()),
    (4500, 5500, "bid", 997.00, COB, "firm", T("2026-11-20T20:50"), P, S1, None, None, ()),
    (4500, 5500, "ask", 996.80, COB, "firm", T("2026-11-20T20:50"), P, S1, None, None, ()),
    (3000, 4000, "bid", 995.00, OC, "firm", T("2026-11-20T21:00"), P, S1, LC, None, ()),
    (3000, 4000, "ask", 997.00, OC, "firm", T("2026-11-20T21:00"), P, S1, LC, None, ()),
    (3000, 4000, "mid", math.nan, OC, "firm", T("2026-11-20T21:00"), P, S1, LC, None, ("missing_leg",)),
    (4000, 5000, "trade", 996.40, COB, "last_sale", T("2026-11-20T20:30"), P, S1, None, None, ()),
    (4000, 5000, "bid", 999.00, COB, "firm", T("2026-11-20T21:30"), P, S1, None, None, ()),       # future
    (4000, 5000, "bid", -1.0, QSB, "firm", T("2026-11-20T20:55"), P, S2, None, None, ()),
    (4000, 5000, "ask", 1020.0, COB, "firm", T("2026-11-20T20:55"), P, S2, None, None, ()),
    (4000, 5000, "trade", 985.00, COB, "last_sale", T("2026-11-20T20:30"), P, S2, None, None, ()),
    (4000, 5000, "trade", 984.90, QSB, "last_sale", T("2026-11-19T20:30"), T("2026-11-20T21:00"), S2, None, None, ()),
    (4000, 5000, "mid", 985.50, IDX, "indicative", T("2026-11-20T20:00"), P, S2, None, None, ()),
    (4000, 5000, "mid", 975.00, IDX, "indicative", T("2026-11-20T16:00"), P, S3, None, None, ()),
    (4000, 5000, "mid", 975.30, IDX, "indicative", T("2026-11-20T20:00"), P, S3, None, None, ()),
    (4000, 5000, "bid", 970.00, RUN, "indicative", T("2026-11-20T18:00"), P, S3, None, None, ()),
    (4000, 5000, "ask", 1000.0, RUN, "indicative", T("2026-11-20T18:00"), P, S3, None, None, ()),
    (4000, 5000, "mid", 975.00, RUN, "indicative", T("2026-11-20T18:00"), P, S3, None, "american",
     ("american_early_exercise",)),
]
ALLOW = bx.BoxConfig(allow_american=True)


def hand_quotes():
    out = []
    for k1, k2, side, p, src, firm, ts, prem, pay, asm, style, flags in HAND:
        out.append(bx.BoxQuote(k1=float(k1), k2=float(k2), side=side, package_price=p, source=src, firmness=firm,
                               timestamp=ts, premium_settlement=prem, payoff_settlement=pay,
                               assembly=asm or "native_package", style=style or "european", multiplier=100.0,
                               flags=flags))
    return out


def load():
    with FIXTURE.open(encoding="utf-8") as fh:
        return json.load(fh)


def to_records(quotes):
    """Test-local writer of the BOX_RECORD_FIELDS schema (NaN -> null, instants -> ISO text)."""
    iso = lambda t: str(np.datetime_as_string(t, unit="s")) + "Z"      # noqa: E731
    return [{"k1": q.k1, "k2": q.k2, "side": q.side,
             "package_price": None if math.isnan(q.package_price) else q.package_price, "source": q.source,
             "firmness": q.firmness, "timestamp": iso(q.timestamp), "premium_settlement": iso(q.premium_settlement),
             "payoff_settlement": iso(q.payoff_settlement), "assembly": q.assembly, "style": q.style,
             "multiplier": q.multiplier, "flags": list(q.flags)} for q in quotes]


def same(a: bx.BoxQuote, b: bx.BoxQuote) -> bool:
    for f in bx.BOX_RECORD_FIELDS + ("tau_source", "snapshot_tau"):
        x, y = getattr(a, f), getattr(b, f)
        if isinstance(x, float) and math.isnan(x):
            if not (isinstance(y, float) and math.isnan(y)):
                return False
        elif x != y:
            return False
    return True


def test_fixture_reproduces_the_hand_built_set_field_by_field():
    recs = load()
    assert all(set(r) == set(bx.BOX_RECORD_FIELDS) for r in recs)
    got = bx.box_quotes_from_records(recs)
    want = hand_quotes()
    assert len(got) == len(want) == 22
    for i, (g, w) in enumerate(zip(got, want)):
        assert same(g, w), i
        assert isinstance(g.package_price, float) and g.timestamp.dtype == np.dtype("datetime64[us]")


def test_fixture_covers_every_source_tier_side_and_flag():
    qs = bx.box_quotes_from_records(load())
    assert {q.source for q in qs} == set(bx.BOX_SOURCES)
    assert {q.side for q in qs} == set(bx.QUOTE_SIDES)
    assert {q.firmness for q in qs} == set(bx.FIRMNESS)
    assert {q.assembly for q in qs} == set(bx.ASSEMBLIES)
    assert len({q.payoff_settlement for q in qs}) == 3
    assert sum(q.timestamp > ASOF for q in qs) == 1
    pts = bx.box_rate_points(qs, asof=ASOF, config=ALLOW)
    assert {p.tier for p in pts} == {"firm", "last_sale", "box_index"}
    assert set().union(*(p.qc_flags for p in pts)) == set(bx.QC_FLAGS)
    tiers_present = set()
    for q in qs:
        tiers_present.add(q.source if q.source in (IDX, RUN) else q.firmness)
    assert tiers_present >= set(bx.TIERS)


def test_waterfall_on_the_fixture_matches_the_reference_and_hand_rates():
    qs = bx.box_quotes_from_records(load())
    with pytest.raises(ValueError, match="style"):
        bx.box_rate_points(qs, asof=ASOF)
    pts = bx.box_rate_points(qs, asof=ASOF, config=ALLOW)
    ref = O.reference_waterfall([O.quote(q.k1, q.k2, q.side, q.package_price, source=q.source,
                                         firmness=q.firmness, timestamp=q.timestamp,
                                         premium_settlement=q.premium_settlement,
                                         payoff_settlement=q.payoff_settlement, assembly=q.assembly,
                                         style=q.style, flags=q.flags) for q in qs], ASOF)
    assert ref["n_future_dated"] == 1
    for p in pts:
        r = ref["points"][p.payoff_settlement]
        assert p.tier == r["tier"] and p.diagnostics["n_future_dated"] == 1
        assert dict(p.diagnostics["flag_counts"]) == r["flag_counts"]
        for s in ("rate_bid", "rate_mid", "rate_ask"):
            if math.isnan(r[s]):
                assert math.isnan(getattr(p, s))
            else:
                assert_close(getattr(p, s), r[s], rtol=1e-12, label=s)
    p1, p2, p3 = pts
    # S1, firm: pairs 3000/4000 (wide) and 4000/5000 (best bid 996.55, best ask 996.70); 4500/5500 crossed
    t1 = O.tau_between(P, S1)
    rb = np.median([O.box_rate(995.00, 1000.0, t1), O.box_rate(996.55, 1000.0, t1)])
    ra = np.median([O.box_rate(997.00, 1000.0, t1), O.box_rate(996.70, 1000.0, t1)])
    rm = np.median([O.box_rate(996.00, 1000.0, t1), O.box_rate(0.5 * (996.55 + 996.70), 1000.0, t1)])
    assert_close((p1.rate_bid, p1.rate_ask, p1.rate_mid), (rb, ra, rm), rtol=1e-12)
    assert p1.qc_flags == ("crossed", "wide", "stale", "missing_leg")
    assert p1.sources_used == (COB, OC, QSB) and p1.assembly == ("leg_combined", "native_package")
    # S2, last sale: two prints with their own premium settlements and half-life weights
    w = 2.0 ** (-np.array([1800.0, 88200.0]) / 1800.0)
    r14 = O.box_rate(985.00, 1000.0, O.tau_between(P, S2))
    r15 = O.box_rate(984.90, 1000.0, O.tau_between(T("2026-11-20T21:00"), S2))
    assert p2.tier == "last_sale"
    assert_close(p2.rate_mid, (w[0] * r14 + w[1] * r15) / w.sum(), rtol=1e-12)
    assert p2.premium_settlement == P and p2.diagnostics["premium_settlements"] == (T("2026-11-20T21:00"), P)
    assert p2.qc_flags == ("invalid_price", "nonpositive_rate", "below_r_min", "stale")
    # S3, box index: the latest level
    assert p3.tier == "box_index"
    assert_close(p3.rate_mid, O.box_rate(975.30, 1000.0, O.tau_between(P, S3)), rtol=1e-12)
    assert p3.qc_flags == ("nonpositive_rate", "american_early_exercise")


def test_records_round_trip_with_nan_as_null():
    qs = hand_quotes()
    text = json.dumps(to_records(qs))
    assert "NaN" not in text and "null" in text
    back = bx.box_quotes_from_records(json.loads(text))
    assert all(same(a, b) for a, b in zip(back, qs))
    assert math.isnan(back[9].package_price)


@pytest.mark.parametrize("edit, msg", [
    (lambda r: r.pop("side"), r"records\[3\].*'side'"),
    (lambda r: r.pop("flags"), r"records\[3\].*'flags'"),
    (lambda r: r.update(venue="CBOE"), r"records\[3\].*'venue'"),
    (lambda r: r.update(timestamp=1.7e9), r"records\[3\].*timestamp"),
    (lambda r: r.update(timestamp="2026-11-20"), r"records\[3\].*timestamp"),
    (lambda r: r.update(k1=None), r"records\[3\].*k1"),
    (lambda r: r.update(k1=6000.0), r"records\[3\].*k1"),
    (lambda r: r.update(flags="missing_leg"), r"records\[3\].*flags"),
    (lambda r: r.update(flags=["late"]), r"records\[3\].*flags"),
    (lambda r: r.update(package_price=None), r"records\[3\].*missing_leg"),
    (lambda r: r.update(source="exchange"), r"records\[3\].*source"),
])
def test_bad_records_raise_naming_the_index_and_field(edit, msg):
    recs = load()
    edit(recs[3])
    with pytest.raises(ValueError, match=msg):
        bx.box_quotes_from_records(recs)


def test_loader_refuses_non_record_input():
    for bad in (None, "x.json", {"k1": 1.0}):
        with pytest.raises(ValueError, match="records"):
            bx.box_quotes_from_records(bad)
    with pytest.raises(ValueError, match=r"records\[0\]"):
        bx.box_quotes_from_records([["k1", 1.0]])
