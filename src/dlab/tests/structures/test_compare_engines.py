"""``dlab.structures.sensitivity``: the engine comparison and the method check (contract §8).

Battery item owned here (contract §10):
* item 8  ``test_invariant_08_method_rows_within_5bp`` (invariant, tier T2): on the mock,
  ``compare_engines(terms, fixtures.mock_pricers())`` has rows bs_flat, crr801, lr801, fdm301,
  bs_skew, merton, heston; ``method_check(table).passed`` with dcap vs BS flat at the row's own
  sigma: CRR-801 -0.94 bp, LR-801 +0.0002 bp, FDM 301x200 +0.16 bp (each within 1e-4 bp of the
  oracle); max |dcap| 0.94 bp, a >= 4 bp margin to METHOD_CHECK_BP = 5 (single criterion,
  ERRATA DO-21). Model rows are reported, never asserted by the method check: skew 15.6756%,
  Merton 15.7565%, Heston 13.8086% (ERRATA DO-01).

Goldens: ``dlab.tests._p4_oracle`` (runtime ``oracle_solve_plug`` with its own BS, CRR, LR and
PDE; ``bs_iv`` of its own prices; the SMILES table). Inputs: ``dlab.tests._p4_structures``.
Wiring checks (a row equals the RollResult it carries) are labelled as such.

Sources: contract §8, §10 item 8, §0.3 S5, S8, §0.5 (EngineTable measures), §5.2 (smiles);
SPEC §4 T1, F6, §6.3, §9 item 8; catalog DO.C11; ERRATA DO-01, DO-02, DO-21, DO-26, GP-27.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from dlab.structures import _schema as SC
from dlab.structures import sensitivity as SE
from dlab.structures.marks import FlatVol
from dlab.structures.pricing import (
    BSMarksPricer,
    DeepLegCheck,
    HestonPricer,
    LatticePricer,
    SmileResult,
)
from dlab.tests import _p4_oracle as O
from dlab.tests import _p4_structures as P4
from dlab.tests._helpers import assert_close

S0, R, Q, T = O.MOCK["spot"], O.MOCK["r"], O.MOCK["q"], O.MOCK["T"]
M = O.MOCK["multiplier"]
SK = O.MOCK["skew"]
ME = dict(O.MOCK["merton"])
HES = dict(O.MOCK["heston"])
MKT = {"spot": S0, "r": R, "q": Q, "T": T}
KEYS = ("bs_flat", "crr801", "lr801", "fdm301", "bs_skew", "merton", "heston")
METHOD_ROWS = ("crr801", "lr801", "fdm301")
K_A, K_B = 1.00 * S0, 0.90 * S0

_CACHE: dict = {}


def mock_table():
    """compare_engines on the mock with the seven fixture pricers (computed once per module)."""
    if "table" not in _CACHE:
        _CACHE["table"] = SE.compare_engines(P4.ticket_a_mock(), P4.t1_pricers())
    return _CACHE["table"]


def rows_by_name(table):
    return {r.name: r for r in table.rows}


def oracle_fn(name: str):
    """Independent per-share price_fn(K, cp) of the oracle (T1 engines; S0, r, q, T of the mock)."""
    if name in ("bs_flat",):
        return lambda K, cp: O.bs(S0, K, T, R, Q, 0.16, cp)
    if name == "crr801":
        return lambda K, cp: O.crr(S0, K, T, R, Q, 0.16, 801, cp)
    if name == "lr801":
        return lambda K, cp: O.lr(S0, K, T, R, Q, 0.16, 801, cp)
    if name == "fdm301":
        return lambda K, cp: O.fdm(S0, K, T, R, Q, 0.16, cp, 301, 200)
    if name == "bs_skew":
        return lambda K, cp: O.bs(S0, K, T, R, Q, skew(K), cp)
    if name == "merton":
        sd = O.variance_matched_sigma(0.16, lam=ME["lam"], mu_j=ME["mu_j"], delta=ME["delta"])
        return lambda K, cp: O.merton_series(S0, K, T, R, Q, sd, ME["lam"], ME["mu_j"],
                                             ME["delta"], cp)
    if name == "heston":
        return lambda K, cp: O.heston_lewis(S0, K, T, R, Q, **HES, cp=cp)
    raise KeyError(name)


def skew(K):
    return O.skew(K, SK["atm"], SK["slope"], SK["floor"], O.MOCK_F0)


def ocap(name: str) -> float:
    key = ("cap", name)
    if key not in _CACHE:
        _CACHE[key] = O.oracle_solve_plug(oracle_fn(name), S0, M)["cap_vs_level"]
    return _CACHE[key]


class DelegatingPricer:
    """TEST-LOCAL PackagePricer wrapper: delegates to ``inner`` with an optional ``kind``
    override and a price-call counter (``calls``). Every protocol member is defined on the class
    (Python 3.12 checks runtime protocols with ``inspect.getattr_static``)."""

    def __init__(self, inner, *, kind=None, name=None):
        self._inner = inner
        self.kind = inner.kind if kind is None else kind
        self.name = inner.name if name is None else name
        self.calls = 0

    spot = property(lambda self: self._inner.spot)
    r = property(lambda self: self._inner.r)
    q = property(lambda self: self._inner.q)
    T = property(lambda self: self._inner.T)
    measure = property(lambda self: self._inner.measure)
    model_id = property(lambda self: self._inner.model_id)
    vega_kind = property(lambda self: self._inner.vega_kind)
    vol_basis = property(lambda self: self._inner.vol_basis)
    has_marks = property(lambda self: self._inner.has_marks)
    deep_leg_tol = property(lambda self: self._inner.deep_leg_tol)

    def price(self, K, right, *, role=None):
        self.calls += 1
        return self._inner.price(K, right, role=role)

    def leg_sigma(self, K, *, role=None):
        return self._inner.leg_sigma(K, role=role)

    def pricer_spec(self):
        return self._inner.pricer_spec()

    def with_market(self, **kw):
        return self._inner.with_market(**kw)


# --------------------------------------------------------------------------------------------- #
# item 8
# --------------------------------------------------------------------------------------------- #
@pytest.mark.invariant
def test_invariant_08_method_rows_within_5bp():
    """Method != model (SPEC §9 item 8 under DO-21's single criterion): CRR-801 -0.94 bp, LR-801
    +0.0002 bp, FDM 301x200 +0.16 bp vs a BS-flat solve at the row's own sigma (0.16), each
    within 1e-4 bp of the oracle; method_check passes with max |dcap| 0.94 bp (>= 4 bp margin)."""
    table = mock_table()
    rows = rows_by_name(table)
    assert tuple(r.name for r in table.rows) == KEYS
    mc = SE.method_check(table)
    assert mc.passed is True and mc.failures == ()
    assert tuple(n for n, _ in mc.rows) == METHOD_ROWS
    flat = ocap("bs_flat")
    expected_bp = {"crr801": -0.94, "lr801": +0.0002, "fdm301": +0.16}
    for name in METHOD_ROWS:
        o_bp = (ocap(name) - flat) / SC.BP
        assert_close(rows[name].dcap_bp_vs_bs_flat, o_bp, atol=1e-4, label=name)
        assert_close(dict(mc.rows)[name], o_bp, atol=1e-4, label=name)
        assert_close(round(o_bp, 4 if name == "lr801" else 2), expected_bp[name], atol=1e-12)
        assert_close(rows[name].cap_vs_level, ocap(name), atol=1e-8, label=name)
    assert_close(mc.max_abs_bp, abs(rows["crr801"].dcap_bp_vs_bs_flat), rtol=1e-15)
    assert f"{mc.max_abs_bp:.2f}" == "0.94"
    assert SC.METHOD_CHECK_BP - mc.max_abs_bp >= 4.0
    assert_close(mc.tol_bp, SC.METHOD_CHECK_BP, rtol=1e-15)
    # model rows: reported, never part of the method check (dcap vs BS flat is NaN)
    for name, four_dp in (("bs_skew", "15.6756"), ("merton", "15.7565"), ("heston", "13.8086")):
        r = rows[name]
        assert r.kind == "model" and math.isnan(r.dcap_bp_vs_bs_flat)
        assert_close(r.cap_vs_level, ocap(name), atol=1e-8, label=name)
        assert f"{100.0 * r.cap_vs_level:.4f}" == four_dp
    assert rows["bs_flat"].kind == "model" and math.isnan(rows["bs_flat"].dcap_bp_vs_bs_flat)
    # one internal BS-flat solve at sigma 0.16 serves the three method rows (cached per sigma)
    assert len(table.bs_flat_caps) == 1
    assert_close(list(table.bs_flat_caps), [0.16], rtol=1e-15)
    assert_close(table.bs_flat_caps[0.16], flat, atol=1e-8)
    assert table.diagnostics["method_check_rows"] == METHOD_ROWS


def test_method_check_single_criterion_synthetic_6bp():
    """A synthetic method-check row at 6 bp fails: there is no |dK| < 0.5 alternative criterion
    (6 bp of cap is |dK| = 0.447 < 0.5 at L 745.38, which the SPEC's "or" would have passed;
    ERRATA DO-21). 4.99 bp passes; NaN fails (NaN-safe)."""
    table = mock_table()

    def with_crr(dcap_bp):
        rows = tuple(dataclasses.replace(r, dcap_bp_vs_bs_flat=dcap_bp) if r.name == "crr801"
                     else r for r in table.rows)
        return SE.EngineTable(rows=rows, bs_flat_caps=table.bs_flat_caps)

    assert 6.0 * SC.BP * S0 < 0.5                               # |dK| of 6 bp of cap
    bad = SE.method_check(with_crr(6.0))
    assert bad.passed is False and bad.failures == ("crr801",)
    assert_close(bad.max_abs_bp, 6.0, rtol=1e-15)
    assert SE.method_check(with_crr(-4.99)).passed is True
    nan = SE.method_check(with_crr(math.nan))
    assert nan.passed is False and nan.failures == ("crr801",) and math.isnan(nan.max_abs_bp)
    assert SE.method_check(table, tol_bp=0.5).failures == ("crr801",)


def test_method_check_validation_and_type():
    table = mock_table()
    with pytest.raises(ValueError, match="tol_bp"):
        SE.method_check(table, tol_bp=0.0)
    with pytest.raises(ValueError, match="tol_bp"):
        SE.method_check(table, tol_bp=math.inf)
    with pytest.raises(ValueError, match="EngineTable"):
        SE.method_check(list(table.rows))
    models = SE.EngineTable(rows=tuple(r for r in table.rows if r.kind == "model"),
                            bs_flat_caps={})
    with pytest.raises(ValueError, match="method-check"):
        SE.method_check(models)
    mc = SE.method_check(table)
    assert isinstance(mc, SE.MethodCheck) and mc.measure == "Q"
    assert mc.__dataclass_params__.frozen and not mc.__dataclass_params__.eq
    for name in ("passed", "tol_bp", "max_abs_bp", "rows", "failures"):
        assert name in mc.units, name
    assert "basis points" in mc.units["tol_bp"]


# --------------------------------------------------------------------------------------------- #
# identity, baseline, market checks
# --------------------------------------------------------------------------------------------- #
def test_compare_engines_rows_keyed_by_mapping_key():
    """Row identity is the mapping key (contract §8): two pricers both named "bs_marks" give rows
    "a" and "b"; a list raises; a baseline that is not a key raises naming the keys; format_t1
    shows the keys."""
    terms = P4.ticket_a_mock()
    p1 = BSMarksPricer(**MKT, marks=FlatVol(0.16))
    p2 = BSMarksPricer(**MKT, marks=P4.t1_pricers()["bs_skew"].marks)
    assert p1.name == p2.name == "bs_marks"
    table = SE.compare_engines(terms, {"a": p1, "b": p2})
    assert tuple(r.name for r in table.rows) == ("a", "b")
    assert tuple(r.pricer_name for r in table.rows) == ("bs_marks", "bs_marks")
    assert dict(table.measures) == {"a": ("Q",), "b": ("Q",), "bs_flat_caps": ("Q",)}
    with pytest.raises(ValueError, match="mapping"):
        SE.compare_engines(terms, [p1, p2])
    with pytest.raises(ValueError, match="'a'.*'b'"):
        SE.compare_engines(terms, {"a": p1, "b": p2}, baseline="zz")
    with pytest.raises(ValueError, match="at least one"):
        SE.compare_engines(terms, {})
    with pytest.raises(ValueError, match="key"):
        SE.compare_engines(terms, {1: p1})
    with pytest.raises(ValueError, match="'b'"):
        SE.compare_engines(terms, {"a": p1, "b": "not a pricer"})
    with pytest.raises(ValueError, match="reserved"):
        SE.compare_engines(terms, {"bs_flat_caps": p1})
    with pytest.raises(ValueError, match="on_deep_leg"):
        SE.compare_engines(terms, {"a": p1}, on_deep_leg="ignore")
    from dlab.viz.structures import format_t1

    text = format_t1(table)
    assert "\na " in text and "\nb " in text


def test_compare_engines_baseline():
    """dcap_bp_vs_baseline = (cap - cap_baseline) / BP on the primary basis (cap vs L); 0 on the
    baseline row; NaN without a baseline. BS flat vs skew: (16.218186 - 15.675644)% = +54.25 bp."""
    pr = P4.t1_pricers()
    two = {"bs_flat": pr["bs_flat"], "bs_skew": pr["bs_skew"]}
    t = SE.compare_engines(P4.ticket_a_mock(), two, baseline="bs_skew")
    rows = rows_by_name(t)
    assert_close(rows["bs_skew"].dcap_bp_vs_baseline, 0.0, atol=1e-15)
    o_bp = (ocap("bs_flat") - ocap("bs_skew")) / SC.BP
    assert_close(rows["bs_flat"].dcap_bp_vs_baseline, o_bp, atol=1e-4)
    assert f"{rows['bs_flat'].dcap_bp_vs_baseline:.2f}" == "54.25"
    assert t.diagnostics["baseline"] == "bs_skew"
    t0 = SE.compare_engines(P4.ticket_a_mock(), two)
    assert all(math.isnan(r.dcap_bp_vs_baseline) for r in t0.rows)
    assert t0.diagnostics["baseline"] is None
    assert t0.bs_flat_caps == {}                                # no method-check rows


def test_compare_engines_bp_on_the_strike_level_basis():
    """D6: bp differences use cap_vs_level (K/L - 1). On Ticket-B terms (L 739.17 != ref 734.53;
    T 367/365, budget m ref, pricing spot 734.53) the skew and flat-16% rows differ by
    (K_skew - K_flat) / L / BP, not / ref; both rows are pinned vs the oracle (1e-8)."""
    p_skew = P4.ticket_b_d6_pricer(734.53)
    p_flat = BSMarksPricer(spot=p_skew.spot, r=p_skew.r, q=p_skew.q, T=p_skew.T,
                           marks=FlatVol(0.16), name="flat")
    t = SE.compare_engines(P4.ticket_b_terms(), {"skew": p_skew, "flat": p_flat},
                           baseline="skew", smile_strikes=(K_B, K_A))
    rows = rows_by_name(t)
    TB = O.TICKET_B
    L, ref, Tb = TB["strike_setting_level"], TB["reference"], TB["T_dates"]
    F = O.forward(734.53, R, Q, Tb)

    def solve(sig_fn):
        return O.oracle_solve_plug(lambda K, cp: O.bs(734.53, K, Tb, R, Q, sig_fn(K), cp), ref,
                                   TB["multiplier"], level=L)

    o_skew = solve(lambda K: O.skew(K, SK["atm"], SK["slope"], SK["floor"], F))
    o_flat = solve(lambda K: 0.16)
    assert_close(o_skew["cap_vs_level"], O.D6[(734.53, "m*ref")]["cap_vs_level"], rtol=1e-12)
    for name, o in (("skew", o_skew), ("flat", o_flat)):
        assert_close(rows[name].cap_vs_level, o["cap_vs_level"], atol=1e-8, label=name)
        assert_close(rows[name].cap_vs_reference, o["cap_vs_reference"], atol=1e-8, label=name)
    bp = rows["flat"].dcap_bp_vs_baseline
    assert_close(bp, (o_flat["plug"] - o_skew["plug"]) / L / SC.BP, atol=1e-4)
    # the reference basis would differ by 0.26 bp (41.17 bp x (L/ref - 1)), >> the 1e-4 tolerance
    assert abs(bp - (o_flat["plug"] - o_skew["plug"]) / ref / SC.BP) > 0.2


def test_compare_engines_shared_market_and_clock():
    pr = P4.t1_pricers()
    terms = P4.ticket_a_mock()
    for field, value in (("spot", 740.0), ("r", 0.05), ("q", 0.0), ("T", 1.5)):
        other = pr["bs_skew"].with_market(**{field: value})
        with pytest.raises(ValueError, match=f"{field} of 'other'"):
            SE.compare_engines(terms, {"bs_flat": pr["bs_flat"], "other": other})
    # all pricers agree, but not with the terms' clock (T 364/365 by dates)
    with pytest.raises(SC.ClockError) as ei:
        SE.compare_engines(P4.ticket_a_dates(), {"bs_flat": pr["bs_flat"]})
    assert ei.value.kind == "mismatch"
    with pytest.raises(ValueError, match="terms"):
        SE.compare_engines(P4.ticket_b(), {"bs_flat": pr["bs_flat"]})
    with pytest.raises(ValueError, match="bracket"):
        SE.compare_engines(terms, {"bs_flat": pr["bs_flat"]}, bracket=(1.00, 3.0))
    with pytest.raises(ValueError, match="smile_strikes"):
        SE.compare_engines(terms, {"bs_flat": pr["bs_flat"]}, smile_strikes=(700.0, -1.0))


def test_compare_engines_deep_leg_check_runs_first():
    """S5 before any solve: with the Heston negligibility pricer (kappa 1, theta .04, xi 1,
    rho -.9, v0 .04; true deep put 1.4712e-5 > 1e-6) second in the mapping, the first pricer is
    priced only once (its own deep-leg check) before DeepLegError (kind "negligibility") is
    raised. With on_deep_leg="flag" the table builds and the row records the failed check."""
    pr = P4.t1_pricers()
    first = DelegatingPricer(pr["bs_flat"])
    bad = HestonPricer(**MKT, kappa=1.0, theta=0.04, xi=1.0, rho=-0.9, v0=0.04, name="fat_tail")
    with pytest.raises(SC.DeepLegError) as ei:
        SE.compare_engines(P4.ticket_a_mock(), {"first": first, "fat": bad})
    assert ei.value.kind == "negligibility" and ei.value.pricer == "fat"
    assert first.calls == 1
    assert_close(ei.value.check["residual"],
                 O.heston_lewis(S0, 0.01 * S0, T, R, Q, 1.0, 0.04, 1.0, -0.9, 0.04)
                 - O.forward_intrinsic(S0, 0.01 * S0, T, R, Q), atol=1e-10)
    t = SE.compare_engines(P4.ticket_a_mock(), {"bs_flat": pr["bs_flat"], "fat": bad},
                           on_deep_leg="flag")
    row = rows_by_name(t)["fat"]
    assert row.deep_leg.ok is False and row.deep_leg.kind == "negligibility"
    assert row.roll.deep_leg_ok is False
    assert t.diagnostics["deep_leg_ok"] == {"bs_flat": True, "fat": False}
    assert math.isfinite(row.cap_vs_level)                      # reported, never pinned


def test_compare_engines_method_row_needs_flat_sigma():
    """A method-check row is compared with BS flat at its own sigma, so its sigma must be one
    number across the structure strikes; a strike-dependent "method-check" pricer raises."""
    pr = P4.t1_pricers()
    fake = DelegatingPricer(pr["bs_skew"], kind="method-check", name="skew_as_method")
    with pytest.raises(ValueError, match="flat"):
        SE.compare_engines(P4.ticket_a_mock(), {"fake": fake})


def test_bs_flat_cache_per_sigma():
    """Method rows at sigma 0.16 and 0.20 get one internal BS-flat solve each (cached per sigma),
    pinned vs the oracle; the lattice rows lie within 5 bp of their own BS flat."""
    terms = P4.ticket_a_mock()
    lat = {"crr16": LatticePricer(**MKT, sigma=0.16, steps=801, name="crr16"),
           "lr16": LatticePricer(**MKT, sigma=0.16, steps=801, method="lr", name="lr16"),
           "crr20": LatticePricer(**MKT, sigma=0.20, steps=801, name="crr20")}
    t = SE.compare_engines(terms, lat, smile_strikes=(K_B, K_A))
    assert len(t.bs_flat_caps) == 2
    assert_close(sorted(t.bs_flat_caps), [0.16, 0.20], rtol=1e-15)
    for s, c in t.bs_flat_caps.items():
        o = O.oracle_solve_plug(lambda K, cp, s=s: O.bs(S0, K, T, R, Q, s, cp), S0, M)
        assert_close(c, o["cap_vs_level"], atol=1e-8, label=f"sigma {s}")
    rows = rows_by_name(t)
    assert_close(rows["crr20"].dcap_bp_vs_bs_flat,
                 (rows["crr20"].cap_vs_level - t.bs_flat_caps[0.20]) / SC.BP, rtol=1e-12)
    assert SE.method_check(t).passed
    assert rows["crr20"].smile.strikes.shape == (2,)


# --------------------------------------------------------------------------------------------- #
# smiles, structure IVs and labels
# --------------------------------------------------------------------------------------------- #
def test_compare_engines_smiles_and_structure_ivs():
    """Each row carries implied_smile at SMILE_RATIOS x ref (F6; 1e-8 vs the oracle SMILES table
    at 0.70 / 1.00 / 1.30) and the blotter IVs at K_a, K_b and K_plug (vs the oracle bs_iv of the
    oracle's own leg prices; put IVs at K_a, K_b, the call IV at the plug; 1e-8)."""
    rows = rows_by_name(mock_table())
    ratios = np.asarray(SC.SMILE_RATIOS)
    idx = {0.7: 0, 1.0: 30, 1.3: 60}
    series = {"bs_flat": "flat", "bs_skew": "skew", "merton": "merton", "heston": "heston"}
    for name, key in series.items():
        sm = rows[name].smile
        assert isinstance(sm, SmileResult) and sm.measure == rows[name].measure
        assert_close(sm.strikes, ratios * S0, rtol=1e-15)
        for x, i in idx.items():
            assert sm.codes[i] == "ok"
            assert_close(sm.iv[i], O.SMILES[key][x], atol=1e-8, label=f"{name} {x}")
        fn = oracle_fn(name)
        siv = rows[name].structure_iv
        assert tuple(siv) == ("K_a", "K_b", "K_plug")
        K_plug = rows[name].plug
        for k, K, cp in (("K_a", K_A, -1), ("K_b", K_B, -1), ("K_plug", K_plug, 1)):
            o = O.bs_iv(fn(K, cp), S0, K, T, R, Q, cp)
            assert_close(siv[k], o, atol=1e-8, label=f"{name} {k}")
    assert_close(rows["bs_skew"].structure_iv["K_a"], O.SKEW_ATM_PUT_IV, atol=1e-10)
    assert_close(rows["bs_skew"].structure_iv["K_b"], O.MOCK_MARKS[0.9], atol=1e-10)
    for name in METHOD_ROWS:                                    # flat-vol methods: IV ~ 0.16
        for v in rows[name].structure_iv.values():
            assert v is not None and abs(v - 0.16) < 2e-3


def test_compare_engines_labels_and_types():
    """Every row carries its own measure and vol basis; EngineTable.measures maps each row name
    to (row.measure,) (contract §0.5) plus the BS-flat field; the deep-leg check uses the S5
    reference of the row's vol basis; Greeks are not computed (never summed across rows, S8)."""
    table = mock_table()
    labels = {"bs_flat": ("Q", "bs_iv"), "crr801": ("Q", "bs_iv"), "lr801": ("Q", "bs_iv"),
              "fdm301": ("Q", "bs_iv"), "bs_skew": ("Q", "bs_iv"),
              "merton": ("Q-model:merton", "model:merton:sigma"),
              "heston": ("Q-model:heston", "model:heston:sqrt_v0")}
    for r in table.rows:
        assert (r.measure, r.vol_basis) == labels[r.name]
        assert table.measures[r.name] == (r.measure,)
        assert isinstance(r.deep_leg, DeepLegCheck) and r.deep_leg.ok
        assert r.deep_leg.reference == ("bs_closed_form" if r.vol_basis == "bs_iv"
                                        else "forward_intrinsic")
        assert r.roll.greeks is None and r.roll.dollar_greeks is None
        # wiring: the row reports its own roll
        assert_close((r.plug, r.cap_vs_level, r.cap_vs_reference),
                     (r.roll.plug_strike, r.roll.cap_vs_level, r.roll.cap_vs_reference),
                     rtol=1e-15)
        assert (r.kind, r.model_id, r.vega_kind) == (r.roll.pricer_kind, r.roll.model_id,
                                                     r.roll.vega_kind)
        for f in ("plug", "cap_vs_level", "cap_vs_reference", "dcap_bp_vs_bs_flat",
                  "dcap_bp_vs_baseline", "structure_iv", "deep_leg", "smile", "roll"):
            assert f in r.units, f
        assert type(r.plug) is float
        assert r.__dataclass_params__.frozen and not r.__dataclass_params__.eq
    assert rows_by_name(table)["heston"].vega_kind == "sqrt_v0"
    assert table.measures["bs_flat_caps"] == ("Q",)
    assert set(table.measures) == set(KEYS) | {"bs_flat_caps"}
    assert isinstance(table.rows, tuple)
    for f in ("rows", "bs_flat_caps", "measures"):
        assert f in table.units, f
    assert table.__dataclass_params__.frozen and not table.__dataclass_params__.eq
    with pytest.raises(TypeError):
        table.bs_flat_caps[0.2] = 0.1                           # type: ignore[index]
    with pytest.raises(ValueError, match="measures"):
        SE.EngineTable(rows=table.rows, bs_flat_caps=table.bs_flat_caps,
                       measures={"bs_flat": ("Q-model:heston",)})
    with pytest.raises(ValueError, match="unique"):
        SE.EngineTable(rows=table.rows + table.rows[:1], bs_flat_caps=table.bs_flat_caps)
    with pytest.raises(ValueError, match="measure"):
        dataclasses.replace(table.rows[0], measure="Q-model:heston")
