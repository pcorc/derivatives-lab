"""Tests for ``dlab.attribution.result``: AttributionConfig, AttributionResult (long format), Pivot.

Phase 3 interface contract §9.1 (schema, config resolution, row measures, primary method) and the
§9.7 acceptance items owned by result.py:
- Config: every invalid combination raises; ``AttributionConfig(method="shapley")`` is valid
  (cross_check "auto" -> ()); the result echoes method, level, greek_eval, vol_move,
  actual_source, step_order, factors, model_ids, measures, day_count "ACT/365F" and tau_source;
  ``columns()`` expands them per row and round-trips.
- Additivity: fund totals - Σ rows within 1e-12·Σ|rows| for every component (math.fsum
  reference); pivot round trip (every pivoted cell maps back to its row).
- Labels: every row has a valid measure; P never appears; cash rows are "traded"; under
  ``actual_source="marks"`` actual and event rows are "traded".

Golden values are contract literals, hand-built dyadic rows (exact in binary floating point) or
in-test ``math.fsum`` references; nothing is taken from the module under test.

Sources: Phase 3 interface contract §0.2 (L1, L9, L10), §0.4, §9.1, §9.2, §9.7; SPEC_GREEK_PNL_
ATTRIBUTION §5.2 (AttributionInput / AttributionResult long format), §7.2 #3, #7, §8 Phase 3
("fund-level totals equal sum of position rows for every component"); catalog GP.C07, GP.C17;
ERRATA GP-03 (carry is an info row), GP-04 (avg exclusive with every level), GP-27 (labels).
"""
from __future__ import annotations

import ast
import copy
import dataclasses
import math
import pathlib
import pickle

import numpy as np
import pytest

from dlab.attribution import _schema
from dlab.attribution import result as R
from dlab.attribution.result import AttributionConfig, AttributionResult, Pivot
from dlab.tests._helpers import assert_close

# --------------------------------------------------------------------------------------------- #
# contract literals (copied from the contract text, never from the module under test)
# --------------------------------------------------------------------------------------------- #
CONTRACT_FACTORS = ("t", "S", "sigma", "r", "q")
CONTRACT_CONFIG_FIELDS = (
    ("method", "taylor"), ("level", "auto"), ("greek_eval", "auto"), ("vol_move", "sticky_strike"),
    ("actual_source", "model"), ("step_order", CONTRACT_FACTORS), ("factors", CONTRACT_FACTORS),
    ("split_spot", False), ("iv", "snapshot"), ("tau_source", "expiry_at"), ("cross_check", "auto"),
    ("gamma_theta", False), ("short_dated_tau", None),
)
CONTRACT_RESULT_FIELDS = (
    "position_id", "instrument_id", "underlying_id", "fund_id", "structure_id",
    "method", "role", "component", "measure", "model_id", "link_id",
    "value", "flags", "period_start", "period_end", "dt", "day_count", "tau_source",
    "point_in_time", "config", "truncation", "units", "diagnostics",
)
CONTRACT_PIVOT_FIELDS = ("index_keys", "index_labels", "columns", "values")
#: rows + per-row expansions (contract §9.1 ``columns()`` comment)
COLUMN_KEYS = (
    "position_id", "instrument_id", "underlying_id", "fund_id", "structure_id",
    "method", "role", "component", "measure", "model_id", "link_id", "value", "flags",
    "period_start", "period_end", "level", "greek_eval", "vol_move", "actual_source", "day_count",
    "tau_source",
)
STR_FIELDS = COLUMN_KEYS[:11]
ROLE_OF = {  # contract §9.1 COMPONENTS, inverted
    **{c: "explain" for c in ("delta", "gamma", "vega", "theta", "rho", "epsilon", "vanna", "volga",
                              "charm", "veta", "theta_tt", "time", "spot", "vol", "rate", "div",
                              "other", "spot_delta", "spot_gamma_higher")},
    "residual": "residual", "actual": "actual",
    **{c: "info" for c in ("delta_convexity", "gamma_theta_net", "carry", "mark_model_gap",
                           "model_revaluation")},
    **{c: "event" for c in ("new_trade", "closed_trade", "intraperiod_trading", "fees", "expiry")},
    "financing": "cash", "dividend": "cash",
}
TAYLOR_B = ("delta", "gamma", "vega", "theta", "rho", "epsilon", "vanna", "volga", "charm")
SHAPLEY5 = ("time", "spot", "vol", "rate", "div")

T0 = np.datetime64("2026-11-19T21:00:00", "us")    # Thu 21:00Z (contract §9.7 e2e dates)
T1 = np.datetime64("2026-11-20T21:00:00", "us")    # Fri 21:00Z
DT = 1.0 / 365.0                                   # ACT/365F, one calendar day
TRUNC_B = ("O(‖(ΔS,Δσ)‖³) along (S,σ) with Δt=Δr=Δq=0; second order otherwise (omits veta·ΔσΔt, "
           "½Θ_tt·Δt², rate and dividend cross terms)")
TRUNC_AVG = "trapezoid rule on ∫∇V·dx: O(‖Δx‖³) on joint moves of (S, σ, t, r, q)"
UNITS = {"value": "currency for the whole position (N applied)", "dt": "years (ACT/365F)"}
_AUTO = object()

FROZEN = _schema.flags_of("model_state_frozen")
FROM_MARK = _schema.flags_of("iv_from_mark")


# --------------------------------------------------------------------------------------------- #
# fixture builders
# --------------------------------------------------------------------------------------------- #
def _row(pid, comp, value, *, method="taylor", iid=None, uid="SPY", fid="F1", sid="S1", measure="Q",
         model_id="black_scholes", link="", flags=0):
    return dict(position_id=pid, instrument_id=iid or f"I-{pid}", underlying_id=uid, fund_id=fid,
                structure_id=sid, method=method, role=ROLE_OF[comp], component=comp, measure=measure,
                model_id=model_id, link_id=link, value=value, flags=int(flags))


def _block(pid, method, comps, values, actual, **kw):
    """explain rows + residual (= actual - fsum(explain)) + actual for one held position."""
    rows = [_row(pid, c, v, method=method, **kw) for c, v in zip(comps, values)]
    rows.append(_row(pid, "residual", actual - math.fsum(values), method=method, **kw))
    rows.append(_row(pid, "actual", actual, method=method, **kw))
    return rows


def book_rows():
    """A small attributed book (dyadic values, exact in binary):
    P1 BS call (F1/S1, Q), P2 Heston put (F1/S1, Q-model:heston, model_state_frozen),
    E1 equity (F2/<unstructured>, traded); Taylor B primary + Shapley cross-check; a linked roll
    (P3 closed -> P4 new) with fees; financing per fund; a dividend on E1; one info row."""
    p1 = dict(flags=FROM_MARK)
    p2 = dict(measure="Q-model:heston", model_id="heston", flags=FROZEN)
    eq = dict(uid="QQQ", fid="F2", sid="<unstructured>", measure="traded", model_id="equity")
    rows = []
    rows += _block("P1", "taylor", TAYLOR_B,
                   (1.25, 0.5, -0.75, -0.375, 0.0625, -0.03125, 0.015625, 0.0078125, -0.00390625),
                   0.875, **p1)
    rows += _block("P2", "taylor", TAYLOR_B,
                   (-0.5, 0.125, 0.0, -0.25, -0.0625, 0.0, 0.0, 0.0, 0.015625), -0.625, **p2)
    rows += _block("E1", "taylor", TAYLOR_B, (3.0,) + (0.0,) * 8, 3.0, **eq)
    rows += _block("P1", "shapley", SHAPLEY5, (-0.375, 1.84375, -0.6875, 0.0625, 0.03125), 0.875, **p1)
    rows += _block("P2", "shapley", SHAPLEY5, (-0.25, -0.4375, 0.0, -0.0625, 0.125), -0.625, **p2)
    rows += _block("E1", "shapley", SHAPLEY5, (0.0, 3.0, 0.0, 0.0, 0.0), 3.0, **eq)
    rows += [
        _row("P3", "closed_trade", 0.5, link="L1"),
        _row("P4", "new_trade", -0.25, link="L1"),
        _row("P4", "fees", -0.125),
        _row("<cash>", "financing", 0.015625, iid="<cash>", uid="<cash>", sid="<unstructured>",
             measure="traded", model_id="cash"),
        _row("<cash>", "financing", 0.0078125, iid="<cash>", uid="<cash>", fid="F2",
             sid="<unstructured>", measure="traded", model_id="cash"),
        _row("E1", "dividend", 0.25, **{**eq, "measure": "traded"}),
        _row("P1", "mark_model_gap", 0.001, **p1),
    ]
    return rows


def _build(rows, *, config=None, period_start=T0, period_end=T1, dt=DT, day_count="ACT/365F",
           tau_source=None, point_in_time=None, truncation=_AUTO, units=None, diagnostics=None,
           **overrides):
    cfg = AttributionConfig() if config is None else config
    cols = {k: [r[k] for r in rows] for k in COLUMN_KEYS[:13]}
    cols.update(overrides)
    if truncation is _AUTO:
        truncation = (TRUNC_AVG if cfg.greek_eval == "avg" else TRUNC_B) if cfg.method == "taylor" else None
    return AttributionResult(
        **cols, period_start=period_start, period_end=period_end, dt=dt, day_count=day_count,
        tau_source=cfg.tau_source if tau_source is None else tau_source,
        point_in_time=(cfg.greek_eval != "avg") if point_in_time is None else point_in_time,
        config=cfg, truncation=truncation, units=UNITS if units is None else units,
        diagnostics={"seed": 0} if diagnostics is None else diagnostics)


@pytest.fixture
def res() -> AttributionResult:
    return _build(book_rows())


def _random_rows(n_pos=300, n_funds=3, seed=7):
    """Many positions over several funds / structures with values spanning 7 decades."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_pos):
        kw = dict(fid=f"F{i % n_funds}", sid=f"S{i % 11}", uid=f"U{i % 5}")
        vals = tuple(float(v) for v in rng.normal(size=len(TAYLOR_B)) * 10.0 ** rng.integers(-3, 4))
        rows += _block(f"P{i:04d}", "taylor", TAYLOR_B, vals, float(rng.normal() * 100.0), **kw)
        vals = tuple(float(v) for v in rng.normal(size=len(SHAPLEY5)) * 10.0 ** rng.integers(-3, 4))
        rows += _block(f"P{i:04d}", "shapley", SHAPLEY5, vals, float(rng.normal() * 100.0), **kw)
        if i % 7 == 0:
            rows.append(_row(f"P{i:04d}", "closed_trade", float(rng.normal() * 50.0), **kw))
    for f in range(n_funds):
        rows.append(_row("<cash>", "financing", float(rng.normal()), iid="<cash>", uid="<cash>",
                         fid=f"F{f}", sid="<unstructured>", measure="traded", model_id="cash"))
    return rows


# --------------------------------------------------------------------------------------------- #
# AttributionConfig
# --------------------------------------------------------------------------------------------- #
def test_config_contract_fields_and_defaults():
    flds = dataclasses.fields(AttributionConfig)
    assert tuple(f.name for f in flds) == tuple(n for n, _ in CONTRACT_CONFIG_FIELDS)
    for f, (_, default) in zip(flds, CONTRACT_CONFIG_FIELDS):
        assert f.default == default, f.name
    assert dataclasses.is_dataclass(AttributionConfig)
    with pytest.raises(dataclasses.FrozenInstanceError):
        AttributionConfig().method = "full"  # type: ignore[misc]


def test_config_default_resolution():
    c = AttributionConfig()
    assert (c.method, c.level, c.greek_eval) == ("taylor", "B", "t0")
    assert c.cross_check == ("shapley",)
    assert c.methods == ("taylor", "shapley")
    assert (c.vol_move, c.actual_source, c.iv, c.tau_source) == ("sticky_strike", "model", "snapshot",
                                                                 "expiry_at")
    assert c.step_order == CONTRACT_FACTORS and c.factors == CONTRACT_FACTORS
    assert c.split_spot is False and c.gamma_theta is False and c.short_dated_tau is None
    # resolved values are stored: equal to the explicit spelling, and hashable
    assert c == AttributionConfig(level="B", greek_eval="t0", cross_check=("shapley",))
    assert hash(c) == hash(AttributionConfig(level="B", greek_eval="t0", cross_check=("shapley",)))


@pytest.mark.parametrize("level, greek_eval, expected", [
    ("auto", "auto", ("B", "t0")),
    ("A", "auto", ("A", "t0")),
    ("B", "auto", ("B", "t0")),
    ("B+", "auto", ("B+", "t0")),
    ("auto", "t0", ("B", "t0")),
    ("A", "t0", ("A", "t0")),
    ("B+", "t0", ("B+", "t0")),
    (None, "auto", (None, "avg")),
    (None, "avg", (None, "avg")),
    ("auto", "avg", (None, "avg")),
])
def test_config_taylor_resolution(level, greek_eval, expected):
    c = AttributionConfig(level=level, greek_eval=greek_eval)
    assert (c.level, c.greek_eval) == expected


@pytest.mark.parametrize("level, greek_eval, match", [
    ("B", "avg", "GP-04"),           # avg is exclusive with every level
    ("A", "avg", "GP-04"),
    ("B+", "avg", "GP-04"),
    (None, "t0", "level"),
    ("auto", None, "greek_eval"),
    ("B", None, "greek_eval"),
    (None, None, "greek_eval"),
    ("C", "auto", "level"),
    ("b", "auto", "level"),
    (2, "auto", "level"),
    ("auto", "t1", "greek_eval"),
    ("auto", "AVG", "greek_eval"),
])
def test_config_taylor_invalid_combinations_raise(level, greek_eval, match):
    with pytest.raises(ValueError, match=match):
        AttributionConfig(level=level, greek_eval=greek_eval)


@pytest.mark.parametrize("method", ["stepwise", "shapley", "full"])
def test_config_non_taylor_methods(method):
    c = AttributionConfig(method=method)
    assert c.level is None and c.greek_eval is None  # stored as None
    assert c.cross_check == ()                       # "auto" -> () for non-taylor methods
    assert c.methods == (method,)
    assert AttributionConfig(method=method, level=None, greek_eval=None) == c
    for kw in ({"level": "B"}, {"level": "A"}, {"greek_eval": "t0"}, {"greek_eval": "avg"}):
        with pytest.raises(ValueError, match="taylor"):
            AttributionConfig(method=method, **kw)


def test_config_shapley_is_valid_by_default():
    # contract §9.7: AttributionConfig(method="shapley") is valid (cross_check "auto" -> ())
    c = AttributionConfig(method="shapley")
    assert c.cross_check == () and c.methods == ("shapley",)


@pytest.mark.parametrize("method", ["Taylor", "monte_carlo", "", None, 1, ("taylor",)])
def test_config_invalid_method(method):
    with pytest.raises(ValueError, match="method"):
        AttributionConfig(method=method)


@pytest.mark.parametrize("vol_move", ["sticky_delta", "surface_consistent", "sticky-strike", None, 0])
def test_config_vol_move_only_sticky_strike(vol_move):
    with pytest.raises(ValueError, match="P7"):
        AttributionConfig(vol_move=vol_move)


@pytest.mark.parametrize("field, good, bad", [
    ("actual_source", ("model", "marks"), ("mark", "Model", None, "traded")),
    ("iv", ("snapshot", "self_consistent"), ("self-consistent", "marks", None)),
    ("tau_source", ("expiry_at", "roll"), ("auto", "option.expiry", None)),
])
def test_config_choice_fields(field, good, bad):
    for v in good:
        assert getattr(AttributionConfig(**{field: v}), field) == v
    for v in bad:
        with pytest.raises(ValueError, match=field):
            AttributionConfig(**{field: v})


@pytest.mark.parametrize("field", ["step_order", "factors"])
def test_config_factor_tuples(field):
    c = AttributionConfig(method="stepwise" if field == "step_order" else "shapley",
                          **{field: ["S", "t", "sigma"]})
    assert getattr(c, field) == ("S", "t", "sigma")          # list -> tuple, order kept
    assert isinstance(getattr(c, field), tuple)
    assert getattr(AttributionConfig(**{field: ("q", "r", "sigma", "S", "t")}), field) == \
        ("q", "r", "sigma", "S", "t")
    for bad, match in ((("t", "t"), "unique"), (("t", "vol"), "FACTORS"), ("tS", "tuple"), ((), "at least"),
                       (("t", None), "FACTORS"), (None, field), (("T",), "FACTORS")):
        with pytest.raises(ValueError, match=match):
            AttributionConfig(**{field: bad})


def test_config_split_spot_requires_stepwise_with_a_spot_step():
    assert AttributionConfig(method="stepwise", split_spot=True).split_spot is True
    # stepwise as a cross-check of taylor also runs the split
    c = AttributionConfig(cross_check=("stepwise",), split_spot=True)
    assert c.methods == ("taylor", "stepwise") and c.split_spot is True
    with pytest.raises(ValueError, match="stepwise"):
        AttributionConfig(split_spot=True)                    # taylor + shapley: no step-wise block
    with pytest.raises(ValueError, match="stepwise"):
        AttributionConfig(method="shapley", split_spot=True)
    with pytest.raises(ValueError, match="'S'"):
        AttributionConfig(method="stepwise", split_spot=True, step_order=("t", "sigma", "r", "q"))
    for bad in (1, "yes", None, np.float64(1.0)):
        with pytest.raises(ValueError, match="split_spot"):
            AttributionConfig(method="stepwise", split_spot=bad)
    assert AttributionConfig(method="stepwise", split_spot=np.bool_(True)).split_spot is True


def test_config_cross_check():
    assert AttributionConfig(cross_check=()).methods == ("taylor",)
    assert AttributionConfig(cross_check=["full", "stepwise"]).cross_check == ("full", "stepwise")
    assert AttributionConfig(method="full", cross_check=("shapley", "stepwise")).methods == \
        ("full", "shapley", "stepwise")
    bad = [
        (dict(method="shapley", cross_check=("shapley",)), "excludes"),   # must exclude `method`
        (dict(cross_check=("taylor",)), "stepwise"),                       # taylor is never a cross-check
        (dict(cross_check=("shapley", "shapley")), "unique"),
        (dict(cross_check=("monte_carlo",)), "stepwise"),
        (dict(cross_check="shapley"), "tuple"),                            # a bare str other than "auto"
        (dict(cross_check=None), "cross_check"),
        (dict(cross_check=(1,)), "stepwise"),
    ]
    for kw, match in bad:
        with pytest.raises(ValueError, match=match):
            AttributionConfig(**kw)


def test_config_gamma_theta_flag():
    assert AttributionConfig(gamma_theta=True).gamma_theta is True
    for bad in (1, "true", None):
        with pytest.raises(ValueError, match="gamma_theta"):
            AttributionConfig(gamma_theta=bad)


def test_config_short_dated_threshold():
    one_hour = 1.0 / 8760.0   # in-test literal: 1 / (365 * 24)
    c = AttributionConfig()
    assert_close(c.short_dated_threshold(1.0 / 365.0), 2.0 / 365.0, rtol=1e-15)   # 2·Δt dominates
    assert_close(c.short_dated_threshold(3.0 / 365.0), 6.0 / 365.0, rtol=1e-15)   # Fri -> Mon
    assert_close(c.short_dated_threshold(1e-5), one_hour, rtol=1e-15)             # 1 hour floor
    assert_close(AttributionConfig(short_dated_tau=0.01).short_dated_threshold(1.0 / 365.0), 0.01,
                 rtol=1e-15)
    assert AttributionConfig(short_dated_tau=0).short_dated_tau == 0.0             # 0 disables the flag
    assert isinstance(AttributionConfig(short_dated_tau=1).short_dated_tau, float)
    for bad in (-1e-3, float("nan"), float("inf"), "0.01", True):
        with pytest.raises(ValueError, match="short_dated_tau"):
            AttributionConfig(short_dated_tau=bad)
    for bad_dt in (0.0, -1.0, float("nan"), float("inf"), "1"):
        with pytest.raises(ValueError, match="dt"):
            c.short_dated_threshold(bad_dt)


def test_config_pickles():
    c = AttributionConfig(method="stepwise", split_spot=True, step_order=("S", "t"))
    assert pickle.loads(pickle.dumps(c)) == c


# --------------------------------------------------------------------------------------------- #
# AttributionResult: schema, normalization, validation
# --------------------------------------------------------------------------------------------- #
def test_result_contract_fields():
    assert tuple(f.name for f in dataclasses.fields(AttributionResult)) == CONTRACT_RESULT_FIELDS
    assert tuple(f.name for f in dataclasses.fields(Pivot))[:4] == CONTRACT_PIVOT_FIELDS


def test_result_normalizes_and_freezes(res):
    n = len(book_rows())
    assert res.n_rows == n
    for name in STR_FIELDS:
        a = getattr(res, name)
        assert isinstance(a, np.ndarray) and a.dtype.kind == "U" and a.shape == (n,), name
        assert not a.flags.writeable, name
    assert res.value.dtype == np.float64 and res.value.shape == (n,) and not res.value.flags.writeable
    assert res.flags.dtype == np.uint32 and res.flags.shape == (n,) and not res.flags.flags.writeable
    assert isinstance(res.period_start, np.datetime64) and res.period_start.dtype == np.dtype("<M8[us]")
    assert res.period_end == T1 and res.period_start == T0
    assert isinstance(res.dt, float) and isinstance(res.point_in_time, bool)
    with pytest.raises(ValueError):
        res.value[0] = 1.0
    with pytest.raises(TypeError):
        res.units["value"] = "x"  # type: ignore[index]
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.dt = 2.0  # type: ignore[misc]


def test_result_copies_inputs():
    rows = book_rows()
    vals = np.array([r["value"] for r in rows])
    pid = np.array([r["position_id"] for r in rows])
    out = _build(rows, value=vals, position_id=pid)
    vals[0] = 99.0
    pid[0] = "ZZ"
    assert vals.flags.writeable and pid.flags.writeable          # caller arrays untouched
    assert_close(out.value[0], rows[0]["value"], rtol=1e-15)
    assert out.position_id[0] == rows[0]["position_id"]


def test_result_empty_is_valid():
    out = _build([])
    assert out.n_rows == 0 and out.value.shape == (0,) and out.flags.dtype == np.uint32
    p = out.pivot()
    assert p.values.shape == (0, 0) and p.columns == ()
    assert out.totals().values.shape == (0, 0)


def test_result_shape_validation():
    rows = book_rows()
    with pytest.raises(ValueError, match="length"):
        _build(rows, value=[r["value"] for r in rows][:-1])
    with pytest.raises(ValueError, match="1-D"):
        _build(rows, value=np.array([r["value"] for r in rows]).reshape(1, -1))
    with pytest.raises(ValueError, match="position_id"):
        _build(rows, position_id="P1")                       # a scalar str is not a column
    with pytest.raises(ValueError, match="position_id"):
        _build(rows, position_id=np.array([[r["position_id"]] for r in rows]))


def test_result_string_column_validation():
    rows = book_rows()
    pids = [r["position_id"] for r in rows]
    for bad in ([None] + pids[1:], [1] + pids[1:], [b"P1"] + pids[1:],
                np.array([None] + pids[1:], dtype=object)):
        with pytest.raises(ValueError, match="position_id"):
            _build(rows, position_id=bad)
    with pytest.raises(ValueError, match="position_id"):
        _build(rows, position_id=np.arange(len(rows)))       # numbers are not ids
    obj = np.array(pids, dtype=object)                       # an object array of str is accepted
    assert _build(rows, position_id=obj).position_id.dtype.kind == "U"
    for field in ("position_id", "instrument_id", "underlying_id", "fund_id", "structure_id",
                  "model_id"):
        col = [r[field] for r in rows]
        col[3] = ""
        with pytest.raises(ValueError, match=field):
            _build(rows, **{field: col})


def test_result_role_component_vocabulary():
    rows = book_rows()
    bad_role = [dict(r) for r in rows]
    bad_role[0]["role"] = "explained"
    with pytest.raises(ValueError, match="role"):
        _build(bad_role)
    wrong_pair = [dict(r) for r in rows]
    wrong_pair[0]["component"] = "residual"                   # role explain, component of role residual
    with pytest.raises(ValueError, match="component"):
        _build(wrong_pair)
    unknown = [dict(r) for r in rows]
    unknown[0]["component"] = "speed"
    with pytest.raises(ValueError, match="component"):
        _build(unknown)


def test_result_method_rules():
    rows = book_rows()
    unknown = [dict(r) for r in rows]
    unknown[0]["method"] = "monte_carlo"
    with pytest.raises(ValueError, match="method"):
        _build(unknown)
    # stepwise rows in a taylor + shapley result: a method that was not run
    with pytest.raises(ValueError, match="not run"):
        _build(rows + _block("P1", "stepwise", SHAPLEY5, (0.0,) * 5, 0.875))
    # cross-check blocks carry explain + residual + actual only; events / cash / info carry config.method
    for comp in ("closed_trade", "financing", "mark_model_gap"):
        extra = _row("P1", comp, 1.0, method="shapley",
                     **({"iid": "<cash>", "uid": "<cash>", "measure": "traded", "model_id": "cash"}
                        if comp == "financing" else {}))
        if comp == "financing":
            extra["position_id"] = "<cash>"
        with pytest.raises(ValueError, match="cross-check"):
            _build(rows + [extra])
    # Taylor components on revaluation rows and vice versa
    with pytest.raises(ValueError, match="revaluation"):
        _build(rows + [_row("P9", "delta", 1.0, method="shapley")])
    with pytest.raises(ValueError, match="Taylor"):
        _build(rows + [_row("P9", "spot", 1.0, method="taylor")])
    # split-spot components only on step-wise rows of a split_spot config
    cfg = AttributionConfig(method="stepwise", split_spot=True)
    split = _block("P1", "stepwise", ("time", "spot_delta", "spot_gamma_higher", "vol", "rate", "div"),
                   (0.0, 0.5, 0.25, 0.0, 0.0, 0.0), 0.75)
    assert _build(split, config=cfg).n_rows == len(split)
    with pytest.raises(ValueError, match="split"):
        _build(split, config=AttributionConfig(method="stepwise"))


def test_result_measure_labels():
    rows = book_rows()
    for bad in ("q", "Q-model:", "Q-model: heston", "", "risk-neutral"):
        mod = [dict(r) for r in rows]
        mod[0]["measure"] = bad
        with pytest.raises(ValueError, match="measure"):
            _build(mod)
    for p_label in ("P", "P-forecast:garch"):                 # P never appears in attribution rows
        mod = [dict(r) for r in rows]
        mod[0]["measure"] = p_label
        with pytest.raises(ValueError, match="never"):
            _build(mod)
    cash_q = [dict(r) for r in rows]
    i = next(k for k, r in enumerate(cash_q) if r["component"] == "dividend")
    cash_q[i]["measure"] = "Q"
    with pytest.raises(ValueError, match="traded"):
        _build(cash_q)
    # marks actual: actual and event rows are "traded"
    marks = AttributionConfig(actual_source="marks")
    with pytest.raises(ValueError, match="traded"):
        _build(rows, config=marks)                            # model-labelled actual rows
    fixed = [dict(r, measure="traded") if r["role"] in ("actual", "event") else dict(r) for r in rows]
    assert _build(fixed, config=marks).config.actual_source == "marks"
    ev_q = [dict(r) for r in fixed]
    i = next(k for k, r in enumerate(ev_q) if r["component"] == "fees")
    ev_q[i]["measure"] = "Q"
    with pytest.raises(ValueError, match="traded"):
        _build(ev_q, config=marks)


def test_result_link_id_only_on_event_rows():
    rows = book_rows()
    rows[0]["link_id"] = "L9"
    with pytest.raises(ValueError, match="link_id"):
        _build(rows)


def test_result_financing_rows_use_the_cash_ids():
    rows = book_rows()
    i = next(k for k, r in enumerate(rows) if r["component"] == "financing")
    rows[i]["position_id"] = "F1"
    with pytest.raises(ValueError, match="<cash>"):
        _build(rows)


def test_result_value_validation():
    rows = book_rows()
    vals = [r["value"] for r in rows]
    for bad in (float("inf"), -float("inf")):
        v = list(vals)
        v[2] = bad
        with pytest.raises(ValueError, match="inf"):
            _build(rows, value=v)
    v = list(vals)
    v[2] = float("nan")                                       # NaN = missing: kept, never filled
    out = _build(rows, value=v)
    assert np.isnan(out.value[2]) and np.isfinite(np.delete(out.value, 2)).all()
    with pytest.raises(ValueError, match="value"):
        _build(rows, value=["1.0"] * len(rows))
    with pytest.raises(ValueError, match="value"):
        _build(rows, value=[None] * len(rows))


def test_result_flags_validation():
    rows = book_rows()
    n = len(rows)
    for bad, match in ((np.zeros(n, dtype=float), "integer"), (np.full(n, -1), "negative"),
                       (np.full(n, 1 << 17), "outside"), (np.full(n, 1 << 33, dtype=np.int64), "32"),
                       (np.zeros(n, dtype=bool), "integer"), ("0" * n, "flags")):
        with pytest.raises(ValueError, match=match):
            _build(rows, flags=bad)
    out = _build(rows, flags=[int(_schema.flags_of("iv_failed", "marks_fallback"))] * n)
    assert out.flags.dtype == np.uint32
    assert out.has_flag("iv_failed").all() and out.has_flag("marks_fallback").all()


def test_result_period_and_dt():
    rows = book_rows()
    fri, mon = np.datetime64("2026-11-20T21:00:00", "us"), np.datetime64("2026-11-23T21:00:00", "us")
    out = _build(rows, period_start=fri, period_end=mon, dt=3.0 / 365.0)
    assert_close(out.dt, 3.0 / 365.0, rtol=1e-15)
    iso = _build(rows, period_start="2026-11-19T21:00:00Z", period_end="2026-11-20T21:00:00Z")
    assert iso.period_start == T0 and iso.period_end == T1     # ISO strings via core.daycount
    with pytest.raises(ValueError, match="after"):
        _build(rows, period_start=T1, period_end=T0)
    with pytest.raises(ValueError, match="after"):
        _build(rows, period_start=T0, period_end=T0, dt=1e-9)
    with pytest.raises(ValueError, match="NaT"):
        _build(rows, period_start=np.datetime64("NaT", "us"))
    with pytest.raises(ValueError, match="period_start"):
        _build(rows, period_start=np.array([T0, T0]))
    with pytest.raises(ValueError, match="year_fraction"):
        _build(rows, dt=1.0 / 252.0)                           # inconsistent with ACT/365F (L1)
    for bad in (0.0, -DT, float("nan"), "0.0027", True):
        with pytest.raises(ValueError, match="dt"):
            _build(rows, dt=bad)


def test_result_day_count_tau_source_point_in_time_truncation():
    rows = book_rows()
    with pytest.raises(ValueError, match="ACT/365F"):
        _build(rows, day_count="ACT/360")
    with pytest.raises(ValueError, match="tau_source"):
        _build(rows, tau_source="roll")                         # must equal config.tau_source
    assert _build(rows, config=AttributionConfig(tau_source="roll")).tau_source == "roll"
    with pytest.raises(ValueError, match="point_in_time"):
        _build(rows, point_in_time=False)                       # t0 Greeks are point-in-time
    with pytest.raises(ValueError, match="point_in_time"):
        _build(rows, point_in_time=1)
    avg = AttributionConfig(level=None)                         # taylor avg mode uses t1 Greeks
    assert _build(rows, config=avg).point_in_time is False
    with pytest.raises(ValueError, match="point_in_time"):
        _build(rows, config=avg, point_in_time=True)
    with pytest.raises(ValueError, match="truncation"):
        _build(rows, truncation=None)                           # taylor needs its truncation label
    with pytest.raises(ValueError, match="truncation"):
        _build(rows, truncation="")
    shap = [dict(r) for r in rows if r["method"] == "shapley" or r["role"] in ("event", "cash", "info")]
    shap = [dict(r, method="shapley") for r in shap]
    cfg = AttributionConfig(method="shapley")
    assert _build(shap, config=cfg).truncation is None
    with pytest.raises(ValueError, match="truncation"):
        _build(shap, config=cfg, truncation=TRUNC_B)


def test_result_units_config_and_diagnostics():
    rows = book_rows()
    for bad in ({"dt": "years"}, {"value": "currency"}, {"value": 1, "dt": "years"}, ["value", "dt"]):
        with pytest.raises(ValueError, match="units"):
            _build(rows, units=bad)
    assert set(R.RESULT_UNITS) >= {"value", "dt", "flags", "period_start", "period_end"}
    assert _build(rows, units=R.RESULT_UNITS).units["value"] == R.RESULT_UNITS["value"]
    with pytest.raises(ValueError, match="diagnostics"):
        _build(rows, diagnostics=[("seed", 0)])
    with pytest.raises(ValueError, match="config"):
        _build(rows, config={"method": "taylor"}, tau_source="expiry_at", point_in_time=True,  # type: ignore[arg-type]
               truncation=TRUNC_B)


def test_result_echoes_config(res):
    c = res.config
    assert res.primary_method == "taylor" and res.methods == ("taylor", "shapley")
    assert (res.level, res.greek_eval, res.vol_move, res.actual_source) == ("B", "t0", "sticky_strike",
                                                                             "model")
    assert res.step_order == CONTRACT_FACTORS and res.factors == CONTRACT_FACTORS
    assert res.day_count == "ACT/365F" and res.tau_source == "expiry_at" == c.tau_source
    assert res.model_ids == ("black_scholes", "cash", "equity", "heston")
    assert res.measures == ("Q", "Q-model:heston", "traded")
    assert res.point_in_time is True and res.truncation == TRUNC_B
    assert "rows=" in repr(res) and len(repr(res)) < 600


def test_result_pickles_and_copies(res):
    for clone in (pickle.loads(pickle.dumps(res)), copy.deepcopy(res)):
        assert clone.n_rows == res.n_rows and clone.config == res.config
        assert_close(clone.value, res.value, rtol=1e-15)
        assert all(np.array_equal(getattr(clone, f), getattr(res, f)) for f in STR_FIELDS)
        assert not clone.value.flags.writeable and not clone.position_id.flags.writeable
        assert dict(clone.units) == dict(res.units)
        with pytest.raises(TypeError):
            clone.units["value"] = "x"  # type: ignore[index]
        assert_close(clone.pivot().values[:, 0], res.pivot().values[:, 0], rtol=1e-15)


# --------------------------------------------------------------------------------------------- #
# flags, select, columns
# --------------------------------------------------------------------------------------------- #
def test_has_flag_and_flag_names(res):
    frozen = res.has_flag("model_state_frozen")
    assert frozen.dtype == bool and frozen.shape == (res.n_rows,)
    assert np.array_equal(frozen, res.position_id == "P2")
    assert np.array_equal(res.has_flag("iv_from_mark"), res.position_id == "P1")
    i = int(np.flatnonzero(res.position_id == "P2")[0])
    assert res.flag_names(i) == ("model_state_frozen",)
    assert res.flag_names(int(np.flatnonzero(res.position_id == "E1")[0])) == ()
    with pytest.raises(ValueError, match="flag"):
        res.has_flag("no_such_flag")
    with pytest.raises(IndexError):
        res.flag_names(res.n_rows)
    with pytest.raises(ValueError):
        res.flag_names(True)


def test_select(res):
    ex = res.select(role="explain")
    assert ex.n_rows == int(np.sum(res.role == "explain")) and set(ex.role) == {"explain"}
    assert ex.config == res.config and ex.period_end == res.period_end and ex.dt == res.dt
    one = res.select(method="shapley", position_id="P1")
    assert set(one.method) == {"shapley"} and set(one.position_id) == {"P1"}
    assert one.n_rows == len(SHAPLEY5) + 2
    both = res.select(role=("event", "cash"))
    assert set(both.role) == {"event", "cash"}
    assert res.select(component=["fees"]).n_rows == 1
    assert np.array_equal(res.select().value, res.value)
    none = res.select(position_id="nope")                       # ids are free text: empty, not an error
    assert none.n_rows == 0 and none.pivot().values.shape == (0, 0)
    assert np.array_equal(one.flags, res.flags[(res.method == "shapley") & (res.position_id == "P1")])
    assert not one.value.flags.writeable
    for kw, match in ((dict(value=1.0), "value"), (dict(flags=0), "flags"), (dict(colour="red"), "colour"),
                      (dict(role="explained"), "role"), (dict(component="speed"), "component"),
                      (dict(method="mc"), "method"), (dict(position_id=1), "position_id"),
                      (dict(position_id=("P1", None)), "position_id")):
        with pytest.raises(ValueError, match=match):
            res.select(**kw)


def test_columns_expansion(res):
    cols = res.columns()
    assert tuple(cols) == COLUMN_KEYS
    n = res.n_rows
    assert all(isinstance(v, np.ndarray) and v.shape == (n,) for v in cols.values())
    assert (cols["period_start"] == T0).all() and (cols["period_end"] == T1).all()
    assert cols["period_start"].dtype == np.dtype("<M8[us]")
    taylor = cols["method"] == "taylor"
    assert set(cols["level"][taylor]) == {"B"} and set(cols["level"][~taylor]) == {""}
    assert set(cols["greek_eval"][taylor]) == {"t0"} and set(cols["greek_eval"][~taylor]) == {""}
    for k, v in (("vol_move", "sticky_strike"), ("actual_source", "model"), ("day_count", "ACT/365F"),
                 ("tau_source", "expiry_at")):
        assert set(cols[k]) == {v}, k
    cols["value"][0] = 123.0                                     # copies: the result is untouched
    assert_close(res.value[0], book_rows()[0]["value"], rtol=1e-15)


def test_columns_round_trip(res):
    cols = res.columns()
    rebuilt = AttributionResult(
        **{k: cols[k] for k in COLUMN_KEYS[:13]}, period_start=cols["period_start"][0],
        period_end=cols["period_end"][0], dt=res.dt, day_count=str(cols["day_count"][0]),
        tau_source=str(cols["tau_source"][0]), point_in_time=res.point_in_time, config=res.config,
        truncation=res.truncation, units=res.units, diagnostics=res.diagnostics)
    assert_close(rebuilt.value, res.value, rtol=1e-15)
    assert np.array_equal(rebuilt.flags, res.flags)
    assert all(np.array_equal(getattr(rebuilt, f), getattr(res, f)) for f in STR_FIELDS)


# --------------------------------------------------------------------------------------------- #
# pivot and totals
# --------------------------------------------------------------------------------------------- #
def test_pivot_default_round_trip(res):
    p = res.pivot()
    assert isinstance(p, Pivot)
    assert p.index_keys == ("position_id",) and p.method == "taylor"
    assert p.roles == ("explain", "residual", "actual")
    assert p.columns == TAYLOR_B + ("residual", "actual")          # canonical order, present only
    assert p.index_labels.shape == (3, 1)
    assert [str(x) for x in p.index_labels[:, 0]] == ["E1", "P1", "P2"]
    assert p.values.shape == (3, len(p.columns)) and p.n_rows.shape == p.values.shape
    # every selected row maps to exactly one cell holding its value
    sel = (res.method == "taylor") & np.isin(res.role, ["explain", "residual", "actual"])
    assert int(p.n_rows.sum()) == int(sel.sum()) and (p.n_rows == 1).all()
    for i in np.flatnonzero(sel):
        g = int(np.flatnonzero(p.index_labels[:, 0] == res.position_id[i])[0])
        c = p.columns.index(str(res.component[i]))
        assert_close(p.values[g, c], res.value[i], rtol=1e-15, atol=1e-300)
    # Σ explain + residual = actual per position (dyadic rows: exact)
    expl = p.values[:, :len(TAYLOR_B)].sum(axis=1)
    assert_close(expl + p.column("residual"), p.column("actual"), rtol=1e-15)
    assert p.measures == ("Q", "Q-model:heston", "traded")
    assert "values" in p.units and "n_rows" in p.units
    assert_close(p.row(("P2",))["actual"], -0.625, rtol=1e-15)
    assert_close(p.row("P2")["charm"], 0.015625, rtol=1e-15)       # a bare str for a 1-key index
    assert tuple(p.row(("P2",))) == p.columns
    with pytest.raises(KeyError):
        p.row(("P9",))
    with pytest.raises(KeyError):
        p.column("spot")


def test_pivot_absent_cells_are_nan_with_zero_count(res):
    p = res.pivot(roles=("explain", "event"))
    # events belong to P3 / P4, which have no explain rows: absent cells are NaN with n_rows 0
    assert p.columns == TAYLOR_B + ("new_trade", "closed_trade", "fees")
    g = {str(x): i for i, x in enumerate(p.index_labels[:, 0])}
    assert np.isnan(p.values[g["P3"], 0]) and p.n_rows[g["P3"], 0] == 0
    assert_close(p.values[g["P3"], p.columns.index("closed_trade")], 0.5, rtol=1e-15)
    assert np.isnan(p.values[g["P1"], p.columns.index("fees")])
    assert np.array_equal(np.isnan(p.values), p.n_rows == 0)


def test_pivot_cross_check_block(res):
    p = res.pivot(method="shapley")
    assert p.method == "shapley" and p.columns == SHAPLEY5 + ("residual", "actual")
    assert_close(p.values[:, :5].sum(axis=1) + p.column("residual"), p.column("actual"), rtol=1e-15)
    with pytest.raises(ValueError, match="not run"):
        res.pivot(method="stepwise")
    with pytest.raises(ValueError, match="method"):
        res.pivot(method=("taylor", "shapley"))
    with pytest.raises(ValueError, match="method"):
        res.totals(method="bogus")


def test_pivot_argument_validation(res):
    for kw, match in ((dict(index="position_id"), "tuple"), (dict(index=("component",)), "column axis"),
                      (dict(index=("value",)), "groupable"), (dict(index=("flags",)), "groupable"),
                      (dict(index=("fund_id", "fund_id")), "duplicate"), (dict(index=("nope",)), "groupable"),
                      (dict(roles="explain"), "tuple"), (dict(roles=("explained",)), "role"),
                      (dict(roles=("explain", "explain")), "duplicate"), (dict(roles=()), "at least")):
        with pytest.raises(ValueError, match=match):
            res.pivot(**kw)
    with pytest.raises(ValueError, match="tuple"):
        res.totals(by="fund_id")


def test_pivot_multi_key_and_book_level(res):
    p = res.pivot(index=("fund_id", "structure_id"))
    assert p.index_keys == ("fund_id", "structure_id") and p.index_labels.shape == (2, 2)
    assert [tuple(map(str, r)) for r in p.index_labels] == [("F1", "S1"), ("F2", "<unstructured>")]
    assert (p.n_rows[0] == 2).all() and (p.n_rows[1] == 1).all()     # P1 + P2 summed; E1 alone
    book = res.pivot(index=())
    assert book.index_labels.shape == (1, 0) and book.values.shape == (1, len(TAYLOR_B) + 2)
    assert_close(book.values[0], p.values.sum(axis=0), rtol=1e-15, atol=1e-300)


def test_totals_by_fund_default_roles(res):
    t = res.totals()
    assert t.index_keys == ("fund_id",) and t.method == "taylor"
    assert t.roles == ("explain", "residual", "actual", "event", "cash")
    assert "mark_model_gap" not in t.columns                         # info rows are never summed
    assert t.columns == TAYLOR_B + ("residual", "actual", "new_trade", "closed_trade", "fees",
                                    "financing", "dividend")
    f = {str(x): i for i, x in enumerate(t.index_labels[:, 0])}
    assert_close(t.values[f["F1"], t.columns.index("financing")], 0.015625, rtol=1e-15)
    assert_close(t.values[f["F2"], t.columns.index("financing")], 0.0078125, rtol=1e-15)
    assert_close(t.values[f["F2"], t.columns.index("dividend")], 0.25, rtol=1e-15)
    assert_close(t.values[f["F1"], t.columns.index("actual")], 0.875 - 0.625, rtol=1e-15)
    assert t.measures == ("Q", "Q-model:heston", "traded")
    # totals never mix methods: a cross-check total holds that block's held rows only
    s = res.totals(method="shapley")
    assert s.columns == SHAPLEY5 + ("residual", "actual")
    assert_close(s.column("actual"), t.column("actual"), rtol=1e-15)
    with_info = res.totals(roles=("info",))
    assert with_info.columns == ("mark_model_gap",)


def test_totals_equal_fsum_of_rows_for_every_component():
    # contract §9.7 additivity: fund totals - Σ rows within 1e-12·Σ|rows| (fsum reference)
    rows = _random_rows()
    out = _build(rows)
    val = np.array([r["value"] for r in rows])
    for method in ("taylor", "shapley"):
        t = out.totals(method=method)
        for g, (fund,) in enumerate(t.index_labels):
            for c, comp in enumerate(t.columns):
                # event / cash rows carry config.method ("taylor"): the shapley total has none
                m = [r["fund_id"] == fund and r["component"] == comp and r["method"] == method
                     for r in rows]
                ref = math.fsum(val[m])
                scale = math.fsum(np.abs(val[m]))
                assert t.n_rows[g, c] == sum(m)
                assert abs(t.values[g, c] - ref) <= 1e-12 * scale, (fund, comp)
    # structure total = Σ of its positions' rows (pivot by position, then by structure)
    by_pos = out.pivot(index=("structure_id", "position_id"))
    by_struct = out.pivot(index=("structure_id",))
    for g, (sid,) in enumerate(by_struct.index_labels):
        legs = by_pos.values[by_pos.index_labels[:, 0] == sid]
        ref = np.array([math.fsum(legs[:, c]) for c in range(legs.shape[1])])
        assert_close(by_struct.values[g], ref, rtol=1e-12, atol=1e-12 * float(np.abs(legs).sum()))


def test_totals_accuracy_is_compensated():
    # one cell of 1 + 200000 x 1e-15: a naive sequential sum misses by 2.2e-11 > 1e-12·Σ|x|;
    # the totals must stay within the contract tolerance of the fsum reference.
    n_small = 200_000
    values = np.r_[1.0, np.full(n_small, 1e-15)]
    ref = math.fsum(values)
    scale = math.fsum(np.abs(values))
    naive = float(np.cumsum(values)[-1])                         # strictly sequential reference
    assert abs(naive - ref) > 1e-12 * scale                      # the test case is adversarial
    n = values.size
    pid = np.char.add("P", np.arange(n).astype(str))
    out = AttributionResult(
        position_id=pid, instrument_id=pid, underlying_id=np.full(n, "SPY"), fund_id=np.full(n, "F1"),
        structure_id=np.full(n, "S1"), method=np.full(n, "taylor"), role=np.full(n, "explain"),
        component=np.full(n, "delta"), measure=np.full(n, "Q"), model_id=np.full(n, "black_scholes"),
        link_id=np.full(n, ""), value=values, flags=np.zeros(n, dtype=np.uint32), period_start=T0,
        period_end=T1, dt=DT, day_count="ACT/365F", tau_source="expiry_at", point_in_time=True,
        config=AttributionConfig(), truncation=TRUNC_B, units=UNITS, diagnostics={})
    t = out.totals()
    assert t.n_rows[0, 0] == n
    assert abs(t.values[0, 0] - ref) <= 1e-12 * scale


def test_totals_propagate_nan_and_keep_other_groups_exact():
    rows = book_rows()
    i = next(k for k, r in enumerate(rows)
             if r["position_id"] == "P1" and r["component"] == "vega" and r["method"] == "taylor")
    rows[i]["value"] = float("nan")                              # e.g. an IV failure at t1
    t = _build(rows).totals()
    f = {str(x): k for k, x in enumerate(t.index_labels[:, 0])}
    v = t.columns.index("vega")
    assert np.isnan(t.values[f["F1"], v]) and t.n_rows[f["F1"], v] == 2   # missing, not absent
    assert_close(t.values[f["F2"], v], 0.0, atol=1e-300)               # equity-only fund exact
    assert_close(t.values[f["F1"], t.columns.index("delta")], 1.25 - 0.5, rtol=1e-15)


def test_grouping_paths_agree_with_a_dict_reference():
    # low-cardinality keys are factorized by equality masks, high-cardinality ones by np.unique; the
    # probe looks at the first 4096 rows only, so put one fund there and 20 more after it
    n = 9000
    rng = np.random.default_rng(11)
    fund = np.where(np.arange(n) < 5000, "F00", np.char.add("F", (1 + np.arange(n) % 20).astype(str)))
    und = np.array(["SPY", "QQQ", "IWM"])[rng.integers(0, 3, n)]
    pid = np.char.add("P", np.arange(n).astype(str))
    val = rng.normal(size=n) * 10.0 ** rng.integers(-2, 3, n)
    out = AttributionResult(
        position_id=pid, instrument_id=pid, underlying_id=und, fund_id=fund, structure_id=np.full(n, "S"),
        method=np.full(n, "taylor"), role=np.full(n, "explain"), component=np.full(n, "delta"),
        measure=np.full(n, "Q"), model_id=np.full(n, "black_scholes"), link_id=np.full(n, ""), value=val,
        flags=np.zeros(n, dtype=np.uint32), period_start=T0, period_end=T1, dt=DT, day_count="ACT/365F",
        tau_source="expiry_at", point_in_time=True, config=AttributionConfig(), truncation=TRUNC_B,
        units=UNITS, diagnostics={})
    for keys in (("fund_id",), ("underlying_id",), ("underlying_id", "fund_id"), ("fund_id", "underlying_id")):
        ref: dict[tuple, list] = {}
        for i in range(n):
            ref.setdefault(tuple(str(out.__getattribute__(k)[i]) for k in keys), []).append(val[i])
        t = out.totals(by=keys)
        got = [tuple(map(str, r)) for r in t.index_labels]
        assert got == sorted(ref), keys                          # lexicographic group order
        for g, lab in enumerate(got):
            assert t.n_rows[g, 0] == len(ref[lab])
            assert abs(t.values[g, 0] - math.fsum(ref[lab])) <= 1e-12 * math.fsum(np.abs(ref[lab]))


def test_pivot_direct_construction_validation():
    labels = np.array([["F1"], ["F2"]])
    ok = Pivot(("fund_id",), labels, ("delta", "actual"), np.array([[1.0, 2.0], [np.nan, 3.0]]),
               n_rows=np.array([[1, 1], [0, 1]]), method="taylor", roles=("explain", "actual"),
               measures=("Q",), units={"values": "currency"})
    assert ok.n_groups == 2 and not ok.values.flags.writeable
    with pytest.raises(TypeError):
        ok.units["values"] = "x"  # type: ignore[index]
    bad = [
        (dict(values=np.ones((2, 3))), "shape"),
        (dict(index_labels=np.array(["F1", "F2"])), "index_labels"),
        (dict(columns=("delta", "delta")), "unique"),
        (dict(n_rows=np.array([[1, 1], [0, 1]]), values=np.ones((2, 2))), "NaN"),
        (dict(n_rows=np.array([[1, -1], [0, 1]])), "n_rows"),
        (dict(measures=("P",)), "P"),
        (dict(measures=("risk-neutral",)), "measure"),
        (dict(method="mc"), "method"),
        (dict(roles=("explained",)), "role"),
        (dict(index_keys="fund_id"), "index_keys"),
        (dict(units={"values": 1}), "units"),
    ]
    base = dict(index_keys=("fund_id",), index_labels=labels, columns=("delta", "actual"),
                values=np.array([[1.0, 2.0], [np.nan, 3.0]]), n_rows=np.array([[1, 1], [0, 1]]))
    for kw, match in bad:
        with pytest.raises(ValueError, match=match):
            Pivot(**{**base, **kw})


def test_large_result_is_vectorized():
    # 2e5 rows: construction, totals and pivot run without per-row Python work in the hot paths
    n_pos = 20_000
    comps = TAYLOR_B + ("residual",)
    k = len(comps)
    n = n_pos * k
    rng = np.random.default_rng(3)
    pid = np.repeat(np.char.add("P", np.arange(n_pos).astype(str)), k)
    out = AttributionResult(
        position_id=pid, instrument_id=pid, underlying_id=np.repeat(np.char.add("U", (np.arange(n_pos) % 50)
                                                                               .astype(str)), k),
        fund_id=np.repeat(np.char.add("F", (np.arange(n_pos) % 4).astype(str)), k),
        structure_id=np.full(n, "<unstructured>"), method=np.full(n, "taylor"),
        role=np.tile(np.array(["explain"] * (k - 1) + ["residual"]), n_pos),
        component=np.tile(np.array(comps), n_pos), measure=np.full(n, "Q"),
        model_id=np.full(n, "black_scholes"), link_id=np.full(n, ""), value=rng.normal(size=n),
        flags=np.zeros(n, dtype=np.uint32), period_start=T0, period_end=T1, dt=DT, day_count="ACT/365F",
        tau_source="expiry_at", point_in_time=True, config=AttributionConfig(), truncation=TRUNC_B,
        units=UNITS, diagnostics={})
    t = out.totals()
    assert t.values.shape == (4, k) and int(t.n_rows.sum()) == n
    p = out.pivot()
    assert p.values.shape == (n_pos, k) and (p.n_rows == 1).all()


# --------------------------------------------------------------------------------------------- #
# module hygiene
# --------------------------------------------------------------------------------------------- #
def test_reexports_schema_names():
    for name in ("ROLES", "COMPONENTS", "COMPONENT_ROLE", "FLAGS", "FLAG_DTYPE", "FACTORS",
                 "FACTOR_COMPONENT", "TAYLOR_LEVELS", "GREEK_EVAL", "flag_bit", "flags_of",
                 "has_flag", "flag_names"):
        assert getattr(R, name) is getattr(_schema, name), name
        assert name in R.__all__, name
    for name in ("AttributionConfig", "AttributionResult", "Pivot", "METHODS", "RESULT_UNITS"):
        assert name in R.__all__, name
    assert R.METHODS == ("taylor", "stepwise", "shapley", "full")


def test_result_module_level_imports():
    # contract §12.1: result imports _schema (and Phase 2 core), never states / revaluation /
    # events / report / taylor or dlab.exposure at module level (B5 <-> B6 cycle breaker)
    src = pathlib.Path(R.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    mods = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module or "")
    allowed_prefixes = ("__future__", "numpy", "math", "operator", "dataclasses", "types", "typing",
                        "collections", "dlab.attribution._schema", "dlab.core.", "dlab._util.")
    assert all(m.startswith(allowed_prefixes) for m in mods), sorted(mods)
    assert not any(m.startswith(("dlab.exposure", "pandas", "matplotlib")) for m in mods)
