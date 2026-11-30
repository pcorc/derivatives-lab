"""BL-G15, BL-G16: the 1900 replication tables, calculated (contract §3.2; spec §9.6; ERRATA BA-06, BA-26).

a(10, 20, 30, 45) 15.8114, 22.3607, 27.3861, 33.5410; a_1 5.451892; b_1 0.313876; median 1 m 46.3016, 1 trading
day 9.2175; the prime table at 6 dp (BA-26 replaces BA-08's 4-dp list) against the oracle recomputation; prose
agreement P_ex ~ {3/4, 1/2, 1/4}, P_profit ~ {.40, .30, .20} +/- 0.05 at 30 days; tags (every value "calculated",
the printed digits only under "as_printed", no observed column) and plain types (no pandas).

Sources: Phase 8 interface contract §0.3 BA11, §3.1, §3.2 BL-G15, BL-G16, Appendix A; SPEC_bachelier_1900 §4.8,
§9.6; catalog BA.C15; ERRATA BA-06, BA-07, BA-08, BA-09, BA-17, BA-19, BA-26.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.bachelier.replication import REPLICATION_KEYS, TABLE_DAYS, TABLE_PREMIA, reproduce_1900
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import bachelier as O


@pytest.fixture(scope="module")
def rep():
    return reproduce_1900()


@pytest.fixture(scope="module")
def oracle():
    return O.reproduce_1900_tables()


def test_keys_are_the_contract_keys(rep):
    assert tuple(rep) == REPLICATION_KEYS
    assert set(REPLICATION_KEYS) == {"constants", "a_table", "a1_b1", "median_spreads", "directional", "primes",
                                     "advantage", "as_printed", "tags", "measures"}


@pytest.mark.replication
def test_a_table_a1_b1_and_median_spreads(rep, oracle):
    """Approximate replication of the paper (calculated values; the printed digits are not used)."""
    g = O.recompute("BL-G15")
    assert_close(rep["a_table"]["t_days"], TABLE_DAYS, rtol=1e-15)
    assert_close(rep["a_table"]["a"], [g["a_table"][t] for t in TABLE_DAYS], rtol=1e-13)
    assert_close(rep["a_table"]["a"], [15.8114, 22.3607, 27.3861, 33.5410], atol=1e-4)
    assert abs(rep["a_table"]["a"][2] - 27.38) > 5e-3                  # computed, never the printed 27.38 (BA-06)
    assert_close([rep["a1_b1"]["a1"], rep["a1_b1"]["b1"]], [g["a1"], g["b1"]], rtol=1e-13)
    assert_close([rep["a1_b1"]["a1"], rep["a1_b1"]["b1"]], [5.451892, 0.313876], atol=1e-6)
    ms = rep["median_spreads"]
    assert_close([ms["one_month"], ms["one_trading_day"]], [g["median_1m"], g["median_1_trading_day"]], rtol=1e-13)
    assert_close([ms["one_month"], ms["one_trading_day"]], [46.3016, 9.2175], atol=1e-4)


@pytest.mark.replication
def test_prime_table_reproduces_the_6dp_baseline(rep, oracle):
    """BL-G15 / BA-26: every (t, h) cell against the oracle (rtol 1e-10) and the Appendix A digits (1e-6 / 1e-4)."""
    p = rep["primes"]
    assert p["m"].shape == (4, 3)
    assert_close(p["h"], TABLE_PREMIA, rtol=1e-15)
    for i, t in enumerate(TABLE_DAYS):
        for j, h in enumerate(TABLE_PREMIA):
            o = oracle["primes"][(t, int(h))]
            assert_close([p["m"][i, j], p["spread"][i, j]], [o["m"], o["spread"]], rtol=1e-10, atol=1e-9)
            assert_close([p["p_exercise"][i, j], p["p_profit"][i, j]], [o["p_exercise"], o["p_profit"]], rtol=1e-10)
        assert_close(p["sigma_T"][i], oracle["primes"][(t, 50)]["sigma_T"], rtol=1e-13)
    # 30 days, 6 dp (BA-26)
    i30 = TABLE_DAYS.index(30)
    assert_close(p["sigma_T"][i30], 68.6468, atol=1e-4)
    assert_close(p["m"][i30], [-37.325083, 4.912440, 47.266017], atol=1e-6)
    assert_close(p["spread"][i30], [12.674917, 29.912440, 57.266017], atol=1e-6)
    assert_close(p["p_exercise"][i30], [0.706685, 0.471476, 0.245557], atol=1e-6)
    assert_close(p["p_profit"][i30], [0.426756, 0.331511, 0.202081], atol=1e-6)
    # the other horizons (Appendix A, 4 dp)
    rows = {10: ([-47.8045, -15.8741, 13.4179], [0.8861, 0.6556, 0.3675], [0.4779, 0.4089, 0.2773]),
            20: ([-42.8249, -5.0941, 31.6809], [0.7776, 0.5362, 0.2860], [0.4491, 0.3612, 0.2285]),
            45: ([-28.9736, 18.7419, 67.7642], [0.6348, 0.4118, 0.2101], [0.4013, 0.3014, 0.1775])}
    for t, (m, pe, pp) in rows.items():
        i = TABLE_DAYS.index(t)
        assert_close(p["m"][i], m, atol=1e-4)
        assert_close(p["p_exercise"][i], pe, atol=1e-4)
        assert_close(p["p_profit"][i], pp, atol=1e-4)
    # prose agreement at 30 days (soft, +/- 0.05) and the BA-08 4-dp list does not reproduce (BA-26)
    assert np.all(np.abs(p["p_exercise"][i30] - [0.75, 0.5, 0.25]) <= 0.05)
    assert np.all(np.abs(p["p_profit"][i30] - [0.40, 0.30, 0.20]) <= 0.05)
    ba08 = np.array([0.7071, 0.4710, 0.2460, 0.4270, 0.3322, 0.2021])
    ours = np.concatenate([p["p_exercise"][i30], p["p_profit"][i30]])
    assert np.all(np.abs(ours - ba08)[[0, 1, 2, 3, 4]] > 1e-4)


@pytest.mark.replication
def test_directional_and_advantage_sections(rep, oracle):
    d = rep["directional"]
    assert_close(d["forward_1m"]["drift"], 7.92, rtol=1e-14)
    od = O.recompute("BL-G12")
    pairs = {"forward_1m": "fwd_1m_nb_computed", "cash_30d_drift_25": "cash_30d_drift_25",
             "cash_30d_coupon_accrual": "cash_30d_drift_coupon", "cash_1y_drift_300": "cash_1y_drift_300",
             "cash_1y_spec_25n_over_30": "cash_1y_drift_25n_over_30"}
    for ours, theirs in pairs.items():
        assert_close(d[ours]["probability"], od[theirs], atol=1e-10, label=ours)
    oa = O.recompute("BL-G13")
    for key in ("forward_1m", "cash_30d", "cash_1y"):
        ok = {"forward_1m": "fwd_1m"}.get(key, key)
        assert_close([rep["advantage"][key]["exact"], rep["advantage"][key]["paper_formula"]], oa[ok], atol=1e-10)
    ap = rep["as_printed"]["probability_at_printed_inputs"]
    assert_close([ap["forward_1m"], ap["cash_1y_a95.5"]], [od["fwd_1m_as_printed"], od["cash_1y_drift_300_a95.5"]],
                 atol=1e-10)


def _leaves(x, path=()):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _leaves(v, path + (k,))
    else:
        yield path, x


def test_tags_labels_and_plain_types(rep):
    """BL-G16: every computed section is "calculated"; printed digits only under "as_printed"; no observed column;
    plain floats / ints / strings / tuples / read-only ndarrays; deterministic."""
    tags = rep["tags"]
    for key in ("a_table", "a1_b1", "median_spreads", "directional", "primes", "advantage"):
        assert tags[key] == "calculated", key
    assert "as printed" in tags["as_printed"]
    assert rep["measures"]["primes"] == "Q-model:bachelier" and rep["measures"]["directional"] == "P"
    allowed = (float, int, str, tuple, np.ndarray)
    printed_values = {27.38, 16.13, 7.91, 95.5}
    for path, v in _leaves(rep):
        assert "observed" not in "/".join(map(str, path)).lower(), path
        assert isinstance(v, allowed) and not isinstance(v, bool), (path, type(v))
        if isinstance(v, np.ndarray):
            assert v.dtype == np.float64 and not v.flags.writeable, path
        if path[0] != "as_printed" and isinstance(v, float):
            assert not any(abs(v - p) < 1e-12 for p in printed_values), path
    again = reproduce_1900()
    assert_close(again["primes"]["m"], rep["primes"]["m"], rtol=1e-15)
