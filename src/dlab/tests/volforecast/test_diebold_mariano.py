"""Diebold-Mariano test of ``dlab.volforecast.evaluation`` (Phase 6 contract §6.1, §6.3 G-DM / DM size; VF9).

Rows covered:

* **G-DM** (n 12; L1 = 1 + 0.3 sin 1.7t + 0.05t, L2 = 1 + 0.25 cos 1.1t): h 1 / 2 / 3 with the uniform and the
  Bartlett kernel (lag h − 1, autocovariances divided by n, the HLN (1997) factor, t_{n−1} p-values): lrv, DM,
  HLN and p against the oracle (and its pure-Python loop) at rtol 1e-12. This is the spec §8 Phase 2 "DM matches
  a hand-computed example" acceptance.
* the flagged Bartlett fallback when the uniform long-run variance is ≤ 0 (lag max(h − 1, NW94)), on the
  oracle's constructed series d_t = 0.1 + (−1)^t (ERRATA GV-25).
* **DM size** (MA(4) differential, n 200, uniform + HLN h 5): non-slow 1000 replications within 4 se of 0.05;
  ``slow`` 4000 replications within 3 se (measured 0.0550 by the reader).
* labels (every value field → (label1, label2, proxy label)), units, antisymmetry, a constant differential
  (NaN plus a code, no warning), and the input policy.

Golden sources: ``_p6_oracle.evaluation.diebold_mariano`` / ``dm_loop`` / ``ma_differential`` computed in the test.

Sources: Phase 6 interface contract §0.3 VF9, §0.5, §6.1, §6.3; SPEC_GREEKS §3.9, §8 Phase 2; catalog GV.C21;
ERRATA GV-25; Diebold and Mariano (1995); Harvey, Leybourne and Newbold (1997).
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import evaluation as O
from dlab.volforecast import evaluation as E

T12 = np.arange(1, 13, dtype=float)
L1 = 1.0 + 0.3 * np.sin(1.7 * T12) + 0.05 * T12
L2 = 1.0 + 0.25 * np.cos(1.1 * T12)
GDM = O.GOLDENS["G-DM"]
VALUE_FIELDS = ("stat", "stat_hln", "pvalue", "lrv", "mean_diff")


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


CASES = [(1, "uniform"), (1, "bartlett"), (2, "uniform"), (2, "bartlett"), (3, "uniform"), (3, "bartlett")]


@pytest.mark.parametrize("h,kernel", CASES)
def test_g_dm_matches_the_oracle(h, kernel):
    lib = E.diebold_mariano(L1, L2, h=h, kernel=kernel)
    ref = O.diebold_mariano(L1, L2, h=h, kernel=kernel)
    for f in VALUE_FIELDS:
        assert_close(getattr(lib, f), ref[f], rtol=1e-12, label=f)
    assert lib.kernel == kernel and lib.lags == h - 1 == ref["lags"]
    assert lib.fallback is False and lib.hln is True and lib.dist == "t" and lib.n == 12 and lib.h == h
    lrv, dm = O.dm_loop(L1.tolist(), L2.tolist(), h=h, kernel=kernel)
    assert_close(lib.lrv, lrv, rtol=1e-12, label="lrv vs loop")
    assert_close(lib.stat, dm, rtol=1e-12, label="DM vs loop")
    stored = GDM.values[(h, kernel)]
    assert_close(lib.stat_hln, stored["stat_hln"], rtol=1e-11, label="stored golden")
    assert_close(lib.pvalue, stored["p_t"], rtol=1e-11, label="stored p_t")


@pytest.mark.parametrize("h,kernel", CASES)
def test_g_dm_normal_reference_without_hln(h, kernel):
    lib = E.diebold_mariano(L1, L2, h=h, kernel=kernel, hln=False, dist="normal")
    ref = O.diebold_mariano(L1, L2, h=h, kernel=kernel, hln=False, dist="normal")
    assert_close(lib.pvalue, ref["pvalue"], rtol=1e-12)
    assert_close(lib.pvalue, GDM.values[(h, kernel)]["p_normal"], rtol=1e-11)
    assert_close(lib.stat_hln, ref["stat_hln"], rtol=1e-12, label="HLN statistic is still reported")


def test_hln_factor_and_t_pvalue_closed_forms():
    """stat_hln = stat · √((n + 1 − 2h + h(h − 1)/n)/n); p = 2 P(T_{n−1} > |HLN|) (scipy.stats.t in-test)."""
    from scipy import stats
    for h in (1, 2, 3):
        lib = E.diebold_mariano(L1, L2, h=h)
        fac = math.sqrt((12 + 1 - 2 * h + h * (h - 1) / 12) / 12)
        assert_close(lib.stat_hln, lib.stat * fac, rtol=1e-15)
        assert_close(lib.pvalue, 2.0 * stats.t.sf(abs(lib.stat_hln), 11), rtol=1e-12)
        assert_close(lib.mean_diff, float(np.mean(L1 - L2)), rtol=1e-15)


def test_uniform_nonpositive_lrv_falls_back_to_bartlett_and_flags_it():
    d = O.dm_fallback_series(12)
    ref = O.diebold_mariano(d, np.zeros(12), h=2)
    lib = E.diebold_mariano(d, np.zeros(12), h=2)
    stored = GDM.values["fallback"]
    assert lib.fallback is True and ref["fallback"] is True
    assert lib.kernel == "bartlett" and lib.lags == 2 == stored["lags"]
    for f in VALUE_FIELDS:
        assert_close(getattr(lib, f), ref[f], rtol=1e-12, label=f)
    assert_close(lib.diagnostics["uniform_lrv"], stored["uniform_lrv"], rtol=1e-11)
    assert lib.diagnostics["kernel_requested"] == "uniform" and lib.diagnostics["lags_requested"] == 1
    # without the fallback the oracle has NaN statistics (the readers' scripts): the library never does that
    assert math.isnan(O.diebold_mariano(d, np.zeros(12), h=2, fallback=False)["stat"])


def test_constant_differential_is_nan_with_a_code_and_no_warning():
    lib = E.diebold_mariano(np.full(20, 2.0), np.full(20, 1.0), h=1)
    assert math.isnan(lib.stat) and math.isnan(lib.stat_hln) and math.isnan(lib.pvalue)
    assert lib.diagnostics["code"] == "nonpositive_long_run_variance"
    assert_close(lib.mean_diff, 1.0, rtol=1e-15)
    lib2 = E.diebold_mariano(np.full(20, 2.0), np.full(20, 1.0), h=3)
    assert lib2.fallback is True and math.isnan(lib2.stat)


def test_antisymmetry():
    a = E.diebold_mariano(L1, L2, h=2)
    b = E.diebold_mariano(L2, L1, h=2)
    assert_close(b.stat, -a.stat, rtol=1e-15)
    assert_close(b.stat_hln, -a.stat_hln, rtol=1e-15)
    assert_close(b.pvalue, a.pvalue, rtol=1e-15)
    assert_close(b.lrv, a.lrv, rtol=1e-15)


def test_labels_units_and_result_contract():
    lib = E.diebold_mariano(L1, L2, h=2, labels=("P-forecast:garch11-normal", "P-forecast:ewma"))
    for f in VALUE_FIELDS:
        assert lib.measures[f] == ("P-forecast:garch11-normal", "P-forecast:ewma", "P")
    q = E.diebold_mariano(L1, L2, labels=("P-forecast:a", "P-forecast:b"), proxy_label="Q")
    assert q.measures["stat"] == ("P-forecast:a", "P-forecast:b", "Q")
    for f in VALUE_FIELDS + ("lags", "n", "h"):
        assert isinstance(lib.units[f], str) and lib.units[f]
    for f in VALUE_FIELDS:
        assert type(getattr(lib, f)) is float
    assert type(lib.lags) is int and type(lib.n) is int and type(lib.h) is int
    with pytest.raises(Exception):
        lib.stat = 0.0                                          # frozen
    with pytest.raises(TypeError):
        lib.measures["stat"] = ("P",)                           # read-only mapping
    assert lib == lib and lib != E.diebold_mariano(L1, L2, h=2)  # eq=False: identity


# --------------------------------------------------------------------------------------------- #
# size (ERRATA GV-25)
# --------------------------------------------------------------------------------------------- #
def _size(R: int, rng: np.random.Generator) -> float:
    rej = 0
    zero = np.zeros(200)
    for _ in range(R):
        d = O.ma_differential(rng, 200)
        rng.standard_normal(200)                                 # the reader's iid draw (g06 replay order)
        rej += E.diebold_mariano(d, zero, h=5).pvalue < 0.05
    return rej / R


def test_dm_size_uniform_hln_h5_nonslow():
    R = 1000
    rate = _size(R, np.random.default_rng([2026, 61]))
    se = math.sqrt(0.05 * 0.95 / R)
    assert abs(rate - 0.05) <= 4.0 * se, (rate, se)


@pytest.mark.slow
def test_dm_size_uniform_hln_h5_slow():
    """GV-25: uniform + HLN + t_{n−1} at h 5 has size 0.0550 on the reader's MA(4) design (4000 reps)."""
    R = 4000
    rate = _size(R, np.random.default_rng([2026, 61]))
    se = math.sqrt(0.05 * 0.95 / R)
    assert abs(rate - 0.05) <= 3.0 * se, (rate, se)


# --------------------------------------------------------------------------------------------- #
# input policy
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("kw,match", [
    ({"loss2": L2[:-1]}, "loss2"),
    ({"loss1": np.r_[L1[:-1], np.nan]}, "loss1"),
    ({"loss2": np.r_[L2[:-1], np.inf]}, "loss2"),
    ({"loss1": L1.reshape(3, 4)}, "loss1"),
    ({"loss1": [1.0], "loss2": [2.0]}, "loss1"),
    ({"loss1": [True] * 12}, "loss1"),
    ({"h": 0}, "h"),
    ({"h": 13}, "h"),
    ({"h": 2.0}, "h"),
    ({"h": True}, "h"),
    ({"kernel": "parzen"}, "kernel"),
    ({"dist": "cauchy"}, "dist"),
    ({"hln": 1}, "hln"),
    ({"labels": ("P-forecast:a",)}, "labels"),
    ({"labels": ("P-forecast:a", "nonsense")}, "labels"),
    ({"proxy_label": "Z"}, "proxy_label"),
])
def test_input_policy(kw, match):
    args = {"loss1": L1, "loss2": L2}
    args.update({k: v for k, v in kw.items() if k in args})
    opts = {k: v for k, v in kw.items() if k not in ("loss1", "loss2")}
    with pytest.raises(ValueError, match=match):
        E.diebold_mariano(args["loss1"], args["loss2"], **opts)
