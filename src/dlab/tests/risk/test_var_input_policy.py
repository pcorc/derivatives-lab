"""Input policy of the P-scenario VaR pipeline (Phase 8 contract §10.2 VR-G11; VR5, VR6, VR8; §0.2 D-inf).

Rules (exact):

* NaN P&L cells (an invalid sample path, a revaluation NaN) are excluded and counted with ``on_nan="exclude"``
  (estimates equal the oracle's on the finite cells) and turn every estimate NaN with "propagate";
* a book with a position on a second underlying, or only on another underlying, raises naming ``book`` (VR8);
* a non-"bs_iv" row raises naming ``book`` (VR5; Merton as well as Heston);
* wrong types raise naming the argument: ``book``, ``snapshot``, ``sample``, ``policy``, ``method``,
  ``taylor_levels`` (a string, an unknown level, a duplicate), ``alpha``, ``ci_level``, ``on_nan``; ``underlying``
  of the adapters; duck-typed generators missing an attribute raise naming ``sim`` / ``paths``;
* a sample whose every path is invalid raises naming ``sample``; ``revalue_scenarios``' own guards still apply
  (a horizon beyond the option's expiry raises).

Sources: Phase 8 interface contract §0.2 (D-inf, bools), §0.3 VR5, VR6, VR8, §10.2 VR-G11; AGENTS.md (no silent
failure).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from dlab.core.snapshot import MarketSnapshot
from dlab.exposure.book import Book
from dlab.exposure.p_scenarios import shocks_from_garch, shocks_from_rfsv, var_report
from dlab.exposure.pricing import PricerSpec, PricingPolicy
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import risk as O
from dlab.tests.risk.test_shock_adapters import (T0, ONE_DAY, UND, call_book, garch_sample, garch_sim,
                                                  snapshot)


def _sample_with_nan(n=2000, bad=(5, 77, 1999), seed=13):
    sim = garch_sim(1, n, seed=seed)
    R = np.array(sim.returns, copy=True)
    R[list(bad), 0] = np.nan
    duck = SimpleNamespace(returns=R, spec=sim.spec, params=sim.params, measure="P",
                           diagnostics=dict(sim.diagnostics))
    return shocks_from_garch(duck, underlying=UND, horizon_sessions=1, horizon_years=ONE_DAY)


def test_nan_cells_excluded_and_counted_or_propagated():
    s = _sample_with_nan()
    assert s.n_invalid == 3
    ex = var_report(call_book(), snapshot(), s, financing="none")
    assert ex.n_invalid == 3 and ex.n_scenarios == 2000 and ex.diagnostics["n_used"] == 1997
    assert np.isnan(ex.pnl[[5, 77, 1999]]).all()
    finite = ex.pnl[np.isfinite(ex.pnl)]
    want = O.toy_book_pnl(np.log1p(s.spot_shocks[s.valid]), **O.VR_G3_BOOK)
    assert_close(finite, want, rtol=1e-12, atol=1e-12)
    for a in ex.alpha:
        assert_close(ex.var[a], O.var_order_stat(want, a), rtol=1e-12)
        assert_close(ex.es[a], O.es_acerbi_tasche(want, a), rtol=1e-12)
    pr = var_report(call_book(), snapshot(), s, financing="none", on_nan="propagate")
    assert pr.diagnostics["code"] == "nan_pnl_propagated"
    assert all(np.isnan(pr.var[a]) and np.isnan(pr.es[a]) for a in pr.alpha)
    assert all(np.isnan(pr.var_taylor["A"][a]) for a in pr.alpha)
    rec = pr.to_record()
    assert rec["var"]["0.01"] is None


def test_all_invalid_sample_raises_naming_sample():
    s = _sample_with_nan(n=3, bad=(0, 1, 2))
    with pytest.raises(ValueError, match="sample"):
        var_report(call_book(), snapshot(), s, financing="none")


def _two_underlying_book():
    return Book.from_arrays(position_id=["C", "D"], instrument_id=["C100", "D100"], underlying_id=[UND, "NDX"],
                            quantity=[1.0, 1.0], multiplier=1.0, as_of=T0, right="call", strike=100.0,
                            expiry=0.25)


def test_a_second_underlying_raises_naming_book():
    s = garch_sample(1, 20)
    snap = MarketSnapshot(T0, {UND: 100.0, "NDX": 100.0}, 0.03, div_yield={UND: 0.0, "NDX": 0.0},
                          implied_vol={"C100": 0.2, "D100": 0.2}, source="risk tests")
    with pytest.raises(ValueError, match="book"):
        var_report(_two_underlying_book(), snap, s, financing="none")
    other = call_book(und="NDX")
    snap2 = MarketSnapshot(T0, {"NDX": 100.0}, 0.03, div_yield={"NDX": 0.0}, implied_vol={"C100": 0.2},
                           source="risk tests")
    with pytest.raises(ValueError, match="book"):
        var_report(other, snap2, s, financing="none")


def test_model_parameter_vol_rows_raise_naming_book():
    s = garch_sample(1, 20)
    merton = PricerSpec("merton", params={"sigma": 0.2, "lam": 0.5, "mu_j": -0.1, "delta": 0.15})
    with pytest.raises(ValueError, match="book"):
        var_report(call_book(), snapshot(), s, financing="none", policy=PricingPolicy(european=merton))


@pytest.mark.parametrize("kw, name", [
    ({"method": "delta_normal"}, "method"), ({"taylor_levels": "A"}, "taylor_levels"),
    ({"taylor_levels": ("A", "C")}, "taylor_levels"), ({"taylor_levels": ("A", "A")}, "taylor_levels"),
    ({"taylor_levels": ("B+",)}, "taylor_levels"), ({"alpha": 0.5}, "alpha"), ({"alpha": (0.01, True)}, "alpha"),
    ({"ci_level": 1.0}, "ci_level"), ({"ci_level": True}, "ci_level"), ({"on_nan": "drop"}, "on_nan"),
    ({"policy": "bs"}, "policy")])
def test_report_options_raise_naming_the_argument(kw, name):
    s = garch_sample(1, 20)
    with pytest.raises(ValueError, match=name):
        var_report(call_book(), snapshot(), s, financing="none", **kw)


def test_report_types_raise_naming_the_argument():
    s = garch_sample(1, 20)
    with pytest.raises(ValueError, match="book"):
        var_report("book", snapshot(), s, financing="none")
    with pytest.raises(ValueError, match="snapshot"):
        var_report(call_book(), {"S": 100.0}, s, financing="none")
    with pytest.raises(ValueError, match="sample"):
        var_report(call_book(), snapshot(), s.spot_shocks, financing="none")


def test_engine_guards_still_apply():
    s = garch_sample(1, 20)
    late = shocks_from_garch(garch_sim(1, 20), underlying=UND, horizon_sessions=1, horizon_years=0.5)
    with pytest.raises(ValueError, match="horizon"):
        var_report(call_book(tau=0.25), snapshot(), late, financing="none")
    assert var_report(call_book(), snapshot(), s, financing="none").n_scenarios == 20


@pytest.mark.parametrize("bad", [None, "", " SPX", 3, ("SPX",)])
def test_underlying_must_be_an_id(bad):
    with pytest.raises(ValueError, match="underlying"):
        shocks_from_garch(garch_sim(1, 2), underlying=bad, horizon_sessions=1, horizon_years=ONE_DAY)


def test_duck_typed_inputs_missing_attributes_raise_naming_the_argument():
    sim = garch_sim(1, 2)
    for drop in ("returns", "spec", "params", "measure", "diagnostics"):
        d = {k: getattr(sim, k) for k in ("returns", "spec", "params", "measure", "diagnostics") if k != drop}
        with pytest.raises(ValueError, match="sim"):
            shocks_from_garch(SimpleNamespace(**d), underlying=UND, horizon_sessions=1, horizon_years=ONE_DAY)
    with pytest.raises(ValueError, match="sim"):
        shocks_from_garch(SimpleNamespace(returns=sim.returns, spec=sim.spec, params=sim.params, measure="P",
                                          diagnostics={"seed": 1}),
                          underlying=UND, horizon_sessions=1, horizon_years=ONE_DAY)
    with pytest.raises(ValueError, match="paths"):
        shocks_from_rfsv(SimpleNamespace(measure="P"), underlying=UND, horizon_sessions=1, horizon_years=ONE_DAY)
