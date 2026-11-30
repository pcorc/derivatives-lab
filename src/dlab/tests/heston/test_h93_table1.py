"""Heston (1993) Table 1 constant and its ATM / wing prices (Phase 8 contract §5.1, §5.2 H93-G1; rule H93-2).

``HESTON93_TABLE1`` is the paper's Table 1 parameter set (κ 2, θ 0.01, ξ 0.1, ρ 0, v0 0.01) as a Q-labelled
``HestonParams``; ``HESTON93_MARKET`` the market (τ 0.5, r = q = 0, K 100 and S = 100 assumed). Prices of the five
figure cases at K 90 / 100 / 110 through the unchanged ``price_grid`` equal the independent Lewis-quad oracle
(``_p8_oracle.heston93.lewis_call_quad``, paper-form CF, never the library's ``_log_cf_x``) at rtol 1e-9.

Sources: Phase 8 contract §0.3 H93-2, H93-5, §5.2 H93-G1; Heston (1993) Table 1; ERRATA HP-03.
"""
from __future__ import annotations

from types import MappingProxyType

import numpy as np
import pytest

from dlab.models import heston as H
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import heston93 as O

pytestmark = pytest.mark.replication


def test_table1_constant_equals_the_paper_values_and_is_q_labelled():
    p = H.HESTON93_TABLE1
    assert isinstance(p, H.HestonParams)
    for name in O.PARAM_NAMES:
        assert_close(getattr(p, name), O.TABLE1[name], rtol=1e-15, atol=1e-300, label=name)
    assert p.measure == "Q-model:heston" and p.lam is None


def test_table1_feller_holds():
    p = H.HESTON93_TABLE1
    assert p.feller_ok
    assert_close(p.feller_margin, 2 * 2.0 * 0.01 - 0.1**2, rtol=1e-14)        # 0.04 - 0.01 = 0.03


def test_market_mapping_is_read_only_and_states_the_assumed_spot():
    m = H.HESTON93_MARKET
    assert isinstance(m, MappingProxyType)
    assert set(m) == {"S", "K", "T", "r", "q"}
    for k in m:
        assert isinstance(m[k], float)
        assert_close(m[k], O.MARKET[k], rtol=1e-15, atol=1e-300, label=k)
    with pytest.raises(TypeError):
        m["S"] = 1.0  # type: ignore[index]
    doc = H.__doc__ + (H.log_return_cumulants.__doc__ or "")
    assert "S = 100" in doc and "assumed" in doc


def test_overrides_go_through_replace_and_keep_the_q_label():
    for case in O.G1_CASES + ("xi0",):
        over = dict(O.CASES[case])
        p = H.HESTON93_TABLE1.replace(**over)
        assert p.measure == "Q-model:heston"
        for name, val in O.case_params(case).items():
            assert_close(getattr(p, name), val, rtol=1e-15, atol=1e-300, label=f"{case} {name}")


@pytest.mark.parametrize("case", O.G1_CASES)
def test_price_grid_matches_the_lewis_oracle_at_the_three_strikes(case):
    m = H.HESTON93_MARKET
    p = H.HESTON93_TABLE1.replace(**dict(O.CASES[case]))
    res = H.price_grid(m["S"], np.array(O.STRIKES), m["T"], m["r"], m["q"], params=p)
    ref = [O.lewis_call_quad(m["S"], K, m["T"], m["r"], m["q"], O.case_params(case)) for K in O.STRIKES]
    assert_close(res.price, ref, rtol=1e-9, atol=1e-10 * m["S"], label=case)
    # the stored Appendix A values (computed once by the oracle; documentation digits in the contract)
    assert_close(res.price, O.GOLDENS["H93-G1"].values[case], rtol=1e-9, label=f"{case} stored")
    assert res.measure == "Q-model:heston"
