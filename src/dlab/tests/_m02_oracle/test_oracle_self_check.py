"""Self-check of the M02 oracle against numbers computed by hand (no dlab import)."""
from __future__ import annotations

import math

from dlab.tests import _m02_oracle as O
from dlab.tests._helpers import assert_close

R = [0.10, -0.05, 0.02, -0.10, 0.05, 0.03]


def test_wealth_and_drawdown_by_hand():
    # W = 1.1, 1.045, 1.0659, 0.95931, 1.0072755, 1.037493765; the peak stays 1.1 after the first period.
    assert_close(O.wealth(R), [1.1, 1.045, 1.0659, 0.95931, 1.0072755, 1.037493765], rtol=1e-12)
    assert_close(O.max_drawdown(R), 1 - 0.95931 / 1.1, rtol=1e-12)          # 0.1279
    assert O.longest_underwater(O.drawdowns(R)) == 5


def test_closed_forms_by_hand():
    var, es = O.normal_var_es(0.0, 1.0, 0.05)
    assert_close(var, 1.6448536269514722, rtol=1e-12)
    assert_close(es, 2.0627128075074257, rtol=1e-12)
    # Cornish-Fisher with zero skew and excess kurtosis is the normal case.
    cv, ce = O.cornish_fisher_var_es(0.0, 1.0, 0.0, 0.0, 0.05)
    assert_close([cv, ce], [var, es], rtol=1e-7)
    # Student-t with many degrees of freedom tends to the normal.
    tv, te = O.student_t_var_es(1e7, 0.05)
    assert_close([tv, te], [var, es], rtol=1e-5)


def test_pnl_drawdown_and_turnover_by_hand():
    assert_close(O.pnl_drawdown([5, -3, -4, 10, -2]), 7.0, rtol=1e-15)
    rows = [[0.5, 0.5], [0.6, 0.4], [0.2, 0.8]]
    assert_close(O.turnover_two_way(rows), (0.2 + 0.8) / 2, rtol=1e-15)
    assert_close(O.cagr([0.21], 1), 0.21, rtol=1e-12)
    assert_close(O.cagr([0.1, 0.1], 1), 0.1, rtol=1e-12)
    assert math.isclose(O.sharpe([0.01, 0.03], 0.0, 1), 0.02 / math.sqrt(0.0002), rel_tol=1e-12)
