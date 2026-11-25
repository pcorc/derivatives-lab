"""Eq. 55 is a European down-and-out call price; it equals the American one only for r >= 0 (review
R3-F4; ERRATA ME-04; contract GV-ME-12: f >= (S - K)^+ needs B <= K and r >= 0).

Merton (§3.9) argues the American down-and-out call is never exercised early because the European
one is worth at least S - K. With q = 0 that needs r >= 0: at r < 0, K e^{-rT} > K and Eq. 55 falls
below the exercise value S - K (independent check below with the oracle's erfc form), so the
American option is worth more than Eq. 55. The module used to state the American equivalence without
the condition; now the docstring states it and r < 0 cells carry the flag
``negative_rate_european_only``.

Goldens: ``dlab.tests._p5_oracle.eq55_down_and_out`` (the paper's erfc form, independent of the
image-form code under test) and the exercise value S - K.
"""
from __future__ import annotations

import numpy as np
import pytest

import dlab.models.barriers as barriers
from dlab.models.barriers import down_and_out_call
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

FLAG = "negative_rate_european_only"


@pytest.mark.parametrize("S, K, T, r, sigma, b", [(200.0, 100.0, 1.0, -0.02, 0.3, 0.9),
                                                  (130.0, 100.0, 2.0, -0.03, 0.2, 0.9)])
def test_negative_rate_eq55_is_below_the_exercise_value_and_flagged(S, K, T, r, sigma, b):
    ref = O.eq55_down_and_out(S, K, T, r, sigma, b)
    assert ref < S - K          # independent premise: early exercise beats Eq. 55, so no American price
    res = down_and_out_call(S, K, T, r, sigma, b=b)
    assert_close(res.price, ref, rtol=1e-10, label="Eq. 55 (European) value unchanged")
    assert res.diagnostics[FLAG] is True
    assert FLAG in res.diagnostics["flags"] and res.diagnostics[f"n_{FLAG}"] == 1


def test_flag_marks_only_the_negative_rate_cells():
    r = np.array([-0.02, 0.0, 0.05, -0.01])
    S = np.array([200.0, 200.0, 200.0, 80.0])      # last cell: S <= B = 90, knocked out (value 0)
    res = down_and_out_call(S, 100.0, 1.0, r, 0.3, b=0.9)
    assert res.diagnostics[FLAG].tolist() == [True, False, False, False]
    assert res.diagnostics[f"n_{FLAG}"] == 1
    assert res.diagnostics["knocked_out"].tolist() == [False, False, False, True]
    # r >= 0 with B <= K: the European value is at least the exercise value (American = European)
    assert (res.price[1:3] >= S[1:3] - 100.0).all()


def test_nonnegative_rates_carry_no_flag():
    res = down_and_out_call(150.0, 100.0, 1.0, 0.0, 0.25, b=0.8)
    assert res.diagnostics[FLAG] is False and FLAG not in res.diagnostics["flags"]
    assert res.price >= 50.0


def test_module_docstring_states_the_american_condition():
    doc = " ".join(barriers.__doc__.split())
    i = doc.index("American down-and-out call")
    assert "r >= 0" in doc[max(0, i - 400):i + 400]
    assert FLAG in doc
