"""Regression (review finding R3-HV-03): caller grids of the Fig 2 / Fig 4 builders.

* ``atm`` is the diff at S = K exactly, also when K is not on a caller-supplied ``S_grid`` (it was the diff at
  the grid point nearest K, a plausible-looking wrong number);
* ``S_grid`` must be strictly increasing (an unsorted grid gave nonsense sign-change intervals such as
  (130, 70]); otherwise ValueError naming S_grid.

Goldens: H93-G9 contract ATM gaps (ρ −0.5: −0.049385, ρ +0.5: −0.010686, atol 1e-6) and the independent oracle
``_p8_oracle.heston93.diff_curve`` (GL Lewis Heston minus matched BS) at S = 100, atol 1e-9.

Sources: Phase 8 contract §5.1, §5.2 H93-G9, H93-G11; ERRATA HP-08; input policy (ValueError naming argument).
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import heston93 as O
from dlab.viz import heston93 as VH

G9 = O.GOLDENS["H93-G9"].values
OFF_GRID = [70.0, 80.0, 95.0, 99.0, 110.0, 130.0]          # K = 100 is not a grid point


def test_atm_is_the_diff_at_the_strike_when_k_is_off_the_grid():
    d = VH.h93_fig2_data(S_grid=OFF_GRID)
    assert_close(d.atm, [G9["rho-0.5"]["atm"], G9["rho+0.5"]["atm"]], atol=1e-6, label="contract ATM")
    for j, case in enumerate(d.cases):
        want = float(np.asarray(O.diff_curve(case, np.array([100.0])))[0])
        assert_close(d.atm[j], want, atol=1e-9, label=f"{case} oracle ATM")
    assert d.diagnostics["atm_source"] == "extra_evaluation_at_K"


def test_atm_off_grid_fig4_matches_the_oracle():
    d = VH.h93_fig4_data(S_grid=OFF_GRID)
    for j, case in enumerate(d.cases):
        want = float(np.asarray(O.diff_curve(case, np.array([100.0])))[0])
        assert_close(d.atm[j], want, atol=1e-9, label=f"{case} oracle ATM")


def test_atm_on_the_grid_is_the_grid_value():
    d = VH.h93_fig2_data(S_grid=[90.0, 100.0, 110.0])
    assert_close(d.atm, d.diff[:, 1], atol=1e-15)
    assert d.diagnostics["atm_source"] == "grid"


@pytest.mark.parametrize("grid", [[130.0, 70.0, 100.0, 95.0, 110.0], [70.0, 100.0, 100.0, 120.0],
                                  [120.0, 110.0, 100.0]])
def test_s_grid_must_be_strictly_increasing(grid):
    with pytest.raises(ValueError, match="S_grid"):
        VH.h93_fig2_data(S_grid=grid)
    with pytest.raises(ValueError, match="S_grid"):
        VH.h93_fig4_data(S_grid=grid)
