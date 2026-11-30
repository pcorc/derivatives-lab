"""Regression (review finding R3-HV-02): a far-tail x must not turn the other cells of a call NaN.

``heston.log_return_density`` used one node set for every cell, sized from max|x|. One wide x then skipped
the refinement loop, and every cell came back NaN with code "max_nodes", including cells that resolve on
their own. R1 cells must not depend on unrelated cells of the same call.

Golden: H93-G4 (contract Appendix A, oracle quad on the paper-form CF), ξ 0.4 p(0) = 8.4456645301 and
p(0.1) = 1.1693599994 (``_p8_oracle.heston93`` GOLDENS), atol 1e-9.

Sources: Phase 8 contract §5.2 H93-G4; R1.
"""
from __future__ import annotations

import numpy as np

from dlab.models import heston as H
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import heston93 as O

T = O.MARKET["T"]
P04 = H.HESTON93_TABLE1.replace(xi=0.4)
G4 = O.GOLDENS["H93-G4"].values["xi0.4"]          # x = -0.2, -0.1, 0, 0.1, 0.2


def test_a_far_tail_cell_does_not_turn_resolvable_cells_nan():
    res = H.log_return_density([0.0, 1.4], T, params=P04)
    codes = np.asarray(res.diagnostics["code"])
    assert codes[0] == "ok"
    assert_close(res.pdf[0], G4[2], atol=1e-9, label="p(0) xi 0.4")
    assert codes[1] == "max_nodes" and np.isnan(res.pdf[1])


def test_cells_resolve_alongside_a_far_tail_cell_in_any_order():
    res = H.log_return_density(np.array([[2.5, 0.1], [0.0, 1.4]]), T, params=P04)
    codes = np.asarray(res.diagnostics["code"])
    assert codes.shape == (2, 2)
    assert codes[0, 1] == "ok" and codes[1, 0] == "ok"
    assert_close(res.pdf[0, 1], G4[3], atol=1e-9, label="p(0.1)")
    assert_close(res.pdf[1, 0], G4[2], atol=1e-9, label="p(0)")
    assert codes[0, 0] == "max_nodes" and codes[1, 1] == "max_nodes"
    assert np.isnan(res.pdf[0, 0]) and np.isnan(res.pdf[1, 1])


def test_a_mixed_call_matches_the_cells_computed_alone():
    xs = np.array([-0.2, 0.0, 0.2, 1.4])
    res = H.log_return_density(xs, T, params=P04)
    for i in range(3):
        alone = H.log_return_density(float(xs[i]), T, params=P04)
        assert alone.diagnostics["code"] == "ok"
        assert_close(res.pdf[i], alone.pdf, atol=1e-11, label=f"x={xs[i]}")
