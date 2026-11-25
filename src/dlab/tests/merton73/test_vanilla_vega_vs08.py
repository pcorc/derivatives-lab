"""Vanilla Black-Scholes vega, the variance-swap catalog card VS.C08 (Phase 5 contract §6.4 row
"VS.C08 vanilla vega (P5-VS-10)"; Appendix A G32).

``dlab.models.black_scholes.price`` vega (raw dV/dsigma per 1.00 of sigma) at S 100, K 105, T .5,
r .05, q .02, sigma .2 equals the oracle closed form 27.5363999703; call and put vegas are equal;
both match a central difference of the price in sigma (h 1e-5: call 27.5363999688, put
27.5363999684, atol 1e-6). The oracle is ``dlab.tests._p5_oracle.bs_vega`` / ``bs`` (its own
BSM on ``scipy.special.ndtr``).

Sources: contract §6.4, Appendix A G32; SPEC_variance_swaps (strip vega, VS.C08); catalog VS.C08
(acceptance: call/put vega equality; closed form vs finite difference); ERRATA GV-02 (vega per 1.00
of sigma; display per vol point only in ``dlab.greeks.units``).
"""
from __future__ import annotations

import pytest

from dlab.models import black_scholes
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

S, K, T, R, Q, SIG = 100.0, 105.0, 0.5, 0.05, 0.02, 0.2
G32 = O.GOLDENS["G32"].values["bs_vega"]


@pytest.mark.replication
def test_vs_c08_vega_equals_oracle_closed_form():
    """Exact replication of G32 (rtol 1e-12)."""
    call = black_scholes.price(S, K, T, R, SIG, Q, "call", greeks=True).greeks.vega
    put = black_scholes.price(S, K, T, R, SIG, Q, "put", greeks=True).greeks.vega
    assert_close(call, O.bs_vega(S, K, T, R, SIG, Q), rtol=1e-12, label="call vega vs oracle")
    assert_close(call, G32, rtol=1e-12, label="27.5363999703")
    assert_close(put, call, rtol=1e-15, label="call/put vega equality")


@pytest.mark.parametrize("right, fd_doc", [("call", 27.5363999688), ("put", 27.5363999684)])
def test_vs_c08_vega_vs_central_difference(right, fd_doc):
    h = 1e-5
    fd = (O.bs(S, K, T, R, SIG + h, Q, right) - O.bs(S, K, T, R, SIG - h, Q, right)) / (2 * h)
    vega = black_scholes.price(S, K, T, R, SIG, Q, right, greeks=True).greeks.vega
    assert_close(vega, fd, atol=1e-6, label=f"{right} vega vs oracle FD")
    assert_close(fd, fd_doc, atol=1e-6, label="documented FD value")
    fd_dlab = (black_scholes.price(S, K, T, R, SIG + h, Q, right).price
               - black_scholes.price(S, K, T, R, SIG - h, Q, right).price) / (2 * h)
    assert_close(vega, fd_dlab, atol=1e-6, label=f"{right} vega vs dlab FD")
