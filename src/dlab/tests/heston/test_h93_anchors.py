"""Heston (1993) caption anchors (Phase 8 contract §5.2 H93-G7; rule H93-3; ERRATA HP-05, HP-06).

The Fig 2 / Fig 4 captions print "7.10%", "7.04%", "7.07%" and "$2.83", "$2.81", "$2.82": they are sd(ln S_T/S_0)
over the 6-month life (not an annual vol) and the Black-Scholes ATM price at the matched annual vol sd/√T, not
Heston prices (HP-05); the Fig 4 print "12.82" reads as 2.82 (HP-06, unverifiable until a clean copy). Feeding 7.10%
to Black-Scholes as an annual vol gives about $2.00 (the negative control). The library route (``log_return_cumulants``
→ ``black_scholes.price``; ``price_grid`` for Heston) is compared with the oracle (closed-form BS, Lewis quad).

Sources: Phase 8 contract §0.3 H93-3, §5.2 H93-G7; ERRATA HP-05, HP-06.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.models import black_scholes as BS
from dlab.models import heston as H
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import heston93 as O

pytestmark = pytest.mark.replication
M = O.MARKET


def _p(case):
    return H.HESTON93_TABLE1.replace(**dict(O.CASES[case]))


@pytest.mark.parametrize("case", O.ANCHOR_CASES)
def test_library_anchor_route_matches_the_oracle(case):
    ref = O.anchors(case)
    sd = math.sqrt(H.log_return_cumulants(M["T"], params=_p(case)).variance)
    assert abs(100.0 * sd - ref["sd_percent"]) <= 5e-5                  # sd ±5e-5 (percent points)
    assert_close(sd, ref["sd"], rtol=1e-8)
    sig = sd / math.sqrt(M["T"])
    bs = BS.price(M["S"], M["K"], M["T"], M["r"], sig, M["q"], "call").price
    assert_close(bs, ref["bs_matched_atm"], rtol=1e-8)
    hes = H.price_grid(M["S"], M["K"], M["T"], M["r"], M["q"], params=_p(case)).price
    assert_close(hes, ref["heston_atm"], rtol=1e-8)
    # the stored Appendix A values
    g = O.GOLDENS["H93-G7"].values["anchors"][case]
    assert_close([sd, bs, hes], [g["sd"], g["bs_matched_atm"], g["heston_atm"]], rtol=1e-8)


def test_caption_strings_reproduce():
    want = {"rho-0.5": ("7.10", "2.83"), "rho+0.5": ("7.04", "2.81"), "rho0": ("7.07", "2.82"),
            "xi0.2": ("7.07", "2.82")}
    for case, (pct, usd) in want.items():
        sd = math.sqrt(H.log_return_cumulants(M["T"], params=_p(case)).variance)
        bs = BS.price(M["S"], M["K"], M["T"], M["r"], sd / math.sqrt(M["T"]), M["q"], "call").price
        assert f"{100 * sd:.2f}" == pct and f"{bs:.2f}" == usd, case
        assert abs(bs - float(usd)) <= 5e-3                             # caption ±5e-3


def test_negative_control_annual_vol_misreading_gives_about_two_dollars():
    bs = BS.price(M["S"], M["K"], M["T"], M["r"], O.NEGATIVE_CONTROL_VOL, M["q"], "call").price
    assert_close(bs, O.negative_control(), rtol=1e-10)
    assert abs(bs - 2.00) < 0.01 and abs(bs - 2.83) > 0.5


def test_heston_atm_is_below_the_matched_bs_value_hp06():
    for case in ("rho0", "xi0.2"):
        hes = H.price_grid(M["S"], M["K"], M["T"], M["r"], M["q"], params=_p(case)).price
        ref = O.anchors(case)["bs_matched_atm"]
        assert 0.02 < ref - hes < 0.12, case                           # 0.03 and 0.11 lower (HP-06)
    assert np.isclose(O.anchors("rho0")["bs_matched_atm"], 2.82, atol=5e-3)
