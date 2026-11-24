"""End-to-end attribution of the synthetic four-leg structure (contract §9.7 "End to end").

The four-leg structure (legs qty x 100: +C K100, -C K110, -P K95, +P K85 on "X", tau 1 at Thu)
plus 100 shares, default ``AttributionConfig()`` (Taylor Level B at t0 Greeks with a Shapley
cross-check, model actual), t0 = Thu 2026-11-19T21:00Z -> t1 = Fri 2026-11-20T21:00Z
(Δt = 1/365), moves S 100 -> 100.3, σ .18 -> .181, r .04 -> .0401, q .013 -> .0131:

- leg actuals equal the oracle revaluation (and the contract's +20.152, -14.106, +6.007, -2.085;
  net +9.968 on a book value of 150.31; net option delta 37.706 units);
- Shapley telescopes per position (|Σ - actual| <= 1e-12·max(|V0|, |V1|)·|N|; ERRATA GP-19);
- the Taylor residual is small relative to the explain for 1-day moves (reported; asserted
  |res| <= 1e-2·Σ|explain|);
- structure total = leg sum and fund total = structure total for every component;
- the §9.4 identity holds (no trades: ΔNAV = Σ actual + financing);
- the near-zero-net variant (E = -Σ_legs N·ΔV/ΔS shares, about -33.228) runs end to end and passes
  the structure-level efficiency assertion |Σ_rows components - Σ_rows actual| <= 1e-12·Σ|N·V|,
  a tolerance that does not depend on the (≈ 0) net P&L (GP-19 failure mode).

Values are checked against ``tests/_p3_oracle.py`` (independent closed form) and contract
literals.

Sources: Phase 3 interface contract §7 (four-leg fixture), §9.7 End to end; SPEC_GREEK_PNL_ATTRIBUTION
§8 Phase 1 ("end-to-end attribution for a synthetic four-leg structure"), §8 Phase 3 (fund-level
totals equal the sum of position rows); ERRATA GP-16, GP-19, GP-26.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.attribution.report import ExplainThresholds, attribute, explain_diagnostics
from dlab.attribution.result import AttributionConfig
from dlab.tests import _p3_books as B
from dlab.tests import _p3_oracle as orc
from dlab.tests._helpers import assert_close

ST0, ST1 = B.FOUR_LEG_T0, B.FOUR_LEG_T1
TAU0 = 1.0
TAU1 = B.tau_between(B.T_FRI, B.FOUR_LEG_EXPIRY)
LEG_DV = {"L1": 20.152, "L2": -14.106, "L3": 6.007, "L4": -2.085}       # contract §7 (N applied, 3 dp)


def _leg_values():
    out = {}
    for pid, _, right, K, n in B.FOUR_LEG_LEGS:
        v0 = float(orc.price(ST0["S"], K, TAU0, ST0["r"], ST0["sigma"], ST0["q"], right))
        v1 = float(orc.price(ST1["S"], K, TAU1, ST1["r"], ST1["sigma"], ST1["q"], right))
        d0 = float(orc.delta(ST0["S"], K, TAU0, ST0["r"], ST0["sigma"], ST0["q"], right))
        out[pid] = (100.0 * n, v0, v1, d0)
    return out


def _run(shares=100.0, config=AttributionConfig()):
    s0, s1 = B.four_leg_snapshots()
    book = B.four_leg_book(B.T_THU, shares=shares)
    return attribute(book, s0, s1, config=config), book


def test_four_leg_end_to_end_default_config():
    res, book = _run()
    assert res.methods == ("taylor", "shapley") and res.level == "B" and res.greek_eval == "t0"
    assert_close(res.dt, 1.0 / 365.0, rtol=1e-15)
    legs = _leg_values()
    net, value0, delta = [], [], []
    for pid, (N, v0, v1, d0) in legs.items():
        for m in ("taylor", "shapley"):
            act = res.select(position_id=pid, method=m, role="actual").value[0]
            assert_close(act, N * (v1 - v0), rtol=1e-11, label=pid)
            assert_close(act, LEG_DV[pid], atol=5e-4)
        net.append(N * (v1 - v0)), value0.append(N * v0), delta.append(N * d0)
    assert_close(math.fsum(net), 9.968, atol=5e-4)
    assert_close(math.fsum(value0), 150.31, atol=5e-3)
    assert_close(math.fsum(delta), 37.706, atol=5e-4)
    # Shapley telescopes per position (GP-19 tolerance)
    for pid, (N, v0, v1, _) in legs.items():
        blk = res.select(position_id=pid, method="shapley")
        gap = math.fsum(blk.select(role="explain").value.tolist()) - blk.select(role="actual").value[0]
        assert abs(gap) <= 1e-12 * max(abs(v0), abs(v1)) * abs(N), (pid, gap)
    sh = res.select(position_id="X-SH", method="shapley", role="explain")
    assert_close(math.fsum(sh.value.tolist()), 100.0 * (ST1["S"] - ST0["S"]), rtol=1e-12)
    # Taylor residual for a 1-day move: small relative to the explain (reported)
    report = {}
    for pid in [leg[0] for leg in B.FOUR_LEG_LEGS] + ["X-SH"]:
        blk = res.select(position_id=pid, method="taylor")
        ex = blk.select(role="explain").value
        r = blk.select(role="residual").value[0]
        report[pid] = r
        assert abs(r) <= 1e-2 * math.fsum(np.abs(ex).tolist()), (pid, r)
    tot_r = math.fsum(report.values())
    tot_ex = math.fsum(np.abs(res.select(method="taylor", role="explain").value).tolist())
    assert abs(tot_r) <= 1e-2 * tot_ex
    print(f"\nfour-leg Taylor B residuals (currency): {report}; structure total {tot_r:.6g} vs Σ|explain| "
          f"{tot_ex:.6g}")
    # structure total = leg sum; fund total = structure total (every row is in "4LEG" / "F4")
    for m in res.methods:
        st = res.totals(("structure_id",), method=m, roles=("explain", "residual", "actual"))
        fd = res.totals(("fund_id",), method=m, roles=("explain", "residual", "actual"))
        assert st.index_labels[:, 0].tolist() == ["4LEG"] and fd.index_labels[:, 0].tolist() == ["F4"]
        rows = res.select(method=m, role=("explain", "residual", "actual"))
        for j, comp in enumerate(st.columns):
            vals = rows.value[rows.component == comp]
            ref = math.fsum(vals.tolist())
            scale = max(math.fsum(np.abs(vals).tolist()), 1e-300)
            assert abs(st.values[0, j] - ref) <= 1e-12 * scale, (m, comp)
            assert abs(fd.values[0, fd.columns.index(comp)] - st.values[0, j]) <= 1e-12 * scale
    # the §9.4 identity (no trades, financing not supplied -> 0.0)
    nid = res.diagnostics["nav_identity"]
    assert abs(nid["gap"]) <= 1e-12 * nid["scale"]
    assert_close(nid["delta_nav"], math.fsum(net) + 100.0 * 0.3, rtol=1e-11)
    fin = res.select(component="financing")
    assert fin.value.tolist() == [0.0] and fin.has_flag("financing_not_supplied").all()
    d = explain_diagnostics(res, ExplainThresholds.provisional(1.0))
    assert d.n == 5 and d.n_outliers == 0 and d.n_missing == 0
    assert d.diagnostics["cross_check"]["shapley"]["max_abs_diff"] <= 1e-2


@pytest.mark.parametrize("config", [AttributionConfig(), AttributionConfig(method="stepwise",
                                                                           cross_check=("shapley", "full"))],
                         ids=["taylor+shapley", "stepwise+shapley+full"])
def test_near_zero_net_structure_efficiency(config):
    E = B.four_leg_near_zero_shares()
    assert_close(E, -33.228, atol=5e-4)
    res, book = _run(shares=E, config=config)
    legs = _leg_values()
    S0 = ST0["S"]
    scale = math.fsum(abs(N) * max(abs(v0), abs(v1)) for N, v0, v1, _ in legs.values()) + abs(E) * ST1["S"]
    net = res.totals(("structure_id",), method=config.method, roles=("actual",)).values[0, 0]
    assert abs(net) <= 1e-12 * scale                         # the structure's net P&L is ~0 by construction
    for m in res.methods:
        if m == "taylor":
            continue
        rows = res.select(method=m, structure_id="4LEG")
        comps = math.fsum(rows.select(role="explain").value.tolist())
        full = math.fsum(rows.select(role="actual").value.tolist())
        assert abs(comps - full) <= 1e-12 * scale, (m, comps, full)
    eq = res.select(position_id="X-SH", method=config.method, role="actual").value[0]
    assert_close(eq, E * (ST1["S"] - S0), rtol=1e-12)
