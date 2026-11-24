"""Custodian / accountant mark comparison for ``mark_structure`` (data-gated; plan §4 deferred rule;
SPEC §6.2 validation, §9 research-grade target; Phase 4 interface contract §7, §11, §14).

``test_mark_matches_custodian_marks`` is skipped until a human supplies custodian marks for a chosen
date: the runbook section "Custodian mark comparison" of
``docs/runbooks/ticket_b_reconciliation.md`` (lead) lists every input with units and provenance.
Until then ``INPUTS`` holds None everywhere.

What the human fills (``INPUTS``):
* ``valuation``           valuation date or UTC instant (a date gets 20:00Z, contract S4)
* ``custodian_marks``     per-leg custodian / accountant price per share, role -> USD
                          (deep, buffer_start, buffer_end, cap)
* ``marks_source``, ``marks_timestamp``   where and when the marks were struck
* ``custodian_nav_per_ref_share``         the custodian's fund NAV per reference share, if known
* ``spot``, ``rate``, ``dividend_yield``  the market the custodian used, if known (continuous
                                          ACT/365F rate; continuous dividend yield)
* ``marks_strikes``, ``marks_vols``, ``interpolation``, ``extrapolation``   the vol ladder to mark
                          with (PerLegMarks with a DECLARED interpolator and extrapolation; the
                          deep leg's IV is ill-posed, so the ladder must cover K_d or declare
                          extrapolation)
* ``tol_leg_usd_per_share``, ``tol_nav_bp``   the tolerance proposal (owner decision; proposal
                          <= 0.01 USD per share per leg, or 1 bp of NAV)
* ``provenance``          free text
The structure is Ticket B (OBSERVED legs; L = 739.17 INFERRED, ERRATA DO-11). Reading the
differences: model vs marks (the vol ladder), marks vs inputs (spot, r, q), and the sleeve
convention (D7: the custodian may carry cash without accrual; report the sleeve separately).
It never calibrates r, q or vol to the custodian marks (overfit risk).

Non-skipped companions:
* ``test_custodian_harness_is_collected_and_skipped``: the skip marker and reason exist (a wiring
  test, self-fulfilling by design).
* ``test_wiring_custodian_harness_dry_run_on_synthetic_inputs``: the harness runs end to end on
  synthetic inputs (the F5 market; the "custodian" marks are the oracle's BS prices); no tolerance
  is asserted on real data.

Sources: Phase 4 interface contract §7 (custodian comparison), §11 (runbook section), §14
(data-gated work), §0.3 S4, S13; SPEC §6.2, §9; catalog DO.C09; ERRATA DO-11.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest

from dlab.structures import fixtures as FX
from dlab.structures import mark as MK
from dlab.structures._schema import LEG_ROLES
from dlab.structures.marks import PerLegMarks
from dlab.structures.pricing import BSMarksPricer
from dlab.tests import _p4_oracle as O

SKIP_REASON = "custodian marks not supplied (SPEC §6.2, §9)"

#: the human-supplied record (every value None until supplied; see the module docstring)
INPUTS: dict[str, Any] = {
    "valuation": None,
    "custodian_marks": None,
    "marks_source": None,
    "marks_timestamp": None,
    "custodian_nav_per_ref_share": None,
    "spot": None,
    "rate": None,
    "dividend_yield": None,
    "marks_strikes": None,
    "marks_vols": None,
    "interpolation": None,
    "extrapolation": None,
    "tol_leg_usd_per_share": None,
    "tol_nav_bp": None,
    "provenance": None,
}
_REQUIRED = ("valuation", "custodian_marks", "spot", "rate", "dividend_yield", "marks_strikes",
             "marks_vols", "interpolation", "tol_leg_usd_per_share")


def _require(inputs: Mapping[str, Any]) -> None:
    missing = [k for k in _REQUIRED if inputs.get(k) is None]
    if missing:
        raise ValueError(f"custodian comparison inputs missing: {missing} (see the runbook "
                         "section 'Custodian mark comparison')")


def run_comparison(inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Mark Ticket B at the custodian's date with the supplied market and vol ladder, and compare
    per leg (model price - custodian price, USD per share and USD) and at the NAV level (bp).
    Returns {result, pricer, legs, nav_diff_bp, report}."""
    _require(inputs)
    structure = FX.ticket_b_structure()
    T = structure.remaining_at(inputs["valuation"])
    marks = PerLegMarks(strikes=np.asarray(inputs["marks_strikes"], dtype=float),
                        vols=np.asarray(inputs["marks_vols"], dtype=float),
                        interpolation=inputs["interpolation"],
                        extrapolation=inputs["extrapolation"], name="custodian_ladder")
    pricer = BSMarksPricer(spot=inputs["spot"], r=inputs["rate"], q=inputs["dividend_yield"], T=T,
                           marks=marks, name="custodian_comparison")
    res = MK.mark_structure(structure, pricer, valuation=inputs["valuation"])
    cm = inputs["custodian_marks"]
    n = structure.contracts * O.CONTRACT_MULTIPLIER
    legs = {}
    for row in res.blotter:
        diff = row.price - float(cm[row.role])
        legs[row.role] = {"model": row.price, "custodian": float(cm[row.role]),
                          "diff_per_share": diff, "diff_usd": row.side * diff * n,
                          "vol_input": row.vol_input}
    custodian_package = math.fsum(row.side * float(cm[row.role]) for row in res.blotter)
    nav_cust = inputs.get("custodian_nav_per_ref_share")
    nav_ref = nav_cust if nav_cust is not None else custodian_package + res.sleeve_per_share
    nav_diff_bp = (res.fund_nav_per_ref_share - nav_ref) / nav_ref * 1e4
    lines = [f"custodian comparison at {res.as_of} (T {res.T_years:.6f} y, spot {res.spot})"]
    for role in LEG_ROLES:
        d = legs[role]
        lines.append(f"  {role:12s} model {d['model']:12.6f} custodian {d['custodian']:12.6f} "
                     f"diff {d['diff_per_share']:+.6f} USD/share ({d['diff_usd']:+,.2f} USD)")
    lines.append(f"  package model {res.package_value_share:.6f} custodian "
                 f"{custodian_package:.6f}; sleeve (D7, {res.sleeve_rate_source}) "
                 f"{res.sleeve_per_share:.6f}; NAV diff {nav_diff_bp:+.3f} bp")
    return {"result": res, "pricer": pricer, "legs": legs, "nav_diff_bp": nav_diff_bp,
            "custodian_package": custodian_package, "report": "\n".join(lines)}


@pytest.mark.skip(reason=SKIP_REASON)
@pytest.mark.parametrize("inputs", [INPUTS])
def test_mark_matches_custodian_marks(inputs):
    """Per leg |model - custodian| <= tol_leg_usd_per_share and, when a NAV tolerance is given,
    |NAV diff| <= tol_nav_bp (owner decision on the tolerances)."""
    out = run_comparison(inputs)
    print("\n" + out["report"])
    tol = float(inputs["tol_leg_usd_per_share"])
    for role, d in out["legs"].items():
        assert abs(d["diff_per_share"]) <= tol, (role, d)
    if inputs.get("tol_nav_bp") is not None:
        assert abs(out["nav_diff_bp"]) <= float(inputs["tol_nav_bp"])


def test_custodian_harness_is_collected_and_skipped():
    """Wiring (self-fulfilling by design): the harness carries the skip marker with the contract's
    reason, is parameterized over the single INPUTS record, and every input is still None."""
    marks = test_mark_matches_custodian_marks.pytestmark
    skips = [m for m in marks if m.name == "skip"]
    assert len(skips) == 1
    reason = skips[0].kwargs["reason"]
    assert reason == SKIP_REASON == "custodian marks not supplied (SPEC §6.2, §9)"
    params = [m for m in marks if m.name == "parametrize"]
    assert len(params) == 1 and params[0].args[0] == "inputs"
    assert len(params[0].args[1]) == 1 and params[0].args[1][0] is INPUTS
    assert all(v is None for v in INPUTS.values())
    with pytest.raises(ValueError, match="custodian comparison inputs missing"):
        run_comparison(INPUTS)


def test_wiring_custodian_harness_dry_run_on_synthetic_inputs():
    """Wiring: the harness on SYNTHETIC inputs (the F5 market; a ladder of the F5 skew at the four
    traded strikes, linear in ln K, flat beyond; the "custodian" marks are the oracle BS prices at
    those vols). It runs end to end; the per-leg differences are at the engine-vs-oracle level."""
    T = 307 / 365
    F = O.forward(O.F5["spot"], O.F5["r"], O.F5["q"], T)
    sk = O.F5["skew"]
    K = np.array(O.TICKET_B["strikes"], dtype=float)
    vols = np.array([O.skew(k, sk["atm"], sk["slope"], sk["floor"], F) for k in K])
    cm = {role: O.bs(O.F5["spot"], k, T, O.F5["r"], O.F5["q"], v, cp)
          for role, k, v, cp in zip(LEG_ROLES, K.tolist(), vols.tolist(), O.TICKET_B["rights"])}
    order = np.argsort(K)
    inputs = {**INPUTS, "valuation": "2026-07-18", "custodian_marks": cm,
              "spot": O.F5["spot"], "rate": O.F5["r"], "dividend_yield": O.F5["q"],
              "marks_strikes": K[order].tolist(), "marks_vols": vols[order].tolist(),
              "interpolation": "linear_logk", "extrapolation": "flat",
              "tol_leg_usd_per_share": 0.01, "provenance": "synthetic (dry run)"}
    out = run_comparison(inputs)
    for role, d in out["legs"].items():
        assert abs(d["diff_per_share"]) <= 1e-9, (role, d)
    assert abs(out["nav_diff_bp"]) <= 1e-9
    assert "NAV diff" in out["report"] and "deep" in out["report"]
    print("\n" + out["report"])
