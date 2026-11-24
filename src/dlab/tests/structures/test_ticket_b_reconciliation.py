"""Ticket-B reconciliation harness (catalog DO.C16; Phase 4 interface contract §11): skipped until
the execution-day data is supplied (SPEC §7 Unresolved item 1). The runbook is
``docs/runbooks/ticket_b_reconciliation.md`` (lead).

What is FIXED by the contract (owner decision D6; ERRATA DO-11, DO-24):
* terms ``fixtures.ticket_b_terms(observed_strikes=True)``: strike ratios K_obs / L with
  L = 739.17 (INFERRED), so ratio x L reproduces the traded 7.39 / 739.17 / 665.25 to 1e-12
  (OBSERVED). The spec-ratio terms (7.3917 / 665.253) would build in a systematic plug error of
  -0.0101 at spot 734.53 and -0.0086 at 739.17 under the mock skew (about -0.14 bp of cap, 2.7%
  of the proposed tolerance): avoidable, so not used (pinned below, G34).
* budget m x 734.53 (the reference; contract S1, §15 #1), T = 367/365 by dates (ACT/365F, 20:00Z;
  §15 #9), the default bracket (1.01, 3) x L and xtol.
What the human fills (``INPUTS``; every value None until supplied; units and provenance in the
runbook): the execution spot; the funding rate (continuous ACT/365F); the dividend yield
(continuous) or a note that a discrete schedule was used (not wired in Phase 4); the vols, as
EITHER an IV ladder (``marks_strikes`` / ``marks_vols``: ``PerLegMarks`` with a DECLARED
interpolator and extrapolation) OR, with no ladder, per-leg fill prices (``leg_fills``): the
fills at K_b, K_a, K_c are inverted with ``implied_vol`` (code "ok" required; the deep leg's IV
is not identifiable, S7) into a 3-node ladder, which needs a declared extrapolation because the
deep strike and the bracket lie outside [665.25, 865.49]. In that prices-only mode the cap node
is the realized strike's own fill, so the solve tests the budget identity on the fills; the
report states the ladder source. Also: mid prices for the decomposition; the strike tolerance
(owner decision; proposal 0.05% x L = 0.37, about 5 bp of cap); provenance strings. A refusal of
incomplete inputs names exactly the missing keys (review R3-05).
The body solves with the default bracket and asserts |K_plug - 865.49| <= INPUTS["tol_strike"]. It
reports the target conditionally (cap 17.8291% vs ref, 17.0894% vs L) and a residual
decomposition (mid-vs-fill leg values; marks vs fills at K_a, K_b and K_c). It NEVER calibrates
r, q or vol to hit the plug (overfit risk).

Non-skipped companions:
* ``test_reconciliation_harness_is_collected_and_skipped``: the skip marker and its reason exist
  (a wiring test, self-fulfilling by design).
* ``test_wiring_reconciliation_harness_dry_run_on_mock_inputs``: the harness body on synthetic
  mock inputs pins the G34 observed-strike plug 845.887897 (oracle, 1e-5) and the mid-vs-fill
  package sum with unequal per-leg spreads (-1442 USD, hand arithmetic); the execution-day
  tolerance is not asserted (synthetic data).
* ``test_reconciliation_prices_only_inputs_invert_the_fills`` / ``..._needs_a_declared_
  extrapolation`` / ``test_reconciliation_missing_message_names_only_the_missing_keys``: the
  prices-only mode vs an independent ladder solve, and the input refusals (review R3-05).
* ``test_wiring_runbook_exists_and_covers_every_input``: the runbook exists and covers every
  input of both harnesses, both cap-basis targets and both vol-input modes (review R3-04, R5-15).
* ``test_observed_strike_terms_vs_spec_ratio_plugs``: the observed-strike terms reproduce the
  traded strikes and the plug offsets vs the spec-ratio terms (runtime oracle; G34).

Sources: Phase 4 interface contract §11, §3.2, §0.1 D6, §0.3 S1, S3, S4, §15 #1, #8, #9, #15, #17,
Appendix A G34; SPEC §2.1 (Ticket B), §7 Unresolved 1-3, §9 (reconciliation); catalog DO.C16;
ERRATA DO-11, DO-24.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest

from dlab.structures import fixtures as FX
from dlab.structures import marks as MK
from dlab.structures import pricing as PR
from dlab.structures import roll as RL
from dlab.structures._schema import CONTRACT_MULTIPLIER, LEG_ROLES
from dlab.tests import _p4_oracle as O
from dlab.tests._helpers import assert_close
from dlab.vol.implied import implied_vol

SKIP_REASON = ("execution-day data not supplied (SPEC §7 item 1); see "
               "docs/runbooks/ticket_b_reconciliation.md")

#: the realized Ticket-B cap strike (OBSERVED) and its two cap bases (D6; DO-11)
K_C_OBSERVED = 865.49
TARGET_CAP_VS_REFERENCE = O.TICKET_B_CAP_VS_REFERENCE     # 17.8291% vs 734.53
TARGET_CAP_VS_LEVEL = O.TICKET_B_CAP_VS_LEVEL             # 17.0894% vs 739.17

#: The single input record the human fills (every value None until supplied). Units:
#: execution_spot USD per share; funding_rate and dividend_yield continuous ACT/365F decimals;
#: vols annualized decimals; prices USD per share (one share-equivalent of the leg);
#: tol_strike USD (owner decision; proposal 0.05% x L = 0.37).
INPUTS: dict[str, Any] = {
    "execution_spot": None,     # SPY spot at the fill (provenance: source, timestamp at fill)
    "funding_rate": None,       # continuous ACT/365F rate used for the FLEX legs
    "dividend_yield": None,     # continuous yield; None with dividend_note if a schedule was used
    "dividend_note": None,      # e.g. "desk used a discrete schedule" (not wired in P4, §15 #17)
    "marks_strikes": None,      # strictly increasing strikes of the traded-IV ladder (USD)
    "marks_vols": None,         # traded IVs at those strikes (annualized decimals)
    "interpolation": None,      # "linear_logk" | "pchip_logk" (declared, never implicit)
    "extrapolation": None,      # None (refuse) | "flat" (declared)
    "leg_fills": None,          # {role: fill price per share} for the four LEG_ROLES
    "leg_mids": None,           # {role: mid price per share at the fill time}
    "tol_strike": None,         # |K_plug - 865.49| tolerance in USD (owner decision)
    "provenance": None,         # {field: "source; timestamp"} for every number above
}


# --------------------------------------------------------------------------------------------- #
# the harness body (shared by the skipped test and the dry run)
# --------------------------------------------------------------------------------------------- #
_REQUIRED = ("execution_spot", "funding_rate", "dividend_yield", "interpolation", "tol_strike",
             "provenance")
#: the vol input is EITHER the IV ladder (both keys) OR the per-leg fill prices (contract §11)
_LADDER_KEYS = ("marks_strikes", "marks_vols")
#: prices-only mode: the legs whose fills are inverted into ladder nodes, in strike order
#: (665.25 < 739.17 < 865.49); the deep leg is excluded (its IV is not identifiable, S7)
_FILL_NODE_ROLES = ("buffer_end", "buffer_start", "cap")


def _require(inputs: Mapping[str, Any]) -> str:
    """Refuse incomplete inputs, naming exactly the missing keys; return the ladder source,
    "marks" (IV ladder) or "leg_fills" (prices only)."""
    missing = [k for k in _REQUIRED if inputs.get(k) is None]
    given = [k for k in _LADDER_KEYS if inputs.get(k) is not None]
    if len(given) == len(_LADDER_KEYS):
        source = "marks"
    elif given:                                         # half a ladder: name the other key
        missing += [k for k in _LADDER_KEYS if k not in given]
        source = "marks"
    elif inputs.get("leg_fills") is not None:
        source = "leg_fills"
    else:
        missing += [*_LADDER_KEYS, "leg_fills"]
        source = "none"
    if missing:
        notes = ["see the runbook"]
        if source == "none":
            notes.append("the vols come from an IV ladder (marks strikes and vols) or from the "
                         "per-leg fill prices")
        if "dividend_yield" in missing:
            notes.append("the dividend yield is required as a continuous yield in Phase 4 (a "
                         "discrete schedule is not wired, contract §15 #17)")
        raise ValueError(f"reconciliation inputs missing: {missing} ({'; '.join(notes)})")
    if source == "leg_fills" and inputs.get("extrapolation") is None:
        raise ValueError(
            "prices-only reconciliation needs a declared extrapolation (e.g. 'flat'): the ladder "
            "inverted from the fills spans [665.25, 865.49] only, while the deep strike 7.39 and "
            "the bracket [1.01 L, 3 L] lie outside it")
    return source


def _ladder_from_fills(fills: Mapping[str, Any], spot: float, r: float, q: float,
                       T: float) -> tuple[np.ndarray, np.ndarray]:
    """Prices-only mode: invert the fills at K_b, K_a, K_c (implied_vol code "ok" required)."""
    observed = FX.ticket_b_structure()
    strikes, vols = [], []
    for role in _FILL_NODE_ROLES:
        leg = observed.leg(role)
        iv, info = implied_vol(float(fills[role]), spot, leg.strike, T, r, q, leg.right,
                               return_info=True)
        code = str(np.asarray(info["code"]).reshape(-1)[0])
        sigma = float(np.asarray(iv, dtype=float).reshape(-1)[0])
        if code != "ok" or not math.isfinite(sigma):
            raise ValueError(f"leg_fills[{role!r}] = {fills[role]!r} at K = {leg.strike} does not "
                             f"invert to a well-determined implied vol (implied_vol code "
                             f"{code!r}, sigma {sigma!r}); supply the IV ladder instead")
        strikes.append(float(leg.strike))
        vols.append(sigma)
    return np.asarray(strikes), np.asarray(vols)


def run_reconciliation(inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Solve Ticket B's plug from execution-day inputs (no calibration) and decompose the
    residual. The vols come from the IV ladder (``marks_strikes`` / ``marks_vols``) or, when no
    ladder is given, from the per-leg fills at K_b, K_a, K_c inverted with ``implied_vol`` (the
    "leg_fills" ladder source; contract §11 "per-leg traded IVs ... or per-leg prices"). In the
    prices-only mode the cap node IS the realized strike's fill, so the solve then tests the
    budget identity on the fills rather than an independent vol view. Returns {"result",
    "terms", "pricer", "ladder_source", "residual_strike", "decomposition", "report"}."""
    source = _require(inputs)
    terms = FX.ticket_b_terms(observed_strikes=True)        # 7.39 / 739.17 / 665.25 exactly
    T, clock = terms.term()                                 # 367/365, "dates"
    if source == "marks":
        node_K = np.asarray(inputs["marks_strikes"], dtype=float)
        node_vol = np.asarray(inputs["marks_vols"], dtype=float)
    else:
        node_K, node_vol = _ladder_from_fills(inputs["leg_fills"], inputs["execution_spot"],
                                              inputs["funding_rate"], inputs["dividend_yield"], T)
    marks = MK.PerLegMarks(strikes=node_K, vols=node_vol,
                           interpolation=inputs["interpolation"],
                           extrapolation=inputs["extrapolation"],
                           name=f"ticket_b_traded_ivs_{source}")
    pricer = PR.BSMarksPricer(spot=inputs["execution_spot"], r=inputs["funding_rate"],
                              q=inputs["dividend_yield"], T=T, marks=marks,
                              name="ticket_b_execution_day")
    result = RL.solve_plug(terms, pricer)                    # default bracket and xtol
    s = result.structure
    observed = FX.ticket_b_structure()
    decomposition: dict[str, Any] = {}
    fills, mids = inputs.get("leg_fills"), inputs.get("leg_mids")
    N = s.contracts * CONTRACT_MULTIPLIER
    if fills is not None and mids is not None:
        per_leg = {role: float(fills[role]) - float(mids[role]) for role in LEG_ROLES}
        decomposition["mid_vs_fill_per_share"] = per_leg
        decomposition["mid_vs_fill_package_usd"] = math.fsum(
            side * per_leg[role] * N for role, side in zip(LEG_ROLES, observed.sides.tolist()))
    if fills is not None:
        rows = {}
        for role in ("buffer_start", "buffer_end", "cap"):
            leg = observed.leg(role)
            model = float(pricer.price(leg.strike, leg.right, role=role))
            fill = float(fills[role])
            iv = implied_vol(fill, pricer.spot, leg.strike, T, pricer.r, pricer.q, leg.right)
            iv_fill = float(np.asarray(iv, dtype=float).reshape(-1)[0])
            rows[role] = {"strike": leg.strike, "marks_price": model, "fill": fill,
                          "marks_minus_fill": model - fill,
                          "marks_vol": float(marks(leg.strike)), "fill_iv": iv_fill}
        decomposition["marks_vs_fills"] = rows
    residual = result.plug_strike - K_C_OBSERVED
    lines = [
        "Ticket-B reconciliation (observed-strike terms; budget m x 734.53; T 367/365, clock "
        f"{clock})",
        f"  solved plug {result.plug_strike:.4f} vs realized {K_C_OBSERVED:.2f}: residual "
        f"{residual:+.4f} USD (tolerance {inputs['tol_strike']})",
        f"  cap vs L (primary)  {100.0 * result.cap_vs_level:.4f}% vs target "
        f"{100.0 * TARGET_CAP_VS_LEVEL:.4f}% (L = {s.level})",
        f"  cap vs reference    {100.0 * result.cap_vs_reference:.4f}% vs target "
        f"{100.0 * TARGET_CAP_VS_REFERENCE:.4f}% (ref = {s.reference})",
        f"  vol ladder {source} ({node_K.size} nodes at {node_K.tolist()}; interpolation "
        f"{inputs['interpolation']}, extrapolation {inputs['extrapolation']})"
        + ("; the cap node is the realized strike's own fill, so this tests the budget "
           "identity on the fills" if source == "leg_fills" else ""),
        f"  deep leg check ok {result.deep_leg_ok}; inputs provenance "
        f"{dict(inputs['provenance'])}",
    ]
    for key, value in decomposition.items():
        lines.append(f"  {key}: {value}")
    return {"result": result, "terms": terms, "pricer": pricer, "ladder_source": source,
            "residual_strike": residual, "decomposition": decomposition,
            "report": "\n".join(lines)}


@pytest.mark.skip(reason=SKIP_REASON)
@pytest.mark.parametrize("inputs", [INPUTS], ids=["ticket_b_execution_day"])
def test_ticket_b_plug_reconciles(inputs):
    """|K_plug - 865.49| <= INPUTS["tol_strike"] on the observed-strike terms, the default bracket
    and the human's execution-day inputs; the report states both cap bases and the residual
    decomposition. Never tune r, q or vol to the plug."""
    out = run_reconciliation(inputs)
    print("\n" + out["report"])
    assert abs(out["result"].plug_strike - K_C_OBSERVED) <= float(inputs["tol_strike"])


# --------------------------------------------------------------------------------------------- #
# non-skipped companions
# --------------------------------------------------------------------------------------------- #
def test_reconciliation_harness_is_collected_and_skipped():
    """Wiring (self-fulfilling by design): the harness carries the skip marker with the contract's
    reason, is parameterized over the single INPUTS record, and every input is still None."""
    marks = test_ticket_b_plug_reconciles.pytestmark
    skips = [m for m in marks if m.name == "skip"]
    assert len(skips) == 1
    reason = skips[0].kwargs["reason"]
    assert reason == SKIP_REASON
    assert "execution-day data not supplied (SPEC §7 item 1)" in reason
    assert "docs/runbooks/ticket_b_reconciliation.md" in reason
    params = [m for m in marks if m.name == "parametrize"]
    assert len(params) == 1 and params[0].args[0] == "inputs"
    assert len(params[0].args[1]) == 1 and params[0].args[1][0] is INPUTS
    assert all(v is None for v in INPUTS.values())
    with pytest.raises(ValueError, match="reconciliation inputs missing"):
        run_reconciliation(INPUTS)


#: synthetic dry-run market: the D6 mock at spot 734.53 (oracle skew, F = spot e^{(r-q)T})
_DRY = {"spot": 734.53, "r": 0.042, "q": 0.0118, "T": 367 / 365}
#: unequal per-leg fill-minus-mid spreads (per share), so the package sum depends on every side
_DRY_OFFSETS = {"deep": 0.02, "buffer_start": 0.03, "buffer_end": 0.05, "cap": 0.07}
#: Ticket-B sides in LEG_ROLES order (7.39 C +, 739.17 P +, 665.25 P -, 865.49 C -; SPEC §2.1)
_TICKET_B_SIDES = (1, 1, -1, -1)


def _dry_market():
    """Oracle skew vols and BS fills at the four traded strikes (input construction)."""
    F = O.forward(_DRY["spot"], _DRY["r"], _DRY["q"], _DRY["T"])
    sk = O.MOCK["skew"]
    K = np.array(FX.ticket_b_structure().strikes, dtype=float)
    vols = np.array([O.skew(k, sk["atm"], sk["slope"], sk["floor"], F) for k in K.tolist()])
    fills = {}
    for role, k, v in zip(LEG_ROLES, K.tolist(), vols.tolist()):
        cp = 1 if role in ("deep", "cap") else -1
        fills[role] = O.bs(_DRY["spot"], k, _DRY["T"], _DRY["r"], _DRY["q"], v, cp)
    mids = {role: fills[role] - _DRY_OFFSETS[role] for role in LEG_ROLES}
    return K, vols, fills, mids


def _dry_inputs(**changes):
    K, vols, fills, mids = _dry_market()
    order = np.argsort(K)                                   # ladder nodes strictly increasing
    base = {**INPUTS, "execution_spot": _DRY["spot"], "funding_rate": _DRY["r"],
            "dividend_yield": _DRY["q"], "marks_strikes": K[order].tolist(),
            "marks_vols": vols[order].tolist(),
            "interpolation": "linear_logk", "extrapolation": "flat",
            "leg_fills": fills, "leg_mids": mids,
            "tol_strike": 0.37, "provenance": {"all": "synthetic mock (dry run)"}}
    return {**base, **changes}


def _oracle_ladder_plug(nodes_K, nodes_vol):
    """Independent plug on the observed-strike terms with sigma(K) linear in ln K between the
    ladder nodes and flat beyond (np.interp), BS from the oracle (G34 market)."""
    lk, v = np.log(np.asarray(nodes_K, dtype=float)), np.asarray(nodes_vol, dtype=float)

    def fn(K, cp):
        sig = float(np.interp(math.log(K), lk, v))
        return O.bs(_DRY["spot"], K, _DRY["T"], _DRY["r"], _DRY["q"], sig, cp)
    L = 739.17
    return O.oracle_solve_plug(fn, 734.53, 0.9889, ratios=(7.39 / L, 739.17 / L, 665.25 / L),
                               level=L)


def test_wiring_reconciliation_harness_dry_run_on_mock_inputs():
    """The harness body on SYNTHETIC inputs (the D6 mock market at spot 734.53: r .042, q .0118,
    the oracle mock skew sampled at the four traded strikes, linear in ln K, flat beyond; fills =
    the oracle BS prices; mids below the fills by UNEQUAL spreads .02 / .03 / .05 / .07). The
    ladder is the skew itself between 739.17 and 865.49, so the plug is the G34 observed-strike
    plug 845.887897 (oracle; 1e-5) and the cap 14.4375% vs L. The mid-vs-fill package sum is the
    hand arithmetic (.02 + .03 - .05 - .07) x 206 x 100 = -1442 USD (a flipped side changes it).
    The execution-day tolerance is not asserted (synthetic data)."""
    out = run_reconciliation(_dry_inputs())
    r = out["result"]
    assert out["ladder_source"] == "marks"
    assert_close(r.structure.strikes[:3], (7.39, 739.17, 665.25), rtol=1e-12)
    assert_close(r.budget, 0.9889 * 734.53, rtol=1e-15)
    o = _oracle_ladder_plug(*(_dry_inputs()[k] for k in ("marks_strikes", "marks_vols")))
    assert_close(r.plug_strike, o["plug"], atol=1e-5)
    assert_close(r.cap_vs_level, o["cap_vs_level"], atol=1e-8)
    assert_close(r.plug_strike, O.TICKET_B_OBSERVED_STRIKE_PLUGS[734.53]["observed"], atol=1e-5)
    assert f"{r.plug_strike:.6f}" == "845.887897"
    assert_close(out["residual_strike"], o["plug"] - K_C_OBSERVED, atol=1e-5)
    assert "cap vs L (primary)" in out["report"] and "cap vs reference" in out["report"]
    assert "17.0894%" in out["report"] and "17.8291%" in out["report"]
    dec = out["decomposition"]
    for role in LEG_ROLES:
        assert_close(dec["mid_vs_fill_per_share"][role], _DRY_OFFSETS[role], atol=1e-12)
    want_usd = math.fsum(s * _DRY_OFFSETS[role] for s, role in zip(_TICKET_B_SIDES, LEG_ROLES)) \
        * 206 * 100.0
    assert_close(want_usd, -1442.0, atol=1e-9)
    assert_close(dec["mid_vs_fill_package_usd"], want_usd, atol=1e-6)
    for role, row in dec["marks_vs_fills"].items():
        assert abs(row["marks_minus_fill"]) <= 1e-9, role       # fills are the marks' prices
        assert_close(row["fill_iv"], row["marks_vol"], atol=1e-8)
    print("\n" + out["report"])


def test_reconciliation_prices_only_inputs_invert_the_fills():
    """Contract §11 allows per-leg PRICES instead of an IV ladder (review R3-05): with
    marks_strikes / marks_vols None, the fills at K_b, K_a, K_c are inverted with implied_vol
    (code "ok" required; the deep leg is excluded, S7) into a PerLegMarks ladder with the
    DECLARED interpolation and extrapolation. Expected: the nodes are the oracle skew vols (1e-9)
    and the plug is the oracle solve on that ladder (1e-5 plug, 1e-8 cap). In this mode the cap
    node is the realized strike's own fill, so the plug tests the budget identity on the fills."""
    K, vols, _, _ = _dry_market()
    inputs = _dry_inputs(marks_strikes=None, marks_vols=None)
    out = run_reconciliation(inputs)
    assert out["ladder_source"] == "leg_fills"
    marks = out["pricer"].marks
    assert_close(marks.strikes, (665.25, 739.17, 865.49), rtol=1e-15)
    want_vols = [vols[LEG_ROLES.index(role)] for role in ("buffer_end", "buffer_start", "cap")]
    assert_close(marks.vols, want_vols, atol=1e-9)
    assert marks.interpolation == "linear_logk" and marks.extrapolation == "flat"
    o = _oracle_ladder_plug((665.25, 739.17, 865.49), want_vols)
    r = out["result"]
    assert_close(r.plug_strike, o["plug"], atol=1e-5)
    assert_close(r.cap_vs_level, o["cap_vs_level"], atol=1e-8)
    assert "ladder leg_fills" in out["report"]


def test_reconciliation_prices_only_needs_a_declared_extrapolation():
    """Prices-only mode without a declared extrapolation is refused up front: the deep strike
    7.39 and the bracket [1.01 L, 3 L] lie outside the fill strikes [665.25, 865.49]."""
    with pytest.raises(ValueError, match="extrapolation") as ei:
        run_reconciliation(_dry_inputs(marks_strikes=None, marks_vols=None, extrapolation=None))
    assert "reconciliation inputs missing" not in str(ei.value)


@pytest.mark.parametrize("missing,dividend_note", [
    (("marks_strikes", "marks_vols", "leg_fills"), False),
    (("dividend_yield",), True),
    (("tol_strike", "provenance"), False),
])
def test_reconciliation_missing_message_names_only_the_missing_keys(missing, dividend_note):
    """The refusal names exactly the missing keys; the dividend-yield note appears only when the
    dividend yield is among them (review R3-05)."""
    with pytest.raises(ValueError, match="reconciliation inputs missing") as ei:
        run_reconciliation(_dry_inputs(**dict.fromkeys(missing)))
    msg = str(ei.value)
    for key in INPUTS:
        assert (f"'{key}'" in msg) == (key in missing), (key, msg)
    assert ("dividend yield is required" in msg) is dividend_note


def test_wiring_runbook_exists_and_covers_every_input():
    """Wiring (review R3-04, R5-15): the runbook the skip reason points to exists, names every
    INPUTS key, states both cap-basis targets, describes both vol-input modes and carries the
    "Custodian mark comparison" section naming that harness and all of its inputs (contract
    §11)."""
    import pathlib

    import dlab
    repo = pathlib.Path(dlab.__file__).resolve().parents[2]
    path = repo / SKIP_REASON.rsplit("see ", 1)[1]
    assert path.is_file(), f"runbook missing: {path}"
    text = path.read_text(encoding="utf-8")
    missing = [key for key in INPUTS if key not in text]
    assert not missing, f"runbook does not name the inputs {missing}"
    assert "17.8291" in text and "17.0894" in text
    assert "test_mark_matches_custodian_marks" in text
    # the custodian section (contract §11): its heading and every input of that harness
    from dlab.tests.structures import test_custodian_mark_comparison as CU
    assert "## Custodian mark comparison" in text
    missing = [key for key in CU.INPUTS if key not in text]
    assert not missing, f"runbook custodian section does not name the inputs {missing}"
    # both vol-input modes of this harness (IV ladder, or prices only with inversion)
    assert "prices-only" in text and "implied_vol" in text


@pytest.mark.parametrize("spot", [734.53, 739.17])
def test_observed_strike_terms_vs_spec_ratio_plugs(spot):
    """G34: the observed-strike terms reproduce 7.39 / 739.17 / 665.25 (rtol 1e-12) and, under the
    D6 mock, solve to 845.887897 (734.53) / 836.462118 (739.17), vs 845.898031 / 836.470693 on
    the spec-ratio terms: a systematic -0.0101 / -0.0086 (about -0.14 bp of cap) that the harness
    avoids. Runtime oracle, 1e-5 in plug and 1e-8 in cap."""
    obs = FX.ticket_b_terms(observed_strikes=True)
    assert_close([leg.strike for leg in obs.fixed_legs()], (7.39, 739.17, 665.25), rtol=1e-12)
    pricer = FX.ticket_b_d6_pricer(spot)
    r_obs = RL.solve_plug(obs, pricer)
    r_spec = RL.solve_plug(FX.ticket_b_terms(), pricer)
    L, ref, m = 739.17, 734.53, 0.9889
    T_b = 367 / 365
    F = O.forward(spot, 0.042, 0.0118, T_b)
    sk = O.MOCK["skew"]

    def fn(K, cp):
        return O.bs(spot, K, T_b, 0.042, 0.0118,
                    O.skew(K, sk["atm"], sk["slope"], sk["floor"], F), cp)

    o_obs = O.oracle_solve_plug(fn, ref, m, ratios=(7.39 / L, 739.17 / L, 665.25 / L), level=L)
    o_spec = O.oracle_solve_plug(fn, ref, m, level=L)
    assert_close(r_obs.plug_strike, o_obs["plug"], atol=1e-5)
    assert_close(r_obs.cap_vs_level, o_obs["cap_vs_level"], atol=1e-8)
    assert_close(r_spec.plug_strike, o_spec["plug"], atol=1e-5)
    want = O.TICKET_B_OBSERVED_STRIKE_PLUGS[spot]
    assert_close(o_obs["plug"], want["observed"], atol=1e-8)
    assert_close(o_spec["plug"], want["spec_ratio"], atol=1e-8)
    offset = r_obs.plug_strike - r_spec.plug_strike
    assert_close(offset, want["observed"] - want["spec_ratio"], atol=2e-5)
    assert f"{offset:.4f}" == {734.53: "-0.0101", 739.17: "-0.0086"}[spot]
    dcap_bp = (r_obs.cap_vs_level - r_spec.cap_vs_level) * 1e4
    assert_close(dcap_bp, (want["observed"] - want["spec_ratio"]) / L * 1e4, atol=1e-3)
    if spot == 734.53:
        assert f"{dcap_bp:.2f}" == "-0.14"
