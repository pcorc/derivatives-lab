PAIRS = [
("""class LadderArbitrageError(StructureError):          # .check_id ("B3.call_lower" | "B6.call_monotone" | "B7.call_upper" |
    ...                                               #   "B10.call_convex" | "B11.call_slope" | "interp.convexity" |
                                                      #   "interp.slope" | "interp.monotone"), .at_K, .magnitude, .tol, .report""",
 """class LadderArbitrageError(StructureError):          # .check_id ("B3.call_lower" | "B6.call_monotone" | "B7.call_upper" |
    ...                                               #   "B10.call_convex" | "B11.call_slope" | "interp.slope" |
                                                      #   "interp.convexity" | "interp.monotone"), .at_K, .magnitude, .tol,
                                                      #   .report: EVERY failure (check_id, interval, K, magnitude, tol);
                                                      #   .check_id = the first failure in the QL3 precedence (node battery,
                                                      #   then interp.slope, interp.convexity, interp.monotone)"""),
("""    # measures {strikes, calls: ("traded",); interpolated: ("Q-model-free",)}, units, diagnostics""",
 """    # measures {strikes, calls: ("traded",); interpolated: ("Q-model-free",)}, model_id "quote_ladder:pchip", units,
    # diagnostics (ladder_size, interp_report: every interval's f''h^2 / f' extremes)"""),
("""    # attributes: name, kind "quotes", spot, r, q, T (the ladder's at construction), measure, model_id (QL5), vega_kind
    # "sigma", vol_basis "bs_iv", has_marks True, deep_leg_tol DEEP_LEG_ATOL, strike_range (K_min, K_max), quote_state (bool)""",
 """    # attributes: name, kind "quotes", spot, r, q, T (the ladder's at construction), measure
    # "Q-model:quote_ladder_sticky_strike" and model_id "quote_ladder:pchip:sticky_strike" at every state (QL5), vega_kind
    # "sigma", vol_basis "bs_iv", has_marks True, deep_leg_tol DEEP_LEG_ATOL, strike_range (K_min, K_max), quote_state (bool)"""),
("""    def pricer_spec(self) -> PricerSpec: ...          # callable over greeks.bsm.price; measure / model_id of this instance; "bs_iv\"""",
 """    def pricer_spec(self) -> PricerSpec: ...          # callable over greeks.bsm.price at sigma_L; measure
                                                      #   "Q-model:quote_ladder_sticky_strike", model_id
                                                      #   "quote_ladder:pchip:sticky_strike" at every state; "bs_iv\""""),
("""Interpolant check (exact): on [x_i, x_{i+1}] with h_i, secant d_i and node derivatives m_i, the cubic Hermite has
f''(x_i⁺) = (6d_i − 4m_i − 2m_{i+1})/h_i, f''(x_{i+1}⁻) = (−6d_i + 2m_i + 4m_{i+1})/h_i (f'' linear, so the ends bound it) and
f' quadratic (ends and vertex). Refuse with `interp.convexity` when min_i f''·h_i² < −tol_i, `interp.slope` when f' <
−e^{−rT} − tol_i/h_i, `interp.monotone` when f' > tol_i/h_i; tol_i = max(1e-6·S, ½·max half-spread of the interval's
two nodes). A dense-grid confirmation (≥ 20 points per interval) is recorded in diagnostics only. Greeks (opt-in) are BS
sticky-strike Greeks at σ_L [H] under the pricer label.""",
 """Interpolant check (exact): on [x_i, x_{i+1}] with h_i, secant d_i and node derivatives m_i, the cubic Hermite has
f''(x_i⁺) = (6d_i − 4m_i − 2m_{i+1})/h_i, f''(x_{i+1}⁻) = (−6d_i + 2m_i + 4m_{i+1})/h_i (f'' linear, so the ends bound it) and
f' quadratic (ends and vertex). Failures: `interp.slope` when f' < −e^{−rT} − tol_i/h_i, `interp.convexity` when
f''·h_i² < −tol_i, `interp.monotone` when f' > tol_i/h_i; tol_i = max(1e-6·S, ½·max half-spread of the interval's two
nodes). Every interval is checked and every failure goes into `.report`; the raised `check_id` follows the QL3
precedence (slope, then convexity, then monotone, after the node battery). A dense-grid confirmation (≥ 20 points per
interval) is recorded in diagnostics only. Greeks (opt-in) are BS sticky-strike Greeks at σ_L [H] under the pricer's
sticky-strike label (QL5). Identifier names avoid the structures hygiene bans (`n_nodes`, `u_max`): use `ladder_size`."""),
("""  highest quoted strike (no extrapolation)")`; the S6 400-point grid runs on the in-range bracket; fixed legs outside the
  range raise ValueError naming the role; diagnostics record ladder name, number of nodes, range, interpolant-check
  results and deep_put_bounds.""",
 """  highest quoted strike (no extrapolation)")`; the S6 400-point grid runs on the in-range bracket; fixed legs outside the
  range raise ValueError naming the role; diagnostics record ladder name, `"ladder_size"` (a dict key; the identifier
  `n_nodes` is banned by `test_structures_hygiene.py`), range, interpolant-check results and deep_put_bounds."""),
("""| G15 node refusal | +3.0 at K 819.918 → `LadderArbitrageError` `B10.call_convex`, magnitude 0.0546544296; C(1.20 L) = C(1.15 L) + 0.5 → `B6.call_monotone` 0.0134159757; clean 5% and 10% ladders pass the node battery | rtol 1e-9 |""",
 """| G15 node refusal | +3.0 at K 819.918 → `LadderArbitrageError` `B10.call_convex`; C(1.20 L) = C(1.15 L) + 0.5 → `B6.call_monotone`; each with severity "ERROR" and a magnitude of the violating sign; magnitudes vs `_p6_oracle.econ.node_violation` (the ME-11 λ-form, re-implemented) at rtol 1e-9 when the lead ports it at G0-greeks. The reader's 0.0546544296 / 0.0134159757 are **Measured** outputs of Phase 5's `check_chain` (still in review), not oracle values: re-checked at G0 and never asserted from this contract; clean 5% and 10% ladders pass the node battery | exact / rtol 1e-9 |"""),
("""| G17 slope refusal (DO-28) | 0.6–1.5 L step 0.1: `interp.slope`, m₀ −0.964713 vs −0.958870 (excess −5.843101e-3); 0.4–1.5 L step 0.2 −1.261260e-2; 0.7–1.5 L step 0.1 passes | rtol 1e-6 |""",
 """| G17 slope refusal (DO-28) | mock 0.6–1.5 L step 0.1: raised `check_id` `interp.slope` (precedence), m₀ −0.964713 vs −0.958870 (excess −5.843101e-3), and `.report` **also** lists `interp.convexity` (min f''h² −1.960209 at 0.7 L); 0.4–1.5 L step 0.2: `interp.slope` −1.261260e-2, report also convexity (−33.65879 at 0.8 L); the 0.7–1.5 L step 0.1 ladder has no slope breach (it is G16's convexity case) | rtol 1e-6 |
| G17b slope-only refusal | constructed convex ladder K = [100, 200, 300], C = [300, 205, 175], S 380, r .042, q 0, T 1 (node battery clean; secants −0.95 / −0.30 vs −e^{−rT} = −0.958870): PCHIP m = (−1.275, −0.456, 0), min f'' +2.4e-4 → `interp.slope` raised and the **only** entry in `.report` (excess −0.316130) | rtol 1e-6 |"""),
("""| Book path and labels | `pricer_spec()` Book path reproduces the adapter prices (|diff| ≤ 1e-12·S) and passes the bridge label check; quote state "Q-model-free" / "quote_ladder:pchip", after `with_market` "Q-model:quote_ladder_sticky_strike"; both validate | exact |""",
 """| Book path and labels | `pricer_spec()` Book path reproduces the adapter prices at the quote state (|diff| ≤ 1e-12·S) and passes the bridge label check; `pricer_spec().measure`, `LadderPricer.measure`, `RollResult.measure` and the blotter label are all "Q-model:quote_ladder_sticky_strike" / "quote_ladder:pchip:sticky_strike" at the quote state **and** after `with_market` (QL5); `diagnostics["quote_state"]` True then False; `QuoteLadder.measures["interpolated"] == ("Q-model-free",)`; an `exposure.scenarios` grid through `structure_policy(pricer)` carries the sticky-strike label in every bumped cell | exact |
| `QuoteLadder.from_snapshot` [X] | a synthetic `OptionChainSnapshot` (`data.synthetic.bs_chain` at the mock skew, one expiry) gives a ladder whose nodes equal the call mids and whose `call_bid` / `call_ask` are kept; an expiry not in the snapshot raises naming `expiry` | exact |"""),
("""node-clean 10% ladder is refused by `interp.convexity`; (e) a
node-clean 0.6–1.5 L step-0.1 ladder is refused by `interp.slope`; (f) extrapolation and an out-of-range bracket raise.""",
 """node-clean 10% ladder is refused by `interp.convexity`; (e) a
node-clean 0.6–1.5 L step-0.1 ladder is refused with `check_id` `interp.slope` and a report that also lists
`interp.convexity`, and the G17b convex ladder is refused by `interp.slope` alone; (f) extrapolation and an
out-of-range bracket raise."""),
("""- `infra/test_p4_imports.py`: `INIT_ORDER` gains `"ladder"` after `"pricing"`; `EXPORTS["ladder"] = ("QuoteLadder",
  "LadderPricer", "LadderArbitrageError")`; `structures/__init__.py` imports `ladder` in that position and extends
  `__all__`.""",
 """- `infra/test_p4_imports.py` and `structures/__init__.py`: nothing left to do, because the `ladder` entry,
  `EXPORTS["ladder"]` and the package import landed with the G0 stub (§1.2). B9's real `ladder.py` keeps the same
  `__all__`.
- Stale Phase 4 docstrings (lead, text only): `structures/_schema.py` line 13 ("`"quotes"` (reserved for the Phase 6
  LadderPricer)" → "used by `structures.ladder.LadderPricer`") and `structures/marks.py` lines 31–32 ("catalog DO.C03's
  QuoteLadder is plan Phase 6" → "QuoteLadder lives in `structures.ladder` (Phase 6)")."""),
]
