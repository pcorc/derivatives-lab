"""Self-test of the Phase 7 box-rate oracle ``dlab.tests._p7_oracle.rates`` (sub-gate G0-rates;
contract §1.4).

The oracle is the golden source of B7 (``dlab.rates.box_spreads``), so it is validated here without
reference to any library code it will judge:

1. independence: it imports only numpy / scipy / stdlib (an AST scan; §1.4 allows
   ``dlab.tests.oracles.heston_lewis``, ``dlab.tests._p5_oracle`` and ``dlab.tests._helpers`` and this
   module uses none of them);
2. two transcriptions agree: the cancellation-free conventions against the readers' direct forms and
   against 50-digit ``decimal`` arithmetic; own BS legs against ``_p5_oracle.bs``; own CRR against
   ``_p5_oracle.crr`` and against the readers' per-step power form; τ from integer microseconds against
   stdlib ``datetime``; the log-linear curve against hand interpolation;
3. closed forms and limits: the payoff identity (BX-G10), −2 ln .975 / −2 ln .976 (BX-G1), the box round
   trip off a flat curve (BX-G4, the §1.4 row: atol 1e-13 on the rate at tenors ≥ 30 d), lattice parity
   (a European CRR box is D e^{−rT}), CRR → BS at O(1/n), the exact τ-error arithmetic, HP-29 round trips,
   the reference waterfall on hand cases (tiers, weights, staleness, point-in-time, pairs, flags);
4. the golden index: every id has a label, its ERRATA ids exist in specs/ERRATA.md, every stored value is
   recomputed from the oracle's functions (rtol ≥ 1e-11 across venvs), and the contract's printed digits
   agree at their own printed precision (documentation only).

Measured runtimes (numpy 2.5.5 / scipy 1.18.1, laptop under load): the CRR-4000 American box 0.6–2.2 s
per case (two contract cases non-slow, four reader cases @slow); everything else < 0.5 s.

Sources: Phase 7 interface contract §0.3 BX1–BX9, §1.4, §8.2, Appendix A (BX-G1 … BX-G10), Appendix B
(``box_volswap_cv/g_box.py``, ``g_box2.py``; ``critic/c_box.py``; ``critic2/t_box_prec.py``); ERRATA HP-10,
HP-15, HP-29.
"""
from __future__ import annotations

import ast
import datetime as dt
import math
import pathlib
import re
import sys
from decimal import Decimal, getcontext

import numpy as np
import pytest

from dlab.tests import _p5_oracle as P5
from dlab.tests._helpers import assert_close, loglog_slope
from dlab.tests._p7_oracle import rates as O

REPO = pathlib.Path(__file__).resolve().parents[4]
G = O.GOLDENS
#: stored full-precision constants compared on the other venv (contract §1.4: at least rel 1e-11)
XV = 1e-11
EPS = np.finfo(float).eps


# --------------------------------------------------------------------------------------------- #
# 1. independence
# --------------------------------------------------------------------------------------------- #
ALLOWED_DLAB = {"dlab.tests.oracles.heston_lewis", "dlab.tests._p5_oracle", "dlab.tests._helpers"}


def _imports(source: str) -> set[str]:
    """Every imported module; ``from X import Y`` contributes ``X.Y`` for dlab bases; relative imports
    keep their dots."""
    mods: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = ("." * node.level) + (node.module or "")
            if node.level or not base.startswith("dlab"):
                mods.add(base)
            else:
                mods.update(f"{base}.{a.name}" for a in node.names)
    return mods


def _bad_imports(source: str) -> list[str]:
    bad = []
    for name in _imports(source):
        top = name.split(".")[0]
        if name in ALLOWED_DLAB or top in ("numpy", "scipy", "__future__"):
            continue
        if top and top in sys.stdlib_module_names:
            continue
        bad.append(name)
    return sorted(bad)


def test_import_scanner_flags_dlab_and_relative_imports():
    src = ("import math\nimport numpy as np\nfrom scipy import special\nfrom dlab.core import curves\n"
           "from . import surface\nfrom .heston import cf\nimport dlab.rates.box_spreads\n"
           "from dlab.tests import _p5_oracle\nfrom dlab.tests import _p6_oracle\n"
           "import dlab.tests._helpers as H\nimport pandas\n")
    assert _bad_imports(src) == [".", ".heston", "dlab.core.curves", "dlab.rates.box_spreads",
                                 "dlab.tests._p6_oracle", "pandas"]


def test_oracle_imports_only_numpy_scipy_stdlib():
    source = pathlib.Path(O.__file__).read_text(encoding="utf-8")
    bad = _bad_imports(source)
    assert not bad, f"_p7_oracle/rates.py imports {bad}"
    assert not any(m.startswith("dlab") for m in _imports(source))
    assert "numpy" in _imports(source)                               # the scan saw the imports


# --------------------------------------------------------------------------------------------- #
# 2. payoff identity and the rate kernel (BX-G10, BX-G1, BX-G5)
# --------------------------------------------------------------------------------------------- #
def test_bx_g10_payoff_identity():
    g = G["BX-G10"]
    K1, K2 = g.setup["K1"], g.setup["K2"]
    S = np.linspace(0.0, 400.0, 400001)
    err = np.abs(O.box_payoff(S, K1, K2) - (K2 - K1))
    assert_close(err, 0.0, atol=1e-12 * (K2 - K1), label="payoff = D")
    assert_close(err.max(), g.values["max_abs_err_measured"], atol=1e-13, label="measured")
    # the identity holds at the kinks exactly in exact arithmetic
    assert_close(O.box_payoff([K1, K2, 0.0], K1, K2), K2 - K1, rtol=1e-15, label="kinks")


def test_bx_g1_two_sided_rates_and_display_conversion():
    g = G["BX-G1"]
    s, v = g.setup, g.values
    rb, rl = O.box_rate(s["bid"], s["D"], s["tau"]), O.box_rate(s["ask"], s["D"], s["tau"])
    assert_close(rb, v["borrow"], rtol=XV, label="borrow")
    assert_close(rl, v["lend"], rtol=XV, label="lend")
    assert_close(rb, -2.0 * math.log(0.975), rtol=1e-14, label="-2 ln .975")
    assert_close(rl, -2.0 * math.log(0.976), rtol=1e-14, label="-2 ln .976")
    assert_close(rb - rl, v["width"], rtol=1e-10, label="width")
    for side, B in (("borrow", s["bid"]), ("lend", s["ask"])):
        disp = O.convert_rate(v[side], s["tau"], "continuous", "simple_act360")
        assert_close(disp, v[f"{side}_simple_act360"], rtol=XV, label=f"{side} ACT/360")
        # (D/B - 1) 360 / 182.5 directly from the price
        assert_close(disp, (s["D"] / B - 1.0) * 360.0 / 182.5, rtol=1e-12, label=f"{side} direct")


def test_borrow_at_least_lend_on_random_valid_quotes():
    rng = np.random.default_rng(20261126)
    D = rng.uniform(1.0, 100.0, 2000)
    tau = rng.uniform(1.0 / 365, 3.0, 2000)
    bid = D * rng.uniform(0.85, 1.02, 2000)
    ask = bid + rng.uniform(0.0, 0.05, 2000) * D
    assert np.all(O.box_rate(bid, D, tau) >= O.box_rate(ask, D, tau))


def test_box_rate_nan_policy_and_round_trip():
    assert math.isnan(O.box_rate(math.nan, 20.0, 0.5))
    assert math.isnan(O.box_rate(-1.0, 20.0, 0.5))
    assert math.isnan(O.box_rate(0.0, 20.0, 0.5))
    assert math.isnan(O.box_rate(math.inf, 20.0, 0.5))
    r = np.array([-0.02, -0.005, 0.0, 0.01, 0.05, 0.2])
    assert_close(O.box_rate(O.box_price(r, 20.0, 0.75), 20.0, 0.75), r, atol=1e-15, label="round trip")


def test_bx_g5_nonpositive_rates():
    g = G["BX-G5"]
    v = g.values
    D, tau = g.setup["D"], g.setup["tau"]
    assert_close(O.box_rate(20.05, D, tau), v["r_20.05"], rtol=XV, label="B 20.05")
    assert_close(O.box_rate(20.05, D, tau), -2.0 * math.log(20.05 / 20.0), rtol=1e-14, label="closed form")
    assert_close(O.box_rate(20.0, D, tau), 0.0, atol=1e-300, label="B = D")
    assert_close(O.box_rate(19.999, D, tau), v["r_19.999"], rtol=XV, label="B 19.999")
    # ln(B/D) of a ratio 1 - 5e-5 carries eps / 5e-5 = 4.4e-12 relative rounding (the kernel's formula)
    assert_close(O.box_rate(19.999, D, tau), -2.0 * math.log1p(-0.00005), rtol=1e-11, label="log1p form")
    assert_close(O.box_price(-0.005, D, tau), v["B_at_-0.005"], rtol=XV, label="B at -0.5%")
    assert O.box_price(-0.005, D, tau) > D
    assert_close(O.box_rate(v["B_at_-0.005"], D, tau), -0.005, atol=1e-15, label="r -0.5% round trip")


# --------------------------------------------------------------------------------------------- #
# 3. conventions (BX-G2)
# --------------------------------------------------------------------------------------------- #
def _decimal_convert(r: float, days: int, to: str) -> float:
    """50-digit decimal re-quote of a continuous rate (exact definitions)."""
    getcontext().prec = 50
    tau = Decimal(days) / Decimal(365)
    inv_df = (Decimal(repr(r)) * tau).exp()                         # 1/DF
    if to == "simple_act360":
        return float((inv_df - 1) * Decimal(360) / Decimal(days))
    if to == "simple_act365":
        return float((inv_df - 1) / tau)
    if to == "annual":
        return float((inv_df.ln() / tau).exp() - 1)
    return float(2 * ((inv_df.ln() / (2 * tau)).exp() - 1))


@pytest.mark.parametrize("to", ["simple_act360", "simple_act365", "annual", "semiannual"])
@pytest.mark.parametrize("days", O._TENOR_DAYS)
def test_bx_g2_conventions_three_ways(to, days):
    g = G["BX-G2"]
    tau = days / 365.0
    x = O.convert_rate(0.05, tau, "continuous", to)
    assert_close(x, _decimal_convert(0.05, days, to), rtol=1e-13, label=f"{to} {days} decimal")
    assert_close(x, O.convert_rate_direct(0.05, tau, to), rtol=1e-12, label=f"{to} {days} direct")
    key = (to, days)
    if key in g.values:
        assert_close(x, g.values[key], rtol=XV, label=f"{to} {days} stored")
    # round trip back to continuous, and DF agreement
    assert_close(O.convert_rate(x, tau, to, "continuous"), 0.05, rtol=1e-13, label="round trip")
    assert_close(O.rate_to_df(x, tau, to), math.exp(-0.05 * tau), rtol=1e-15, label="same DF")
    assert_close(O.df_to_rate(math.exp(-0.05 * tau), tau, to), x, rtol=1e-13, label="df_to_rate")


def test_bx_g2_tenor_independence_and_bey_alias():
    for days in O._TENOR_DAYS:
        tau = days / 365.0
        assert_close(O.convert_rate(0.05, tau, "continuous", "annual"), math.expm1(0.05), rtol=1e-13,
                     label="annual")
        assert_close(O.convert_rate(0.05, tau, "continuous", "semiannual"), 2.0 * math.expm1(0.025),
                     rtol=1e-13, label="semiannual")
        assert_close(O.convert_rate(0.05, tau, "continuous", "bey"),
                     O.convert_rate(0.05, tau, "continuous", "semiannual"), rtol=1e-15, label="bey")
    with pytest.raises(ValueError, match="convention"):
        O.convert_rate(0.05, 0.5, "continuous", "act/act")


# --------------------------------------------------------------------------------------------- #
# 4. τ between the cash-flow instants (BX-G3)
# --------------------------------------------------------------------------------------------- #
def test_tau_between_matches_stdlib_datetime():
    pairs = [("2026-11-18T21:00", "2026-12-18T14:30"), ("2026-01-02T21:00:00.000001", "2027-01-02T21:00"),
             ("2026-03-02T00:00", "2026-03-27T00:00"), ("2024-02-28T09:30", "2024-03-01T16:00")]
    for a, b in pairs:
        ref = (dt.datetime.fromisoformat(b) - dt.datetime.fromisoformat(a)).total_seconds() / 86400 / 365
        assert_close(O.tau_between(O.instant(a), O.instant(b)), ref, rtol=1e-15, label=f"{a} -> {b}")


def test_bx_g3_instants_and_calendar():
    I = O.bx_g3_instants()
    a = I["am_pm"]
    assert_close(O.tau_between(a["premium"], a["payoff_pm"]) * 365.0, 30.0, rtol=1e-15, label="PM 30 d")
    assert_close((O.tau_between(a["premium"], a["payoff_pm"]) - O.tau_between(a["premium"], a["payoff_am"]))
                 * 365.0 * 24.0, 6.5, rtol=1e-12, label="AM-PM 6.5 h")
    t = I["t_plus_1"]
    assert_close(O.tau_between(t["trade"], t["payoff"]) * 365.0, 30.0, rtol=1e-15, label="trade 30 d")
    assert_close(O.tau_between(t["premium"], t["payoff"]) * 365.0, 29.0, rtol=1e-14, label="premium 29 d")
    w = I["weekend"]
    days = [dt.date.fromisoformat(str(w[k])[:10]) for k in ("trade", "expiry", "premium", "payoff_cash")]
    assert [d.weekday() for d in days] == [0, 4, 1, 0]                 # Mon, Fri, Tue, Mon
    assert_close(O.tau_between(w["premium"], w["payoff_cash"]) - O.tau_between(w["trade"], w["expiry"]),
                 2.0 / 365.0, rtol=1e-13, label="cash-flow tau = instant tau + 2 d")


def test_bx_g3_tau_errors_exact_and_through_the_price():
    g = G["BX-G3"]
    v = g.values
    I = O.bx_g3_instants()
    tb = O.tau_between
    a, t, w = I["am_pm"], I["t_plus_1"], I["weekend"]
    cases = {
        "read_29d": (30 / 365, 29 / 365), "read_31d": (30 / 365, 31 / 365),
        "am_vs_pm": (tb(a["premium"], a["payoff_am"]), tb(a["premium"], a["payoff_pm"])),
        "t_plus_1": (tb(t["premium"], t["payoff"]), tb(t["trade"], t["payoff"])),
        "weekend_28_30": (28 / 365, 30 / 365),
        "weekend_calendar": (tb(w["trade"], w["expiry"]), tb(w["premium"], w["payoff_cash"])),
    }
    exact = {"read_29d": 0.05 / 29, "read_31d": -0.05 / 31, "am_vs_pm": -0.05 * 6.5 / 720,
             "t_plus_1": -0.05 / 30, "weekend_28_30": -0.05 / 15, "weekend_calendar": -0.1 / 27}
    for k, (t_true, t_read) in cases.items():
        e = O.tau_misread_error(0.05, t_true, t_read)
        assert_close(e, v[k], rtol=XV, label=f"{k} stored")
        assert_close(e, exact[k], rtol=1e-12, label=f"{k} rational")
        # rate = ln(D/B)/tau: 1-2 eps in B/D become eps/tau (2.8e-15 at 29 d); measured 3.3e-15 (CI 3.2e-15)
        assert_close(O.box_misread_rate(0.05, 20.0, t_true, t_read) - 0.05, e, atol=4.0 * EPS / t_read,
                     label=f"{k} price")
    # reading with the true cash-flow tau recovers the rate (both instants set): "exactly" up to the
    # same eps / tau round-off of the log round trip (measured 3.3e-15 at 29 d)
    t_cf = tb(t["premium"], t["payoff"])
    assert_close(O.box_misread_rate(0.05, 20.0, t_cf, t_cf), 0.05, atol=4.0 * EPS / t_cf, label="instants set")


# --------------------------------------------------------------------------------------------- #
# 5. legs, assembly and the synthetic round trip (BX-G4, BX-G9)
# --------------------------------------------------------------------------------------------- #
def test_bs_legs_match_p5_oracle():
    K = np.array([50.0, 90.0, 100.0, 110.0, 150.0])
    for right in ("call", "put"):
        for T in (1 / 365, 0.5, 2.0):
            assert_close(O.bs_price(100.0, K, T, 0.045, 0.015, 0.2, right),
                         P5.bs(100.0, K, T, 0.045, 0.2, 0.015, right), atol=1e-13, rtol=1e-13,
                         label=f"{right} T {T}")


def test_bx_g4_legs_package_and_spread_rates():
    g = G["BX-G4"]
    s, v = g.setup, g.values
    b = O.leg_combined_box(s["S"], s["K1"], s["K2"], s["tau"], s["r"], s["q"], s["sigma"], s["half_spread"])
    for k in ("C1", "C2", "P1", "P2", "mid", "bid", "ask", "rate_borrow", "rate_lend"):
        assert_close(b[k], v[k], rtol=XV, label=k)
    D = s["K2"] - s["K1"]
    assert_close(b["mid"], D * math.exp(-s["r"] * s["tau"]), rtol=1e-14, label="mid = D e^{-r tau}")
    assert_close(b["mid_legs"], b["mid"], rtol=1e-15, label="mid from leg mids")
    assert_close(b["ask"] - b["mid"], 4 * s["half_spread"], rtol=1e-12, label="ask = mid + 4h")
    assert_close(b["mid"] - b["bid"], 4 * s["half_spread"], rtol=1e-12, label="bid = mid - 4h")
    assert_close(b["rate_lend"], -math.log(b["ask"] / D) / s["tau"], rtol=1e-14, label="lend from ask")
    # q and sigma independence
    mid_q = O.leg_combined_box(s["S"], s["K1"], s["K2"], s["tau"], s["r"], s["q_alt"], s["sigma"])["mid"]
    assert_close(mid_q, v["mid_q5"], rtol=XV, label="mid q 5%")
    assert_close(mid_q, b["mid"], atol=1e-12, label="q-independent")
    for sig in (0.05, 0.6):
        assert_close(O.leg_combined_box(s["S"], s["K1"], s["K2"], s["tau"], s["r"], s["q"], sig)["mid"],
                     b["mid"], atol=1e-12, label=f"sigma {sig}")


def test_box_package_from_legs_rule():
    """BX3: ask = C1a − C2b − P1b + P2a, bid = C1b − C2a − P1a + P2b, mid from the leg mids."""
    legs = (3.0, 3.2, 1.0, 1.1, 0.5, 0.55, 2.0, 2.3)              # c1b c1a c2b c2a p1b p1a p2b p2a
    bid, ask, mid = O.box_package_from_legs(*legs)
    assert_close(ask, 3.2 - 1.0 - 0.5 + 2.3, rtol=1e-15, label="ask")
    assert_close(bid, 3.0 - 1.1 - 0.55 + 2.0, rtol=1e-15, label="bid")
    assert_close(mid, 3.1 - 1.05 - 0.525 + 2.15, rtol=1e-15, label="mid")
    assert_close(mid, 0.5 * (bid + ask), rtol=1e-15, label="mid = (bid + ask)/2")
    nan_bid, _, nan_mid = O.box_package_from_legs(math.nan, *legs[1:])
    assert math.isnan(nan_bid) and math.isnan(nan_mid)


@pytest.mark.parametrize("days", O._TENOR_DAYS)
def test_bx_g4_round_trip_off_a_flat_curve(days):
    """§1.4 self-test row: the BS-leg box mid off a flat curve returns r to atol 1e-13 (tenors ≥ 30 d)."""
    g = G["BX-G4"]
    s = g.setup
    tau = days / 365.0
    b = O.leg_combined_box(s["S"], s["K1"], s["K2"], tau, s["r"], s["q"], s["sigma"])
    assert_close(b["rate_mid"], s["r"], atol=1e-13, label=f"r_box {days} d")
    assert_close(b["mid"], g.values[("mid", days)], rtol=XV, label=f"mid {days} d stored")


@pytest.mark.parametrize("days", [1, 2, 7, 30])
def test_short_tenor_rounding_bound(days):
    """Below 30 d the four-leg cancellation dominates. The leg prices carry rounding of order
    eps·S (not eps·max(leg)), so the rate error is bounded by atol 1e-13 + 8 eps max(S, K2)/(D tau)
    (measured ≤ 0.14 of it); the contract's 8 eps max(leg)/(D tau) is exceeded 5–8× by the narrow
    ATM pair K 99/101 at 1–2 d (2.3e-12) and reached at 30 d (1.29e-13; reported to the lead)."""
    tau = days / 365.0
    for k1, k2 in ((90.0, 110.0), (99.0, 101.0), (50.0, 150.0), (95.0, 100.0), (100.0, 105.0)):
        b = O.leg_combined_box(100.0, k1, k2, tau, 0.045, 0.015, 0.2)
        assert_close(b["rate_mid"], 0.045, atol=1e-13 + 8 * EPS * max(100.0, k2) / ((k2 - k1) * tau),
                     label=f"{days} d K {k1}/{k2}")


def test_bx_g9_leg_combined_widths():
    g = G["BX-G9"]
    s = g.setup
    for days in s["days"]:
        tau = days / 365.0
        w = O.leg_combined_width(s["D"], s["r"], tau, s["half_spread"], s["n_legs"])
        assert_close(w, g.values[days], rtol=XV, label=f"{days} d stored")
        B = s["D"] * math.exp(-s["r"] * tau)
        h = s["n_legs"] * s["half_spread"]
        assert_close(w, O.box_rate(B - h, s["D"], tau) - O.box_rate(B + h, s["D"], tau), rtol=1e-12,
                     label=f"{days} d via rates")
        # through BS legs with the same per-leg half-spread (the S = 100, K 90/110 chain)
        b = O.leg_combined_box(100.0, 90.0, 110.0, tau, s["r"], 0.015, 0.2, s["half_spread"])
        assert_close(b["rate_borrow"] - b["rate_lend"], w, rtol=1e-10, label=f"{days} d via legs")
        assert w > O.DEFAULT_CONFIG["wide_threshold"]


# --------------------------------------------------------------------------------------------- #
# 6. curves and the theo deviation (BX-G6, BX-G7)
# --------------------------------------------------------------------------------------------- #
def _bx_g6_curve():
    g = G["BX-G6"]
    taus = np.array(g.setup["days"]) / 365.0
    z = np.array(g.setup["zeros"])
    B = g.setup["D"] * np.exp(-z * taus)
    return g, taus, z, B, O.LogLinearCurve(taus, B / g.setup["D"])


def test_bx_g6_pillars_round_trip_and_interpolation():
    g, taus, z, B, c = _bx_g6_curve()
    assert_close(B, g.values["box_mids"], rtol=XV, label="box mids")
    assert_close(O.box_rate(B, g.setup["D"], taus), z, atol=1e-14, label="r_box = z")
    assert_close(c.zero(taus), z, atol=1e-14, label="zero(tau_i)")
    t = 120 / 365
    hand = (z[1] * taus[1] * (taus[2] - t) + z[2] * taus[2] * (t - taus[1])) / ((taus[2] - taus[1]) * t)
    assert_close(c.zero(t), hand, rtol=1e-13, label="120 d by hand")
    assert_close(c.zero(t), g.values["zero_120d"], rtol=XV, label="120 d stored")
    f = c.forward(91 / 365, 182 / 365)
    assert_close(f, g.values["forward_91_182"], rtol=XV, label="fwd stored")
    assert_close(f, (z[2] * taus[2] - z[1] * taus[1]) / (taus[2] - taus[1]), rtol=1e-12, label="fwd hand")
    assert_close(f, 0.045, rtol=1e-12, label="fwd 0.045")
    # first segment from the implicit (0, 1); the curve agrees with the from_zero_rates constructor
    assert_close(c.zero(15 / 365), z[0], rtol=1e-13, label="flat first segment")
    c2 = O.LogLinearCurve.from_zero_rates(taus, z)
    assert_close(c2.logdf(np.linspace(0.0, 3.0, 61)), c.logdf(np.linspace(0.0, 3.0, 61)), atol=1e-15,
                 label="from_zero_rates")


def test_curve_extrapolation_and_negative_forward_segments():
    g, taus, z, B, c = _bx_g6_curve()
    f_last = (z[4] * taus[4] - z[3] * taus[3]) / (taus[4] - taus[3])
    assert_close(c.forward(taus[4], 3.0), f_last, rtol=1e-12, label="flat forward")
    cz = O.LogLinearCurve(taus, B / g.setup["D"], extrapolation="flat_zero")
    assert_close(cz.zero(3.0), z[4], rtol=1e-13, label="flat zero")
    assert c.increasing_segments == ()
    # a pillar with B > D (20.05 on D 20) makes ln P increase on its segment; B = D does not
    up = O.LogLinearCurve([0.25, 0.5], [0.99, 20.05 / 20.0])
    assert up.increasing_segments == (1,)
    flat = O.LogLinearCurve([0.5], [1.0])
    assert flat.increasing_segments == ()
    assert_close(flat.zero(0.5), 0.0, atol=1e-300, label="B = D zero")
    with pytest.raises(ValueError, match="strictly increasing"):
        O.LogLinearCurve([0.5, 0.25], [0.99, 0.98])


def test_bx_g7_theo_deviation_spot():
    g = G["BX-G7"]
    s, v = g.setup, g.values
    zc = O.simple_act360_to_continuous(s["curve_simple_act360"], s["days"])
    assert_close(zc, v["curve_continuous"], rtol=XV, label="curve continuous")
    tau = s["days"] / 365.0
    assert_close(zc, O.convert_rate(s["curve_simple_act360"], tau, "simple_act360", "continuous"),
                 rtol=1e-14, label="via convert_rate")
    curve = O.LogLinearCurve.from_zero_rates([tau], [s["curve_simple_act360"]], convention="simple_act360")
    delta = O.theo_deviation_spot(s["box_continuous"], curve, tau)
    # 0.044 - zero(tau): 1 eps in the discount factor is eps/tau = 8.9e-16 here (measured 6.1e-16, 1-ulp noise)
    assert_close(delta, v["delta"], atol=4.0 * EPS / tau, label="delta")
    assert_close(s["box_continuous"] - s["curve_simple_act360"], v["naive_delta"], rtol=XV, label="naive")
    assert abs(v["naive_delta"] - v["delta"]) > 3e-4                    # the negative control differs


def test_bx_g7_theo_deviation_forward_starting():
    prem, payoff = O.instant("2026-11-17T21:00"), O.instant("2027-02-16T21:00")
    origin = np.datetime64(np.busday_offset(np.datetime64("2026-11-17"), -1, roll="backward"), "us") \
        + np.timedelta64(21, "h")
    taus = np.array([30, 91, 182, 365]) / 365.0
    curve = O.LogLinearCurve.from_zero_rates(taus, [0.043, 0.044, 0.0445, 0.0435])
    t_p, t_T = O.tau_between(origin, prem), O.tau_between(origin, payoff)
    assert_close(t_p, 1.0 / 365.0, rtol=1e-14, label="one business day")
    d = O.theo_deviation_forward(0.0440, curve, origin, prem, payoff)
    hand = 0.0440 + (curve.logdf(t_T) - curve.logdf(t_p)) / (t_T - t_p)
    assert_close(d, hand, rtol=1e-12, label="forward-start delta")
    # a flat curve gives the same delta under both origins
    flat = O.LogLinearCurve.from_zero_rates([0.5, 2.0], [0.042, 0.042])
    tau = O.tau_between(prem, payoff)
    assert_close(O.theo_deviation_forward(0.044, flat, origin, prem, payoff),
                 O.theo_deviation_spot(0.044, flat, tau), rtol=1e-12, label="flat: origin-free")
    with pytest.raises(ValueError, match="curve_origin"):
        O.theo_deviation_forward(0.044, flat, prem + np.timedelta64(1, "h"), prem, payoff)


# --------------------------------------------------------------------------------------------- #
# 7. CRR lattice (BX-G8)
# --------------------------------------------------------------------------------------------- #
def _crr_power_form(S, K, T, r, q, sigma, right, n, american):
    """The readers' transcription (g_box.py §8): node spots recomputed by a power at every step."""
    dt_ = T / n
    u = math.exp(sigma * math.sqrt(dt_))
    d = 1 / u
    p = (math.exp((r - q) * dt_) - d) / (u - d)
    disc = math.exp(-r * dt_)
    w = 1.0 if right == "call" else -1.0
    s = S * u ** (n - 2 * np.arange(n + 1))
    v = np.maximum(w * (s - K), 0.0)
    for i in range(n - 1, -1, -1):
        v = disc * (p * v[:-1] + (1 - p) * v[1:])
        if american:
            s = S * u ** (i - 2 * np.arange(i + 1))
            v = np.maximum(v, w * (s - K))
    return float(v[0])


@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("american", [False, True])
def test_crr_matches_reader_form_and_p5_lattice(right, american):
    for (S, K1, K2, T, r, q, sig) in (O._CRR_CASES[0], O._CRR_CASES[3]):
        for K in (K1, K2):
            mine = O.crr_price(S, K, T, r, q, sig, right, 500, american)
            assert_close(mine, _crr_power_form(S, K, T, r, q, sig, right, 500, american), rtol=1e-12,
                         atol=1e-13, label=f"reader form K {K}")
            assert_close(mine, P5.crr(S, K, T, r, sig, q, right, american=american, n=500), rtol=1e-11,
                         atol=1e-12, label=f"_p5_oracle.crr K {K}")


def test_crr_lattice_parity_and_convergence_to_bs():
    S, K1, K2, T, r, q, sig = O._CRR_CASES[0]
    for n in (100, 1000):
        assert_close(O.crr_box(S, K1, K2, T, r, q, sig, n, False), (K2 - K1) * math.exp(-r * T), rtol=1e-11,
                     label=f"European lattice box n {n}")
    ns = np.array([200, 400, 800, 1600])
    err = [abs(O.crr_price(S, 100.0, T, r, q, sig, "call", int(n), False)
               - O.bs_price(S, 100.0, T, r, q, sig, "call")) for n in ns]
    assert_close(loglog_slope(ns, err), -1.0, atol=0.1, label="CRR order 1")


@pytest.mark.parametrize("case", [
    O._CRR_CASES[0], O._CRR_CASES[3],
    pytest.param(O._CRR_CASES[1], marks=pytest.mark.slow), pytest.param(O._CRR_CASES[2], marks=pytest.mark.slow),
    pytest.param(O._CRR_CASES[4], marks=pytest.mark.slow), pytest.param(O._CRR_CASES[5], marks=pytest.mark.slow),
])
def test_bx_g8_american_box_goldens(case):
    g = G["BX-G8"]
    v = g.values[case]
    S, K1, K2, T, r, q, sig = case
    D = K2 - K1
    am = O.crr_box(S, K1, K2, T, r, q, sig, g.setup["steps"], True)
    assert_close(am, v["american"], rtol=XV, label="American box")
    assert_close(O.box_rate(am, D, T) - r, v["rate_bias"], atol=1e-12, label="rate bias")
    assert am >= v["european"] - 1e-9                                  # early exercise never lowers a long leg
    if r == 0.0 and q == 0.0:
        assert_close(am, D, rtol=1e-12, label="no early-exercise premium at r = q = 0")


def test_bx_g8_european_lattice_values_and_contract_facts():
    g = G["BX-G8"]
    for case in O._CRR_CASES:
        S, K1, K2, T, r, q, sig = case
        assert_close(g.values[case]["european"], (K2 - K1) * math.exp(-r * T), rtol=1e-11, label=str(case))
    # the two contract facts: -361.94 bp (K 90/110) and a box above D at a positive rate (K 95/105 T .25)
    assert_close(g.values[O._CRR_CASES[0]]["rate_bias"], -0.036194, atol=5e-7, label="-361.94 bp")
    assert g.values[O._CRR_CASES[3]]["american"] > 10.0
    # the BX1 range "-362 to -849 bp" at r = 5% (the extreme is -848.49 bp; the contract rounds outward)
    biases = [g.values[c]["rate_bias"] * 1e4 for c in O._CRR_CASES if c[4] == 0.05]
    assert_close(min(biases), -849.0, atol=1.0, label="-849 bp")
    assert_close(max(biases), -362.0, atol=0.5, label="-362 bp")


# --------------------------------------------------------------------------------------------- #
# 8. reference waterfall (BX4, BX5, BX6)
# --------------------------------------------------------------------------------------------- #
ASOF = O.instant("2026-11-26T20:00")
PREM = O.instant("2026-11-27T21:00")
PAY1 = O.instant("2026-12-28T21:00")
PAY2 = O.instant("2027-03-26T21:00")
TAU1 = O.tau_between(PREM, PAY1)


def _q(side, B, *, source="quoted_spread_book", firmness="firm", age_s=60.0, k=(4000.0, 5000.0),
       payoff=PAY1, prem=PREM, flags=()):
    ts = ASOF - np.timedelta64(int(age_s * 1e6), "us")
    return O.quote(k[0], k[1], side, B, source=source, firmness=firmness, timestamp=ts,
                   premium_settlement=prem, payoff_settlement=payoff, flags=flags)


def _price(r, D=1000.0, tau=TAU1):
    return O.box_price(r, D, tau)


def test_waterfall_firm_best_bid_ask_and_mid():
    qs = [_q("bid", _price(0.0470)), _q("bid", _price(0.0465)), _q("ask", _price(0.0440)),
          _q("ask", _price(0.0445))]
    pt = O.reference_waterfall(qs, ASOF)["points"][PAY1]
    assert pt["tier"] == "firm"
    assert_close(pt["rate_bid"], 0.0465, rtol=1e-12, label="best bid = highest price")
    assert_close(pt["rate_ask"], 0.0445, rtol=1e-12, label="best ask = lowest price")
    mid = 0.5 * (_price(0.0465) + _price(0.0445))
    assert_close(pt["rate_mid"], O.box_rate(mid, 1000.0, TAU1), rtol=1e-12, label="mid from mid price")
    assert pt["flag_counts"]["wide"] == 0 and pt["flag_counts"]["crossed"] == 0


def test_waterfall_tiers_never_mix_and_stale_firm_falls_through():
    ls = [_q("trade", _price(0.0450), firmness="last_sale", age_s=0.0),
          _q("trade", _price(0.0460), firmness="last_sale", age_s=1800.0),
          _q("trade", _price(0.0480), firmness="last_sale", age_s=3600.0)]
    idx = _q("mid", _price(0.0400), source="box_index", firmness="indicative")
    firm = [_q("bid", _price(0.0470)), _q("ask", _price(0.0440))]
    pt = O.reference_waterfall(firm + ls + [idx], ASOF)["points"][PAY1]
    assert pt["tier"] == "firm"
    assert_close(pt["rate_bid"], 0.0470, rtol=1e-12, label="firm only")
    # stale firm quotes (age > one day) fall through to last_sale; weights 2^{-dt/h}: 1, .5, .25
    stale = [_q("bid", _price(0.0470), age_s=90000.0), _q("ask", _price(0.0440), age_s=90000.0)]
    pt = O.reference_waterfall(stale + ls + [idx], ASOF)["points"][PAY1]
    assert pt["tier"] == "last_sale"
    assert pt["flag_counts"]["stale"] == 2
    w = np.array([1.0, 0.5, 0.25])
    assert_close(pt["pairs"][(4000.0, 5000.0)]["weights"], w / w.sum(), rtol=1e-15, label="weights")
    assert_close(pt["rate_mid"], (0.0450 + 0.5 * 0.0460 + 0.25 * 0.0480) / 1.75, rtol=1e-12, label="w mean")
    assert math.isnan(pt["rate_bid"]) and math.isnan(pt["rate_ask"])
    # then box_index (the latest level, mid only), then dealer_run (median indicative bid / ask)
    idx_old = _q("mid", _price(0.0390), source="box_index", firmness="indicative", age_s=600.0)
    pt = O.reference_waterfall([idx_old, idx], ASOF)["points"][PAY1]
    assert pt["tier"] == "box_index"
    assert_close(pt["rate_mid"], 0.0400, rtol=1e-12, label="latest index level")
    runs = [_q(s, _price(r), source="dealer_run", firmness="indicative")
            for s, r in (("bid", 0.047), ("bid", 0.049), ("bid", 0.048), ("ask", 0.043), ("ask", 0.045))]
    pt = O.reference_waterfall(runs, ASOF)["points"][PAY1]
    assert pt["tier"] == "dealer_run"
    assert_close(pt["rate_bid"], 0.048, rtol=1e-12, label="median bid")
    assert_close(pt["rate_ask"], O.box_rate(0.5 * (_price(0.043) + _price(0.045)), 1000.0, TAU1),
                 rtol=1e-12, label="median ask (even count: mean of the middle prices)")


def test_waterfall_tier_non_mixing_randomized():
    rng = np.random.default_rng(7)
    for _ in range(40):
        qs = []
        for tier_src, firm in (("quoted_spread_book", "firm"), ("quoted_spread_book", "last_sale"),
                               ("box_index", "indicative"), ("dealer_run", "indicative")):
            for _ in range(int(rng.integers(0, 3))):
                side = "trade" if firm == "last_sale" else ("mid" if tier_src == "box_index"
                                                             else str(rng.choice(["bid", "ask"])))
                qs.append(_q(side, _price(rng.uniform(0.03, 0.06)), source=tier_src, firmness=firm,
                             age_s=float(rng.uniform(0, 3600))))
        if not qs:
            continue
        pt = O.reference_waterfall(qs, ASOF)["points"][PAY1]
        present = {O._tier(q) for q in qs}
        first = next(t for t in O.TIERS if t in present)
        assert pt["tier"] == first


def test_waterfall_point_in_time_and_payoff_guard():
    base = [_q("bid", _price(0.0470)), _q("ask", _price(0.0440))]
    future = _q("bid", _price(0.0400), age_s=-60.0)                    # timestamp after asof
    a = O.reference_waterfall(base, ASOF)
    b = O.reference_waterfall(base + [future], ASOF)
    c = O.reference_waterfall(base + [_q("bid", _price(0.0300), age_s=-60.0)], ASOF)
    assert a["n_future_dated"] == 0 and b["n_future_dated"] == 1 and c["n_future_dated"] == 1
    for k in ("rate_bid", "rate_mid", "rate_ask"):
        assert_close(b["points"][PAY1][k], a["points"][PAY1][k], atol=1e-15, label=k)
        assert_close(c["points"][PAY1][k], a["points"][PAY1][k], atol=1e-15, label=k)
    with pytest.raises(ValueError, match="payoff_settlement"):
        O.reference_waterfall([_q("bid", 990.0, payoff=ASOF, prem=ASOF - np.timedelta64(1, "D"))], ASOF)


def test_waterfall_qc_flags_each_fire():
    D = 1000.0
    cases = {
        "invalid_price": _q("bid", -1.0), "missing_leg": _q("bid", math.nan, flags=("missing_leg",)),
        "nonpositive_rate": _q("bid", D * 1.0005), "below_r_min": _q("bid", _price(-0.06)),
        "stale": _q("bid", _price(0.047), age_s=86401.0),
        "american_early_exercise": _q("bid", _price(0.047), flags=("american_early_exercise",)),
    }
    for flag, q in cases.items():
        c = O.quote_qc(q, ASOF)
        assert flag in c["flags"], flag
        assert c["excluded"] == (flag in ("invalid_price", "missing_leg", "below_r_min")), flag
    assert O.quote_qc(_q("bid", math.inf), ASOF)["flags"] == ("invalid_price",)
    # positive-rate regime excludes B >= D; crossed and wide fire at the pair level
    assert O.quote_qc(cases["nonpositive_rate"], ASOF, {**O.DEFAULT_CONFIG, "positive_rate_regime": True})[
        "excluded"]
    crossed = O.reference_waterfall([_q("bid", _price(0.040)), _q("ask", _price(0.045))], ASOF)
    assert crossed["points"][PAY1]["flag_counts"]["crossed"] == 2          # per quote (review R4-5)
    assert crossed["points"][PAY1]["crossed_pairs"] == 1
    assert math.isnan(crossed["points"][PAY1]["rate_mid"])
    wide = O.reference_waterfall([_q("bid", _price(0.050)), _q("ask", _price(0.040))], ASOF)
    assert wide["points"][PAY1]["flag_counts"]["wide"] == 1
    clean = O.reference_waterfall([_q("bid", _price(0.0450)), _q("ask", _price(0.0445))], ASOF)
    assert sum(clean["points"][PAY1]["flag_counts"].values()) == 0


def test_waterfall_pair_aggregation_median_and_tightest():
    pa, pb, pc = (4000.0, 5000.0), (4500.0, 5500.0), (3000.0, 4000.0)
    qs = []
    for k, (rb, ra) in ((pa, (0.048, 0.044)), (pb, (0.047, 0.0465)), (pc, (0.050, 0.046))):
        qs += [_q("bid", _price(rb), k=k), _q("ask", _price(ra), k=k)]
    med = O.reference_waterfall(qs, ASOF)["points"][PAY1]
    assert_close(med["rate_bid"], 0.048, rtol=1e-12, label="median bid")
    assert_close(med["rate_ask"], 0.046, rtol=1e-12, label="median ask")
    tight = O.reference_waterfall(qs, ASOF, {"pair_aggregation": "tightest"})["points"][PAY1]
    assert_close(tight["rate_bid"], 0.047, rtol=1e-12, label="tightest bid")
    assert_close(tight["rate_ask"], 0.0465, rtol=1e-12, label="tightest ask")


def test_waterfall_own_tau_per_quote_and_two_settlements():
    prem_old = PREM - np.timedelta64(1, "D")
    qs = [_q("trade", O.box_price(0.045, 1000.0, O.tau_between(prem_old, PAY1)), firmness="last_sale",
             age_s=86000.0, prem=prem_old),
          _q("trade", _price(0.045), firmness="last_sale", age_s=0.0),
          _q("bid", O.box_price(0.047, 1000.0, O.tau_between(PREM, PAY2)), payoff=PAY2),
          _q("ask", O.box_price(0.045, 1000.0, O.tau_between(PREM, PAY2)), payoff=PAY2)]
    pts = O.reference_waterfall(qs, ASOF)["points"]
    assert list(pts) == [PAY1, PAY2]
    assert_close(pts[PAY1]["rate_mid"], 0.045, rtol=1e-12, label="each sale with its own tau")
    assert pts[PAY1]["premium_settlements"] == (prem_old, PREM)
    assert pts[PAY2]["tier"] == "firm"


def test_waterfall_mixed_premium_settlements_combine_own_tau_rates():
    """Review round R4-1 / R4-2 / R4-5 (contract §8.1: each quote uses its own τ before the tier rule
    combines rates). Expected values are the quoted rates themselves (r = -ln(B/D)/τ inverts the price
    built at that τ), never the median price over a mean τ."""
    prem_old = PREM - np.timedelta64(1, "D")
    tau_old = O.tau_between(prem_old, PAY1)
    old = dict(prem=prem_old)

    def p_old(r):
        return O.box_price(r, 1000.0, tau_old)

    # dealer_run median across two premium settlements: the median of the own-tau rates
    runs = [_q("bid", p_old(0.047), source="dealer_run", firmness="indicative", **old),
            _q("bid", _price(0.049), source="dealer_run", firmness="indicative")]
    pt = O.reference_waterfall(runs, ASOF)["points"][PAY1]
    assert_close(pt["rate_bid"], 0.048, rtol=1e-12, label="median of own-tau rates")
    mids = [_q("mid", p_old(0.047), source="dealer_run", firmness="indicative", **old),
            _q("mid", _price(0.049), source="dealer_run", firmness="indicative"),
            _q("mid", _price(0.0485), source="dealer_run", firmness="indicative")]
    pt = O.reference_waterfall(mids, ASOF)["points"][PAY1]
    assert_close(pt["rate_mid"], 0.0485, rtol=1e-12, label="mid-only median of own-tau rates")
    # firm best bid across taus: the lowest borrow rate (here not the highest price); mid = mean of rates
    assert p_old(0.047) < _price(0.048)
    firm = [_q("bid", p_old(0.047), **old), _q("bid", _price(0.048)), _q("ask", p_old(0.044), **old),
            _q("ask", _price(0.0445))]
    pt = O.reference_waterfall(firm, ASOF)["points"][PAY1]
    assert_close(pt["rate_bid"], 0.047, rtol=1e-12, label="best bid = lowest own-tau rate")
    assert_close(pt["rate_ask"], 0.0445, rtol=1e-12, label="best ask = highest own-tau rate")
    assert_close(pt["rate_mid"], 0.5 * (0.047 + 0.0445), rtol=1e-12, label="mid = mean of side rates")
    # crossed across taus in rate terms (bid price < ask price here, borrow rate < lend rate)
    assert p_old(0.044) < _price(0.045)
    pt = O.reference_waterfall([_q("bid", p_old(0.044), **old), _q("ask", _price(0.045)),
                                _q("mid", _price(0.0447))], ASOF)["points"][PAY1]
    assert pt["flag_counts"]["crossed"] == 3 and pt["crossed_pairs"] == 1
    assert math.isnan(pt["rate_mid"])


# --------------------------------------------------------------------------------------------- #
# 9. the golden index
# --------------------------------------------------------------------------------------------- #
DOMAIN_IDS = ("BX-G1", "BX-G2", "BX-G3", "BX-G4", "BX-G5", "BX-G6", "BX-G7", "BX-G8", "BX-G9", "BX-G10")
LABELS = ("R-exact", "Corrected", "Derived", "MC", "Measured")


def test_every_domain_id_is_indexed_with_a_label():
    assert tuple(G) == DOMAIN_IDS
    for gid, g in G.items():
        assert any(lab in g.label for lab in LABELS), (gid, g.label)
        assert g.values and g.where and g.errata, gid


def test_golden_errata_ids_exist_in_the_register():
    text = (REPO / "specs" / "ERRATA.md").read_text(encoding="utf-8")
    headings = set(re.findall(r"^\*\*([A-Z]{2}-\d{2})\*\*", text, flags=re.M))
    for gid, g in G.items():
        assert set(g.errata) <= headings, (gid, set(g.errata) - headings)
    assert {"HP-10", "HP-15", "HP-29"} <= headings


def test_golden_mappings_are_read_only():
    with pytest.raises(TypeError):
        G["BX-G1"].values["borrow"] = 0.0                                 # type: ignore[index]
    with pytest.raises(TypeError):
        G["BX-G8"].values[O._CRR_CASES[0]]["american"] = 0.0              # type: ignore[index]
    with pytest.raises(TypeError):
        O.DEFAULT_CONFIG["r_min"] = 0.0                                   # type: ignore[index]


@pytest.mark.parametrize("value,printed", [
    (G["BX-G1"].values["borrow"], "0.0506356160"),
    (G["BX-G1"].values["lend"], "0.0485853851"),
    (G["BX-G1"].values["width"] * 1e4, "20.5023"),
    (G["BX-G1"].values["borrow_simple_act360"], "0.0505795574"),
    (G["BX-G1"].values["lend_simple_act360"], "0.0485066247"),
    (G["BX-G2"].values[("simple_act360", 30)], "0.04941654"),
    (G["BX-G2"].values[("simple_act360", 91)], "0.04962372"),
    (G["BX-G2"].values[("simple_act360", 182)], "0.04993496"),
    (G["BX-G2"].values[("simple_act360", 365)], "0.05056875"),
    (G["BX-G2"].values[("simple_act360", 730)], "0.05186511"),
    ((G["BX-G2"].values[("simple_act360", 30)] - 0.05) * 1e4, "-5.835"),
    ((G["BX-G2"].values[("simple_act360", 365)] - 0.05) * 1e4, "5.688"),
    ((G["BX-G2"].values[("simple_act360", 730)] - 0.05) * 1e4, "18.651"),
    (G["BX-G2"].values[("semiannual", 365)], "0.05063024"),
    ((G["BX-G2"].values[("semiannual", 365)] - 0.05) * 1e4, "6.302"),
    (G["BX-G3"].values["read_29d"] * 1e4, "17.2414"),
    (G["BX-G3"].values["read_31d"] * 1e4, "-16.1290"),
    (G["BX-G3"].values["am_vs_pm"] * 1e4, "-4.5139"),
    (G["BX-G3"].values["t_plus_1"] * 1e4, "-16.6667"),
    (G["BX-G3"].values["weekend_28_30"] * 1e4, "-33.3333"),
    (G["BX-G4"].values["C1"], "12.703659626202"),
    (G["BX-G4"].values["C2"], "2.592386213703"),
    (G["BX-G4"].values["P1"], "1.448465491689"),
    (G["BX-G4"].values["P2"], "10.892216823056"),
    (G["BX-G4"].values["mid"], "19.555024743866728"),
    (G["BX-G4"].values["ask"], "19.755024743867"),
    (G["BX-G4"].values["bid"], "19.355024743867"),
    (G["BX-G4"].values["rate_lend"], "0.024648794309"),
    (G["BX-G4"].values["rate_borrow"], "0.065560422205"),
    (G["BX-G5"].values["r_20.05"], "-0.0049937604"),
    (G["BX-G5"].values["r_19.999"], "0.0001000025"),
    (G["BX-G5"].values["B_at_-0.005"], "20.050062552116"),
    (G["BX-G6"].values["box_mids"][0], "24.911799788073"),
    (G["BX-G6"].values["box_mids"][1], "24.727252163015"),
    (G["BX-G6"].values["box_mids"][2], "24.451383123087"),
    (G["BX-G6"].values["box_mids"][3], "23.935813852274"),
    (G["BX-G6"].values["box_mids"][4], "23.031798967409"),
    (G["BX-G6"].values["zero_120d"], "0.044241666667"),
    (G["BX-G6"].values["forward_91_182"], "0.045000000000"),
    (G["BX-G7"].values["curve_continuous"], "0.043361986483"),
    (G["BX-G7"].values["delta"] * 1e4, "6.3801"),
    (G["BX-G8"].values[O._CRR_CASES[0]]["american"], "19.72577925"),
    (G["BX-G8"].values[O._CRR_CASES[0]]["european"], "19.02458849"),
    (G["BX-G8"].values[O._CRR_CASES[0]]["rate_bias"] * 1e4, "-361.94"),
    (G["BX-G8"].values[O._CRR_CASES[3]]["american"], "10.08750296"),
    (G["BX-G9"].values[30] * 1e4, "2442.4"),
    (G["BX-G9"].values[91] * 1e4, "811.3"),
    (G["BX-G9"].values[365] * 1e4, "209.2"),
])
def test_contract_printed_digits_are_documentation(value, printed):
    """The contract's printed strings agree with the full-precision constants at their own printed
    precision (half a unit in the last printed digit)."""
    decimals = len(printed.split(".")[1])
    assert_close(value, float(printed), atol=0.5 * 10.0**-decimals * (1 + 1e-9), label=printed)
