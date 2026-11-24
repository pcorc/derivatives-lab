"""Phase 3 exit criteria, end to end (lead integration acceptance test).

IMPLEMENTATION_PLAN.md Phase 3 exit: "telescoping and efficiency, residual order, golden
reproduction". This file asserts those criteria, and the cross-cutting rules of the Phase 3
interface contract, from the contract text alone:

1. Telescoping and Shapley efficiency (§7, GP-19):
   |Σ components − N(V1 − V0)| ≤ 1e-12·max(|V0|,|V1|)·|N| per position (GP-11 point, four-leg
   structure, near-zero-net structure, ``attribute`` end to end, CRN on a Monte Carlo row).
2. Taylor residual order (§6; GP-09, GP-16, GP-24, GP-26): Level A pure-spot slope 3 ± 0.15 on the
   GP-24 window (ΔS = 1% → 0.125% of S); Level B slope 3 ± 0.15 on the (S, σ) rays with Level A
   ≤ 2.6, and |res_B| < |res_A| at h = .125.
3. Golden reproduction (§2, §3, §4, §5, §6, §10): the infographic table (+58, rel 1e-12), the GP-08
   corrected §9.6 table, the Book A / Fund B aggregation, the single-call scenario grid, the
   translate goldens with Ω > 1 for calls and Ω < 0 for puts, and a zero parity residual on a
   synthetic chain.
4. Cross-cutting rules: measure labels (P never summed with Q; §0.4, GP-27), R1 kernel shapes and
   L9 book shapes, and reproducible seeds (L12: resolved once, 128-bit blake2b position seeds, CRN).

Independence: every golden is either printed in the contract / ERRATA or regenerated here from the
independent closed form ``tests/_p3_oracle.py`` (scipy ``ndtr``; never imports dlab) or plain Python
(``math.fsum``, ``hashlib``). Books and snapshots are built here from the contract's numbers
through the public constructors (not from ``tests/_p3_books.py``), and the library is reached
only through the package exports (``dlab.exposure``, ``dlab.attribution``), so the file also
checks the integration wiring. It runs in about a second and needs neither matplotlib nor pandas.

Sources: Phase 3 interface contract §0.2 (L1, L4, L9, L10, L12), §0.4, §2–§10;
IMPLEMENTATION_PLAN.md §4 Phase 3 exit; ERRATA GP-08, GP-09, GP-11, GP-16, GP-19, GP-24, GP-26,
GP-27, MS-11, BS-17.
"""
from __future__ import annotations

import hashlib
import itertools
import math

import numpy as np
import pytest

from dlab import attribution as A
from dlab import exposure as E
from dlab.core.result import GreekVector, validate_measure
from dlab.core.snapshot import MarketSnapshot
from dlab.data.synthetic import bs_chain
from dlab.exposure.translate import translate
from dlab.greeks.units import ConventionSet
from dlab.tests import _p3_oracle as orc
from dlab.tests._helpers import assert_close, loglog_slope

# ============================================================================ local fixtures
T_THU = np.datetime64("2026-11-19T21:00:00", "us")      # L1: EOD instants (UTC)
T_FRI = np.datetime64("2026-11-20T21:00:00", "us")
US_PER_YEAR = 365 * 86_400 * 1_000_000
DT_DAY = 1.0 / 365.0
FACTORS = ("t", "S", "sigma", "r", "q")
COMPONENT = {"t": "time", "S": "spot", "sigma": "vol", "r": "rate", "q": "div"}


def after(as_of: np.datetime64, years: float) -> np.datetime64:
    return as_of + np.timedelta64(int(round(years * US_PER_YEAR)), "us")


def oracle_greeks(S, K, tau, r, sigma, q, right):
    """(GreekVector of raw oracle Greeks, oracle value)."""
    g = orc.greeks(S, K, tau, r, sigma, q, right)
    gv = GreekVector(delta=g["delta"], gamma=g["gamma"], vega=g["vega"], theta=g["theta"],
                     rho=g["rho"], extras={"rho_b": g["rho_b"]}, epsilon=g["epsilon"],
                     vanna=g["vanna"], volga=g["volga"], charm=g["charm"], veta=g["veta"],
                     speed=g["speed"], zomma=g["zomma"], color=g["color"], ultima=g["ultima"])
    return gv, g["value"]


def one_option_book(*, K, right, quantity=1.0, multiplier=1.0, tau=0.5, as_of=T_THU, pid="P",
                    iid="OPT", und="U", with_expiry_at=True):
    kw = dict(expiry_at=[after(as_of, tau)]) if with_expiry_at else {}
    return E.Book.from_arrays(position_id=[pid], instrument_id=[iid], underlying_id=und,
                              quantity=[quantity], multiplier=multiplier, as_of=as_of,
                              right=[right], strike=[K], expiry=[tau], **kw)


def snap(as_of, *, S, r, q, iv, und="U", marks=None):
    return MarketSnapshot(as_of, {und: S}, r, div_yield={und: q}, implied_vol=iv,
                          option_mark=marks or {}, source="test_p3_contract")


def per_position_bound(V0, V1, N):
    return 1e-12 * np.maximum(np.abs(V0), np.abs(V1)) * np.abs(N)


# ----- the four-leg structure of §7 (legs qty x 100; tau 1 at Thursday; + equity)
LEGS = (("L1", "X-C-100", "call", 100.0, 1.0), ("L2", "X-C-110", "call", 110.0, -1.0),
        ("L3", "X-P-95", "put", 95.0, -1.0), ("L4", "X-P-85", "put", 85.0, 1.0))
X0 = dict(S=100.0, sigma=0.18, r=0.04, q=0.013, tau=1.0)
X1 = dict(S=100.3, sigma=0.181, r=0.0401, q=0.0131, tau=1.0 - DT_DAY)


def four_leg_book(shares: float) -> E.Book:
    exp = after(T_THU, 1.0)
    return E.Book.from_arrays(
        position_id=[g[0] for g in LEGS] + ["X-SH"], instrument_id=[g[1] for g in LEGS] + ["X-SH"],
        underlying_id="X", quantity=[g[4] for g in LEGS] + [shares], as_of=T_THU,
        kind=["option"] * 4 + ["equity"], right=[g[2] for g in LEGS] + [""],
        strike=[g[3] for g in LEGS] + [np.nan], expiry=[1.0] * 4 + [np.nan],
        expiry_at=[exp] * 4 + [None], fund_id="F4", structure_id="4LEG")


def four_leg_snapshots():
    def one(as_of, st):
        return snap(as_of, S=st["S"], r=st["r"], q=st["q"], und="X",
                    iv={g[1]: st["sigma"] for g in LEGS})
    return one(T_THU, X0), one(T_FRI, X1)


def four_leg_oracle(shares: float):
    """Per-position (N, V0, V1) from the oracle (equity: V = S)."""
    N = np.array([100.0 * g[4] for g in LEGS] + [shares])
    V0 = np.array([orc.price(X0["S"], g[3], X0["tau"], X0["r"], X0["sigma"], X0["q"], g[2])
                   for g in LEGS] + [X0["S"]])
    V1 = np.array([orc.price(X1["S"], g[3], X1["tau"], X1["r"], X1["sigma"], X1["q"], g[2])
                   for g in LEGS] + [X1["S"]])
    return N, V0, V1


def near_zero_shares() -> float:
    N, V0, V1 = four_leg_oracle(0.0)
    return -math.fsum(N[:4] * (V1[:4] - V0[:4])) / (X1["S"] - X0["S"])


# ============================================================================ 1. telescoping
GP11_0 = dict(tau=0.5, S=100.0, sigma=0.30, r=0.05, q=0.02)
GP11_1 = dict(tau=0.5 - DT_DAY, S=101.0, sigma=0.31, r=0.051, q=0.025)
GP11_KEY = dict(t="tau", S="S", sigma="sigma", r="r", q="q")


def gp11_value(at_t1: dict[str, bool]) -> float:
    st = {GP11_KEY[f]: (GP11_1 if at_t1[f] else GP11_0)[GP11_KEY[f]] for f in FACTORS}
    return orc.price(st["S"], 95.0, st["tau"], st["r"], st["sigma"], st["q"], "call")


def gp11_book_and_states():
    book = one_option_book(K=95.0, right="call", tau=0.5)
    s0 = snap(T_THU, S=100.0, r=0.05, q=0.02, iv={"OPT": 0.30})
    s1 = snap(T_FRI, S=101.0, r=0.051, q=0.025, iv={"OPT": 0.31})
    return book, A.factor_states(book, s0, s1)


def test_gp11_point_stepwise_and_shapley_match_the_contract_and_the_oracle():
    book, states = gp11_book_and_states()
    assert_close(states.dt, DT_DAY, rtol=1e-15)
    full = A.full_revaluation(book, states)
    sw = A.stepwise_attribution(book, states)
    sh = A.shapley_attribution(book, states)

    # oracle regeneration: step-wise along (t, S, sigma, r, q); Shapley by explicit subsets
    none = dict.fromkeys(FACTORS, False)
    V0, V1 = gp11_value(none), gp11_value(dict.fromkeys(FACTORS, True))
    steps, cur = {}, dict(none)
    for f in FACTORS:
        before = gp11_value(cur)
        cur[f] = True
        steps[f] = gp11_value(cur) - before
    k = len(FACTORS)
    shap = {}
    for f in FACTORS:
        rest = [x for x in FACTORS if x != f]
        terms = []
        for size in range(k):
            w = 1.0 / (k * math.comb(k - 1, size))
            for sub in itertools.combinations(rest, size):
                m = {x: (x in sub) for x in FACTORS}
                terms.append(w * (gp11_value({**m, f: True}) - gp11_value(m)))
        shap[f] = math.fsum(terms)

    printed_sw = dict(t=-0.0248521486, S=0.6642149942, sigma=0.2528819710, r=0.0274072587,
                      q=-0.1676650335)
    printed_sh = dict(t=-0.0247720098, S=0.6603641248, sigma=0.2547530753, r=0.0270879288,
                      q=-0.1654460774)
    assert_close(full.V0, [11.660451871450], atol=1e-9)
    assert_close(full.V1, [12.412438913221], atol=1e-9)
    assert_close(full.full, [0.751987041771], atol=1e-9)
    assert_close(full.full, [V1 - V0], atol=1e-12)
    for f in FACTORS:
        c = COMPONENT[f]
        assert_close(sw.components[c], [printed_sw[f]], atol=1e-9, label=f"stepwise {c}")
        assert_close(sh.components[c], [printed_sh[f]], atol=1e-9, label=f"shapley {c}")
        assert_close(sw.components[c], [steps[f]], atol=1e-12, label=f"stepwise {c} vs oracle")
        assert_close(sh.components[c], [shap[f]], atol=1e-12, label=f"shapley {c} vs oracle")
    bound = per_position_bound(full.V0, full.V1, 1.0)
    for res in (sw, sh):
        total = sum(np.asarray(v, float) for v in res.components.values())
        assert np.all(np.abs(total - full.full) <= bound), (res.method, total - full.full)

    # an unlisted moving factor (q) becomes "other" (the last-step form) and still telescopes
    sh4 = A.shapley_attribution(book, states, factors=("t", "S", "sigma", "r"))
    assert_close(sh4.components["other"], [-0.1676650335], atol=1e-9)
    listed = sum(np.asarray(sh4.components[COMPONENT[f]], float) for f in ("t", "S", "sigma", "r"))
    assert_close(listed, [0.919652], atol=1e-6)            # what the four would claim without it
    assert np.all(np.abs(listed + sh4.components["other"] - full.full) <= bound)
    assert np.all(A.has_flag(sh4.flags, "unlisted_factor_moved"))


@pytest.mark.parametrize("variant", ["four_leg", "near_zero_net"])
def test_four_leg_structure_telescopes_per_position_and_at_structure_level(variant):
    shares = 100.0 if variant == "four_leg" else near_zero_shares()
    book = four_leg_book(shares)
    s0, s1 = four_leg_snapshots()
    states = A.factor_states(book, s0, s1)
    N, V0, V1 = four_leg_oracle(shares)
    full = A.full_revaluation(book, states)
    assert_close(full.full, N * (V1 - V0), atol=1e-12 * float(np.max(np.abs(N * V0))))
    bound = per_position_bound(V0, V1, N)
    for res in (A.stepwise_attribution(book, states), A.shapley_attribution(book, states)):
        total = sum(np.asarray(v, float) for v in res.components.values())
        assert np.all(np.abs(total - full.full) <= bound), (res.method, total - full.full)
        if variant == "near_zero_net":
            # GP-19 failure mode: the structure's net P&L is ~0, so the bound is on Σ|N V|
            scale = math.fsum(np.abs(N * V0))
            err = abs(math.fsum(total) - math.fsum(full.full))
            assert err <= 1e-12 * scale, (res.method, err, scale)
    if variant == "four_leg":
        # contract §7 printed values (3 dp): leg ΔV, net, book value and net delta (options only)
        assert_close(N[:4] * (V1[:4] - V0[:4]), [20.152, -14.106, 6.007, -2.085], atol=5e-4)
        assert_close(math.fsum(N[:4] * (V1[:4] - V0[:4])), 9.968, atol=5e-4)
        assert_close(math.fsum(N[:4] * V0[:4]), 150.31, atol=5e-3)
        deltas = [orc.delta(X0["S"], g[3], 1.0, X0["r"], X0["sigma"], X0["q"], g[2]) for g in LEGS]
        assert_close(math.fsum(N[:4] * np.array(deltas)), 37.706, atol=5e-4)
    else:
        assert_close(shares, -33.228, atol=5e-4)


def test_attribute_end_to_end_default_config_four_leg_plus_shares():
    book = four_leg_book(100.0)
    s0, s1 = four_leg_snapshots()
    res = A.attribute(book, s0, s1)                       # Taylor B at t0 + Shapley cross-check
    N, V0, V1 = four_leg_oracle(100.0)
    pids = [g[0] for g in LEGS] + ["X-SH"]

    assert isinstance(res.dt, float)
    assert_close(res.dt, DT_DAY, rtol=1e-15)
    assert res.day_count == "ACT/365F" and res.tau_source == "expiry_at"
    assert res.point_in_time is True
    assert res.config.method == "taylor" and res.config.level == "B"
    assert set(np.unique(res.method)) == {"taylor", "shapley"}

    vals = np.asarray(res.value, float)
    for m in ("taylor", "shapley"):
        for i, pid in enumerate(pids):
            sel = (res.method == m) & (res.position_id == pid)
            explain = vals[sel & (res.role == "explain")]
            resid = vals[sel & (res.role == "residual")]
            actual = vals[sel & (res.role == "actual")]
            assert resid.size == 1 and actual.size == 1, (m, pid)
            b = per_position_bound(V0[i], V1[i], N[i])
            # additivity: Σ explain + residual = actual
            assert abs(math.fsum(explain) + resid[0] - actual[0]) <= b, (m, pid)
            # the model actual is the full revaluation N (V1 - V0)
            assert_close(actual[0], N[i] * (V1[i] - V0[i]), atol=1e-12 * abs(N[i] * V0[i]))
            if m == "shapley":
                assert abs(resid[0]) <= b, (pid, resid[0])        # revaluation: residual-free
            elif pid != "X-SH":
                assert abs(resid[0]) <= 1e-2 * math.fsum(np.abs(explain)), (pid, resid[0])
        # equity: delta (Taylor) / spot (Shapley) = E ΔS, every other explain component 0
        sel = (res.method == m) & (res.position_id == "X-SH") & (res.role == "explain")
        comp = dict(zip(res.component[sel], vals[sel]))
        lead = "delta" if m == "taylor" else "spot"
        assert_close(comp.pop(lead), 100.0 * 0.3, rtol=1e-12)
        assert all(abs(v) <= 1e-12 * 100.0 * 100.3 for v in comp.values()), comp

    # §9.4 identity with no position changes and no fund cash: ΔNAV = Σ N (V1 - V0)
    prim = res.method == "taylor"
    nav_terms = vals[prim & np.isin(res.role, ("actual", "event", "cash"))]
    nav = math.fsum(N * (V1 - V0))
    assert abs(math.fsum(nav_terms) - nav) <= 1e-12 * math.fsum(np.abs(N * V1)), (nav_terms, nav)
    fin = prim & (res.component == "financing")
    assert np.all(A.has_flag(res.flags[fin], "financing_not_supplied"))

    # structure totals are the sums of the rows (Pivot round trip) and of the legs
    for m in ("taylor", "shapley"):
        pv = res.totals(by=("structure_id",), method=m, roles=("explain", "residual", "actual"))
        labels = [tuple(r) for r in np.asarray(pv.index_labels, object)]
        g = labels.index(("4LEG",))
        for j, c in enumerate(pv.columns):
            rows = vals[(res.method == m) & (res.structure_id == "4LEG") & (res.component == c)
                        & np.isin(res.role, ("explain", "residual", "actual"))]
            ref = math.fsum(rows)
            assert abs(pv.values[g, j] - ref) <= 1e-12 * max(math.fsum(np.abs(rows)), 1.0), c
        j = list(pv.columns).index("actual")
        assert_close(pv.values[g, j], nav, rtol=1e-12)

    # labels: options carry the pricer's Q, equity and cash rows are "traded", never P
    for lab in np.unique(res.measure):
        validate_measure(str(lab))
        assert not str(lab).startswith("P"), lab
    assert set(res.measure[np.isin(res.position_id, [g[0] for g in LEGS])]) == {"Q"}
    assert set(res.measure[res.position_id == "X-SH"]) == {"traded"}
    assert set(res.measure[res.role == "cash"]) == {"traded"}


def test_monte_carlo_row_shapley_telescopes_under_crn_and_records_one_seed():
    book = one_option_book(K=100.0, right="call", tau=0.5)
    s0 = snap(T_THU, S=100.0, r=0.05, q=0.02, iv={"OPT": 0.20})
    s1 = snap(T_FRI, S=101.0, r=0.05, q=0.02, iv={"OPT": 0.21})
    pol = E.PricingPolicy(european=E.PricerSpec("monte_carlo", {"n_paths": 2000}))
    states = A.factor_states(book, s0, s1, policy=pol)
    sh = A.shapley_attribution(book, states, policy=pol, seed=None)
    base = sh.diagnostics["seed"]
    assert isinstance(base, int) and base >= 0
    full = A.full_revaluation(book, states, policy=pol, seed=base)
    total = sum(np.asarray(v, float) for v in sh.components.values())
    assert np.all(np.abs(total - full.full) <= per_position_bound(full.V0, full.V1, 1.0))
    assert np.all(A.has_flag(sh.flags, "monte_carlo"))
    again = A.shapley_attribution(book, states, policy=pol, seed=base)
    for c, v in sh.components.items():
        assert_close(again.components[c], v, rtol=1e-15, atol=1e-300, label=c)


# ============================================================================ 2. residual order
H4 = np.array([1.0, 0.5, 0.25, 0.125])


@pytest.mark.parametrize("point", [dict(sigma=0.2, K=100.0, r=0.0, q=0.0),
                                   dict(sigma=0.2, K=105.0, r=0.05, q=0.0),
                                   dict(sigma=0.540370243444252, K=100.0, r=0.0, q=0.0)])
@pytest.mark.parametrize("direction", [+1.0, -1.0])
def test_level_a_pure_spot_order_on_the_gp24_window(point, direction):
    S, tau = 100.0, 0.25
    g0, v0 = oracle_greeks(S, point["K"], tau, point["r"], point["sigma"], point["q"], "call")
    dS = direction * H4 / 100.0 * S                       # ΔS = 1%, .5%, .25%, .125% of S
    full = orc.price(S + dS, point["K"], tau, point["r"], point["sigma"], point["q"], "call") - v0
    tt = A.taylor_terms(g0, dS=dS, dsigma=0.0, dt=0.0, level="A")
    slope = loglog_slope(H4, full - tt.total)
    assert 2.85 <= slope <= 3.15, slope                    # GP-24: measured 2.926-3.060


JOINT_POINTS = (dict(sigma=0.2, K=100.0, tau=0.25, r=0.0, q=0.0),
                dict(sigma=0.2, K=105.0, tau=0.25, r=0.05, q=0.02),
                dict(sigma=0.3, K=95.0, tau=0.5, r=0.05, q=0.02),
                dict(sigma=0.540370243444252, K=100.0, tau=0.138793726912051, r=0.0, q=0.0))


def test_level_b_joint_rays_order_and_gp26_criterion():
    S = 100.0
    rows = []
    for p in JOINT_POINTS:
        g0, v0 = oracle_greeks(S, p["K"], p["tau"], p["r"], p["sigma"], p["q"], "call")
        for sS, sv in itertools.product((+1.0, -1.0), repeat=2):
            dS, dsig = sS * 2.0 * H4, sv * 0.01 * H4          # h (±2% S, ±1 vol point)
            full = orc.price(S + dS, p["K"], p["tau"], p["r"], p["sigma"] + dsig, p["q"],
                             "call") - v0
            res_b = full - A.taylor_terms(g0, dS=dS, dsigma=dsig, dt=0.0, level="B").total
            res_a = full - A.taylor_terms(g0, dS=dS, dsigma=dsig, dt=0.0, level="A").total
            rows.append((loglog_slope(H4, res_b), loglog_slope(H4, res_a),
                         abs(res_b[-1]) < abs(res_a[-1])))
    slopes_b, slopes_a, b_wins = map(np.array, zip(*rows))
    assert slopes_b.size == 16
    assert np.all((slopes_b >= 2.85) & (slopes_b <= 3.15)), slopes_b    # measured 2.927-3.047
    assert np.all(slopes_a <= 2.6), slopes_a                            # measured 1.358-2.460
    assert b_wins.all(), b_wins                                         # GP-26 at h = .125


# ============================================================================ 3. goldens
SIGMA_INF = math.sqrt(2.0 * 29.2 / (100.0**2 * 0.02))     # GP-05 closed form = sqrt(0.292)
TAU_INF = 15.0 / (100.0**2 * SIGMA_INF * 0.02)            # = 0.075 / sigma


def test_inferred_parameters_are_the_gp05_closed_form():
    assert_close(A.INFERRED_SIGMA, SIGMA_INF, rtol=1e-12)
    assert_close(A.INFERRED_TAU, TAU_INF, rtol=1e-12)
    assert_close([A.INFERRED_SIGMA, A.INFERRED_TAU], [0.540370243444252, 0.138793726912051],
                 rtol=1e-12)


INFOGRAPHIC_EXPECTED = {
    "portfolio_delta": 50.0, "pnl_delta_up": 50.0, "pnl_delta_down": -50.0, "new_delta_up": 0.52,
    "new_delta_down": 0.48, "new_portfolio_delta": 52.0, "portfolio_vega": 15.0,
    "pnl_vega_up": 15.0, "pnl_vega_down": -15.0, "portfolio_theta": -8.0,
    "pnl_delta_gamma_up": 51.0, "pnl_delta_gamma_down": -49.0, "pnl_combined_raw": 58.0,
    "pnl_combined_display": 58.0, "raw_vega_per_option": 15.0, "raw_theta_per_option": -29.2,
}


def test_infographic_reproduction_matches_the_contract_table():
    table = A.reproduce_infographic()
    validate_measure(table.measure)
    for key, expected in INFOGRAPHIC_EXPECTED.items():
        assert_close(table.get(key).value, expected, rtol=1e-12, label=key)
    # the trap: 100 x 0.15 x 0.01 = 0.15 must never appear as a portfolio or P&L number
    for row in table.rows:
        if row.key.startswith(("pnl_", "portfolio_")):
            assert abs(row.value - 0.15) > 1e-9 * 0.15, row.key
    # the same 58 straight from the kernel with the raw Greeks (F-1..F-3 readings)
    g = GreekVector(delta=0.5, gamma=0.02, vega=15.0, theta=-29.2)
    tt = A.taylor_terms(g, dS=1.0, dsigma=0.01, dt=DT_DAY, N=100.0, level="A")
    assert isinstance(tt.total, float)
    assert_close(tt.total, 58.00000000000001, rtol=1e-12)
    assert_close([tt.components[c] for c in ("delta", "gamma", "vega", "theta")],
                 [50.0, 1.0, 15.0, -8.0], rtol=1e-12)


GP08_ROWS = (  # (ΔS, Δσ) -> full / A / A+vanna+volga / true B   (contract §6, ERRATA GP-08/GP-22)
    ((1.0, 0.0), (47.0335339505, 47.1080494399, 47.1080494399, 47.0686160971)),
    ((1.0, 0.01), (61.7295027542, 61.8955529726, 61.9681041618, 61.9286708191)),
    ((5.0, 0.01), (300.6585878377, 301.5910963124, 301.9593975723, 301.7622308585)),
    ((-10.0, 0.0), (-445.0997366269, -449.3921558840, -449.3921558840, -448.9978224565)),
    ((-10.0, 0.05), (-384.0103139020, -375.4546382202, -379.1861723148, -378.7918388872)),
)


def test_gp08_corrected_taylor_accuracy_table():
    tab = A.taylor_accuracy_table()
    printed = np.array([r[1] for r in GP08_ROWS])
    got = np.column_stack([tab.full, tab.level_a, tab.a_vanna_volga, tab.level_b])
    assert_close(got, printed, rtol=1e-9)
    # in-test regeneration from the oracle at the unrounded inferred state
    S = K = 100.0
    N, dt = 100.0, DT_DAY
    g = orc.greeks(S, K, TAU_INF, 0.0, SIGMA_INF, 0.0, "call")
    regen = []
    for (dS, dv), _ in GP08_ROWS:
        full = N * (orc.price(S + dS, K, TAU_INF - dt, 0.0, SIGMA_INF + dv, 0.0, "call")
                    - g["value"])
        a = N * (g["delta"] * dS + 0.5 * g["gamma"] * dS**2 + g["vega"] * dv + g["theta"] * dt)
        avv = a + N * (g["vanna"] * dS * dv + 0.5 * g["volga"] * dv**2)
        b = avv + N * g["charm"] * dS * dt                 # Δr = Δq = 0
        regen.append((full, a, avv, b))
    assert_close(got, np.array(regen), rtol=1e-9)


def book_a(*, beta=None, beta_measure="P", as_of=T_FRI):
    kw = {}
    if beta is not None:
        kw = dict(beta_u=beta, beta_source="test_p3_contract", beta_measure=beta_measure)
    return E.Book.from_arrays(
        position_id=["P1", "P2", "P3"], instrument_id=["A-C-100", "A-P-95", "A-SH"],
        underlying_id="A", quantity=[10.0, -5.0, 300.0], as_of=as_of,
        kind=["option", "option", "equity"], right=["call", "put", ""],
        strike=[100.0, 95.0, np.nan], expiry=[0.5, 0.5, np.nan], fund_id="F1", **kw)


def snapshot_a(as_of=T_FRI):
    return MarketSnapshot(as_of, {"A": 100.0}, 0.05, div_yield={"A": 0.02},
                          implied_vol={"A-C-100": 0.20, "A-P-95": 0.22}, source="test_p3_contract")


def book_a_oracle():
    N = np.array([1000.0, -500.0, 300.0])
    g1 = orc.greeks(100.0, 100.0, 0.5, 0.05, 0.20, 0.02, "call")
    g2 = orc.greeks(100.0, 95.0, 0.5, 0.05, 0.22, 0.02, "put")
    eq = dict.fromkeys(g1, 0.0) | {"delta": 1.0, "value": 100.0}
    return N, [g1, g2, eq]


def test_book_a_aggregation_matches_the_contract_and_hand_computed_sums():
    ex = E.exposure(book_a(), snapshot_a(), order=2)
    tab = ex.table("book")
    N, gs = book_a_oracle()
    printed = {  # net / gross of N·Greek (contract §2)
        "delta": (1016.5342477936874, 1016.5342477936874), "gamma": (16.31466611271715,
                                                                      38.67692271121163),
        "vega": (15196.553282792425, 39795.03554113636), "theta": (-4709.950779305196,
                                                                   9044.513076940271),
        "rho": (33496.93440917525, 33496.93440917525), "vanna": (206.6887764728516,
                                                                 344.1677485326734),
        "volga": (-8955.178636003653, 10673.665786751426)}
    for f, (net, gross) in printed.items():
        contrib = [N[i] * gs[i][f] for i in range(3)]
        assert tab.raw_net[f].shape == (1,), f                          # L9
        assert_close(tab.raw_net[f], [net], rtol=1e-12, label=f"{f} net")
        assert_close(tab.raw_gross[f], [gross], rtol=1e-12, label=f"{f} gross")
        assert_close(tab.raw_net[f], [math.fsum(contrib)], rtol=1e-12, label=f"{f} vs oracle")
        assert_close(tab.raw_gross[f], [math.fsum(map(abs, contrib))], rtol=1e-12)
    # display views (default ConventionSet: per vol point, per calendar day, per 1% rate)
    S = 100.0
    hand = {
        "delta_dollars": math.fsum(N[i] * gs[i]["delta"] * S for i in range(3)),
        "gamma_pnl_1pct": math.fsum(N[i] * 0.5 * gs[i]["gamma"] * (0.01 * S) ** 2
                                    for i in range(3)),
        "vega": math.fsum(N[i] * gs[i]["vega"] * 0.01 for i in range(3)),
        "theta": math.fsum(N[i] * gs[i]["theta"] / 365.0 for i in range(3)),
        "rho": math.fsum(N[i] * gs[i]["rho"] * 0.01 for i in range(3)),
    }
    printed_display = {"delta_dollars": 101653.42477936874, "gamma_pnl_1pct": 8.157333056358574,
                       "vega": 151.96553282792428, "theta": -12.903974737822455,
                       "rho": 334.9693440917525}
    for k, v in printed_display.items():
        assert_close(tab.display_net[k], [v], rtol=1e-12, label=k)
        assert_close(tab.display_net[k], [hand[k]], rtol=1e-12, label=f"{k} vs hand")
    assert_close(tab.display_gross["gamma_pnl_1pct"], [19.338461355605816], rtol=1e-12)
    assert_close(tab.display_gross["vega"], [397.95035541136366], rtol=1e-12)
    pos = ex.table("position")
    assert [tuple(r) for r in pos.labels] == [("P1",), ("P2",), ("P3",)]
    assert_close(pos.display_net["delta_dollars"],
                 [56448.49344925214, 15204.931330116591, 30000.0], rtol=1e-12)
    cash = E.exposure(book_a(), snapshot_a(), order=2, conventions=ConventionSet(gamma="cash_1pct"))
    cg = cash.table("book").display_net["cash_gamma_1pct"]
    assert_close(cg, [1631.4666112717146], rtol=1e-12)
    assert_close(cg, 200.0 * tab.display_net["gamma_pnl_1pct"], rtol=1e-12)   # MS-11: 200x


def test_fund_b_cross_underlying_rules():
    book = E.Book.from_arrays(
        position_id=["P1", "P2", "P3", "P4"],
        instrument_id=["A-C-100", "A-P-95", "A-SH", "B-C-420"],
        underlying_id=["A", "A", "A", "B"], quantity=[10.0, -5.0, 300.0, 2.0], as_of=T_FRI,
        kind=["option", "option", "equity", "option"], right=["call", "put", "", "call"],
        strike=[100.0, 95.0, np.nan, 420.0], expiry=[0.5, 0.5, np.nan, 0.25], fund_id="F1")
    s = MarketSnapshot(T_FRI, {"A": 100.0, "B": 400.0}, 0.05, div_yield={"A": 0.02, "B": 0.0},
                       implied_vol={"A-C-100": 0.20, "A-P-95": 0.22, "B-C-420": 0.25})
    fund = E.exposure(book, s, order=2).table("fund")
    assert fund.raw_applicable.tolist() == [False]
    assert np.isnan(fund.raw_net["delta"]).all()                         # underlying units: n/a
    gB = orc.greeks(400.0, 420.0, 0.25, 0.05, 0.25, 0.0, "call")
    N, gs = book_a_oracle()
    vega = math.fsum([N[i] * gs[i]["vega"] for i in range(3)] + [200.0 * gB["vega"]])
    assert_close(fund.raw_net["vega"], [vega], rtol=1e-12)               # currency: summed
    printed = {"delta_dollars": 134444.83104725348, "gamma_pnl_1pct": 20.596449933225784,
               "vega": 307.4544937887644, "theta": -38.31883113006907}
    for k, v in printed.items():
        assert_close(fund.display_net[k], [v], rtol=1e-12, label=k)


def test_spot_zero_row_makes_every_display_value_missing():
    """Contract §2 "Spot 0": raw fields aggregate normally; ALL display values of the row are NaN,
    counted in n_missing and listed (greeks.units requires S > 0). Regression: display vega, theta
    and rho used to stay finite (for a put at S = 0, theta = rK e^{-r tau} and rho are nonzero) and
    uncounted, because their display factors do not involve S."""
    book = E.Book.from_arrays(position_id=["Z-P", "Z-C"], instrument_id=["Z-P", "Z-C"],
                              underlying_id="Z", quantity=[2.0, 1.0], as_of=T_FRI,
                              right=["put", "call"], strike=[100.0, 100.0], expiry=[0.5, 0.5])
    s = MarketSnapshot(T_FRI, {"Z": 0.0}, 0.05, div_yield={"Z": 0.02},
                       implied_vol={"Z-P": 0.2, "Z-C": 0.2})
    ex = E.exposure(book, s, order=1)
    assert ex.diagnostics["display_spot_zero"] == ["Z-P", "Z-C"]
    for lev in ("position", "book"):
        tab = ex.table(lev)
        assert np.all(np.isfinite(tab.raw_net["theta"])) and np.all(np.isfinite(tab.raw_net["rho"]))
        for k, arr in tab.display_net.items():
            if arr is None:
                continue
            assert np.isnan(arr).all(), (lev, k, arr)
            assert np.isnan(tab.display_gross[k]).all(), (lev, k)
        for k in tab.display_net:
            if tab.display_net[k] is not None:
                assert int(np.sum(tab.n_missing[f"display:{k}"])) == 2, (lev, k)
    # the put's raw theta at S = 0 is the bond term r K e^{-r tau} != 0 (so "finite" was not "0")
    pos = ex.table("position")
    i = [tuple(r) for r in pos.labels].index(("Z-P",))
    assert_close(pos.raw_net["theta"][i] / 200.0, 0.05 * 100.0 * math.exp(-0.05 * 0.5), rtol=1e-12)


def test_infographic_book_aggregates_to_the_printed_display_values():
    book = E.Book.from_arrays(position_id=["INF"], instrument_id=["INF-C"], underlying_id="U",
                              quantity=[100.0], multiplier=1.0, as_of=T_FRI, right=["call"],
                              strike=[100.0], expiry=[TAU_INF])
    g = GreekVector(**{k: np.array([v]) for k, v in
                       dict(delta=0.5, gamma=0.02, vega=15.0, theta=-29.2).items()})
    tab = E.aggregate(book, g, spot=100.0, measure="Q").table("book")
    for k, v in dict(delta_units=50.0, gamma_units=2.0, vega=15.0, theta=-8.0).items():
        assert_close(tab.display_net[k], [v], rtol=1e-12, label=k)
    for k, arr in tab.display_net.items():
        if arr is not None and np.all(np.isfinite(arr)):
            assert not np.any(np.abs(arr - 0.15) <= 1e-12 * 0.15), k     # the 0.15 trap


def test_single_call_scenario_grid_golden_and_level_b_errors():
    book = one_option_book(K=100.0, right="call", tau=0.5, as_of=T_FRI, with_expiry_at=False)
    s = snap(T_FRI, S=100.0, r=0.05, q=0.02, iv={"OPT": 0.20})
    ds = np.array([-0.10, -0.05, 0.0, 0.05, 0.10])
    dv = np.array([-0.05, 0.0, 0.05])
    grid = E.revalue_grid(book, s, spot_shocks=ds, vol_shocks=dv)
    printed = [[-5.2249410537, -4.2242799163, -3.1108097278],
               [-3.7596179872, -2.4691953320, -1.1575760243],
               [-1.3730013995, 0.0, 1.3754056729],
               [1.9125135184, 3.1505197711, 4.4556607728],
               [5.9095328422, 6.8788051306, 8.0153772613]]
    assert grid.pnl.shape == (5, 3) and isinstance(grid.base_value, float)    # L9
    assert_close(grid.pnl, printed, rtol=1e-9, atol=1e-9)
    base = orc.price(100.0, 100.0, 0.5, 0.05, 0.2, 0.02, "call")
    regen = orc.price(100.0 * (1.0 + ds[:, None]), 100.0, 0.5, 0.05, 0.2 + dv[None, :], 0.02,
                      "call") - base
    assert_close(grid.pnl, regen, rtol=1e-12, atol=1e-9)
    assert_close(grid.base_value, base, rtol=1e-12)
    err = {(0.10, 0.0): -1.408339e-01, (0.0, 0.05): -4.581021e-04, (-0.10, -0.05): 4.532040e-01,
           (-0.05, 0.0): 9.531910e-03}
    for (a, b), v in err.items():
        i, j = int(np.argmin(np.abs(ds - a))), int(np.argmin(np.abs(dv - b)))
        assert_close(grid.error[i, j], v, rtol=1e-6, label=f"error at {(a, b)}")


def test_translate_book_a_elasticity_signs_beta_and_labels():
    tr = translate(book_a(beta=1.10), snapshot_a())
    for f in ("delta_notional", "omega", "beta_opt", "beta_adjusted_notional"):
        assert getattr(tr, f).shape == (3,), f                          # L9
    assert_close(tr.delta_notional, [56448.49344925214, 15204.931330116591, 30000.0], rtol=1e-12)
    assert_close(tr.omega, [8.949232487696419, -9.225849938560286, 1.0], rtol=1e-12)
    assert tr.omega[0] > 1.0 and tr.omega[1] < 0.0 and not tr.omega_masked.any()
    N, gs = book_a_oracle()
    omega_oracle = [100.0 * gs[i]["delta"] / gs[i]["value"] for i in range(2)]
    assert_close(tr.omega[:2], omega_oracle, rtol=1e-12)
    assert_close(tr.beta_opt[:2], [9.844155736466062, -10.148434932416315], rtol=1e-12)
    assert_close(tr.beta_adjusted_notional, [62093.34279417736, 16725.424463128253, 33000.0],
                 rtol=1e-12)
    assert list(tr.beta_measure) == ["P"] * 3
    tot = tr.totals(by=("underlying_id",))
    assert_close(tot["beta"]["net"]["beta_adjusted_notional"], [111818.76725730562], rtol=1e-12)
    assert list(tot["beta"]["measure"]) == ["P"]
    pricing_labels = {lab for t in tot["pricing"]["measures"] for lab in t}
    assert pricing_labels == {"Q", "traded"}, pricing_labels             # P never enters


GRID_S_OVER_K = (0.5, 0.8, 0.9, 1.0, 1.1, 1.25, 2.0)
GRID_T = (1.0 / 365.0, 0.1, 0.5, 1.0, 3.0)
GRID_SIGMA = (0.05, 0.2, 0.6)
GRID_Q = (0.0, 0.03)
GRID_R = (-0.01, 0.0, 0.05)


def test_elasticity_property_grid_calls_above_one_puts_negative():
    m, T, sig, q, r = (a.ravel() for a in np.meshgrid(GRID_S_OVER_K, GRID_T, GRID_SIGMA, GRID_Q,
                                                       GRID_R, indexing="ij"))
    K, S = 100.0, 100.0 * m
    for right in ("call", "put"):
        V = np.asarray(orc.price(S, K, T, r, sig, q, right))
        D = np.asarray(orc.delta(S, K, T, r, sig, q, right))
        omega, masked = E.elasticity(V, D, spot=S)
        assert omega.shape == S.shape == masked.shape                   # R1
        np.testing.assert_array_equal(masked, ~(V > 1e-12 * S))
        assert np.isnan(omega[masked]).all()
        live = omega[~masked]
        if right == "call":
            assert np.all(live > 1.0), live.min()
            assert_close(live.min(), 1.4109, atol=5e-5)
        else:
            assert np.all(live < 0.0), live.max()
    # BS-17 cell: V = 0.0 exactly in double precision -> masked, never a huge plausible Ω
    v17 = orc.price(90.0, 100.0, 1.0 / 365.0, 0.05, 0.05, 0.0, "call")
    assert 0.0 <= v17 <= 1e-12 * 90.0                       # contract §4: V underflows to 0.0
    om, mk = E.elasticity(v17, orc.delta(90.0, 100.0, 1.0 / 365.0, 0.05, 0.05, 0.0, "call"),
                          spot=90.0)
    assert bool(mk) and math.isnan(om)


def test_parity_residual_is_zero_on_a_synthetic_chain():
    S, r, q = 100.0, 0.05, 0.02                             # q > 0 and b = r - q != r
    taus = [0.25, 1.0]
    strikes = [80.0, 90.0, 100.0, 110.0, 120.0]
    chain = bs_chain(S, r, q, 0.2, taus, strikes, rel_spread=0.02, noise=0.0)
    pq = E.parity_quality(chain)
    assert pq.measure == "traded"
    assert pq.n_pairs == len(taus) * len(strikes) and pq.n_breach == 0 and pq.n_excluded == 0
    bound = 1e-12 * (S + pq.K * np.maximum(pq.tau, 1.0))
    assert np.all(np.abs(pq.residual) <= bound), np.abs(pq.residual).max()
    assert set(pq.status) == {"ok"}
    # the contract's model pair from the oracle: C - P = S e^{-q tau} - K e^{-r tau}
    C = orc.price(100.0, 110.0, 1.0, 0.05, 0.2, 0.02, "call")
    P = orc.price(100.0, 110.0, 1.0, 0.05, 0.2, 0.02, "put")
    assert_close([C, P], [5.18858175378017, 11.803951118183186], rtol=1e-12)
    assert abs(C - P - (100.0 * math.exp(-0.02) - 110.0 * math.exp(-0.05))) <= 1e-12 * 210.0


# ============================================================================ 4. cross-cutting
def test_p_labels_never_enter_q_sums():
    book = book_a(beta=1.10)
    ex = E.exposure(book, snapshot_a(), order=2)
    labels = set(ex.measures) | {lab for lev in ("position", "underlying", "fund", "book")
                                 for t in ex.table(lev).measures for lab in t}
    assert labels == {"Q", "traded"}, labels
    for lab in labels:
        validate_measure(lab)
    # mixed P labels inside one beta sum raise instead of adding "P" to "P-forecast:..."
    mixed = E.Book.from_arrays(
        position_id=["P1", "P2"], instrument_id=["A-C-100", "A-P-95"], underlying_id="A",
        quantity=[10.0, -5.0], as_of=T_FRI, right=["call", "put"], strike=[100.0, 95.0],
        expiry=[0.5, 0.5], beta_u=[1.1, 1.1], beta_source="test",
        beta_measure=["P", "P-forecast:capm"])
    tr = translate(mixed, snapshot_a())
    with pytest.raises(ValueError):
        tr.totals(by=("underlying_id",))
    # §2 "P labels never enter" exposure: a pricing spec cannot declare a P measure
    with pytest.raises(ValueError):
        E.PricerSpec(lambda S, K, T, r, sigma, q, right: S, model_id="f", measure="P")


def test_r1_kernel_shapes_and_l9_book_shapes():
    g = GreekVector(delta=0.5, gamma=0.02, vega=15.0, theta=-29.2)
    tt = A.taylor_terms(g, dS=1.0, dsigma=0.01, dt=DT_DAY, level="A")
    assert isinstance(tt.total, float)
    assert all(isinstance(v, float) for v in tt.components.values())
    g1 = GreekVector(**{k: np.array([v]) for k, v in
                        dict(delta=0.5, gamma=0.02, vega=15.0, theta=-29.2).items()})
    tt1 = A.taylor_terms(g1, dS=np.array([1.0]), dsigma=0.01, dt=DT_DAY, level="A")
    assert isinstance(tt1.total, np.ndarray) and tt1.total.shape == (1,)
    assert isinstance(E.delta_notional(0.5, spot=100.0), float)
    assert E.delta_notional(np.array([0.5]), spot=100.0).shape == (1,)
    om, mk = E.elasticity(10.0, 0.5, spot=100.0)
    assert isinstance(om, float)
    om1, mk1 = E.elasticity(np.array([10.0]), np.array([0.5]), spot=100.0)
    assert om1.shape == mk1.shape == (1,)
    gt = A.gamma_theta(gamma=0.02, theta=-7.0, delta=0.5, value=10.0, S0=100.0, sigma0=0.2,
                       dS=1.0, dt=DT_DAY, r=0.05, q=0.02)
    assert isinstance(gt.gamma_theta_net, float) and isinstance(gt.carry, float)
    assert isinstance(A.bsm_theta_tt(100.0, 100.0, 0.25, 0.05, 0.2), float)

    # L9: a one-position book gives (1,) arrays everywhere, scalar summaries are floats
    book = one_option_book(K=100.0, right="call", tau=0.5)
    s0 = snap(T_THU, S=100.0, r=0.05, q=0.02, iv={"OPT": 0.20})
    s1 = snap(T_FRI, S=101.0, r=0.05, q=0.02, iv={"OPT": 0.21})
    ex = E.exposure(book, s0)
    for lev in ("position", "book"):
        assert ex.table(lev).raw_net["delta"].shape == (1,)
        assert ex.table(lev).n_positions.shape == (1,)
    tr = translate(book, s0)
    assert tr.omega.shape == tr.delta_notional.shape == (1,)
    st = A.factor_states(book, s0, s1)
    assert st.S0.shape == st.sigma1.shape == (1,) and isinstance(st.dt, float)
    rv = A.shapley_attribution(book, st)
    assert rv.full.shape == (1,) and rv.flags.shape == (1,) and rv.flags.dtype == np.uint32
    assert all(np.asarray(v).shape == (1,) for v in rv.components.values())
    grid = E.revalue_grid(book, s0, spot_shocks=[-0.05, 0.0, 0.05], vol_shocks=[0.0, 0.01])
    assert grid.pnl.shape == grid.n_invalid.shape == (3, 2) and isinstance(grid.base_value, float)
    res = A.attribute(book, s0, s1)
    assert isinstance(res.dt, float) and res.value.ndim == 1 and res.flags.dtype == np.uint32


def test_seeds_resolve_once_and_reproduce_with_crn_position_seeds():
    book = E.Book.from_arrays(position_id=["M1", "M2"], instrument_id=["M-C", "M-P"],
                              underlying_id="M", quantity=[1.0, -2.0], as_of=T_FRI,
                              right=["call", "put"], strike=[100.0, 95.0], expiry=[0.5, 0.25])
    s = MarketSnapshot(T_FRI, {"M": 100.0}, 0.03, div_yield={"M": 0.01},
                       implied_vol={"M-C": 0.25, "M-P": 0.3})
    pol = E.PricingPolicy(european=E.PricerSpec("monte_carlo", {"n_paths": 2000}))

    a = E.price_snapshot(book, s, policy=pol, seed=11)
    b = E.price_snapshot(book, s, policy=pol, seed=11)
    assert_close(a.value, b.value, rtol=1e-15)
    assert a.diagnostics["seed"] == 11 and a.diagnostics["crn"] is True
    for pid in ("M1", "M2"):                                       # 128-bit blake2b (L12)
        want = int.from_bytes(hashlib.blake2b(f"11\x1f{pid}".encode("utf-8"),
                                              digest_size=16).digest(), "little")
        assert a.diagnostics["position_seeds"][pid] == want, pid
    # position order does not matter
    rev = E.price_snapshot(book.select(np.array([1, 0])), s, policy=pol, seed=11)
    assert_close(rev.value[::-1], a.value, rtol=1e-15)
    # a different seed gives a different (independent) estimate
    c = E.price_snapshot(book, s, policy=pol, seed=12)
    assert np.all(np.abs(c.value - a.value) > 0.0)
    # seed=None records the drawn base; replaying it reproduces the call
    d = E.price_snapshot(book, s, policy=pol, seed=None)
    assert d.diagnostics["seed_drawn"] is True
    replay = E.price_snapshot(book, s, policy=pol, seed=d.diagnostics["seed"])
    assert_close(replay.value, d.value, rtol=1e-15)
    # a Generator resolves to int.from_bytes(gen.bytes(16), "little"), once per call
    e = E.price_snapshot(book, s, policy=pol, seed=np.random.default_rng(5))
    assert e.diagnostics["seed"] == int.from_bytes(np.random.default_rng(5).bytes(16), "little")
    assert e.diagnostics["seed_from_generator"] is True
    base, info = E.resolve_book_seed(7)
    assert base == 7 and info["seed_drawn"] is False
