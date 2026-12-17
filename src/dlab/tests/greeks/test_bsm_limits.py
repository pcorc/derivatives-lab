"""dlab.greeks.bsm degenerate limits for every Greek to third order (contract §4, owner decision R2;
catalog BS.C03, GV.C01 'no NaN/inf on the tau/sigma edge grid'; ERRATA BS-14, MS-13, GP-14,
GV-03, GV-18, MS-20).

Expected values are the closed-form limits written out in this file (``_flat_table`` /
``_expiry_table``, derived as sigma -> 0+ / T -> 0+ limits of the live formulas) and are checked
numerically against the live formulas just above the thresholds, which in turn are checked
against finite differences in test_bsm_fd.py.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.greeks import bsm
from dlab.models import black_scholes as bs
from dlab.tests._helpers import assert_close

RIGHTS = ("call", "put")
FIELDS3 = bsm.ORDER_FIELDS[3]
PHI0 = 1.0 / math.sqrt(2.0 * math.pi)
NAN = math.nan

# An exact forward kink with b != 0 (S e^{-qT} == K e^{-rT} AND ln(S/K) + bT == 0 in floats):
KINK_B = dict(S=90.0, K=100.0, T=1.0, r=-math.log(0.9), q=0.0)


def _w(right):
    return 1.0 if right == "call" else -1.0


def _flat_table(S, K, T, r, q, right, kink):
    """sigma -> 0+ limits (FLAT branch). ``kink``: True at a true forward kink (then I = 1/2)."""
    w = _w(right)
    eq, er = math.exp(-q * T), math.exp(-r * T)
    gap = S * eq - K * er
    b = r - q
    if kink:
        ind = 0.5
    else:
        x = math.log(S / K) + b * T if S > 0 else -math.inf
        sgn = math.copysign(1.0, gap) if gap != 0.0 else math.copysign(1.0, x if x != 0 else b)
        ind = 1.0 if w * sgn > 0 else 0.0
    vega0 = S * eq * math.sqrt(T) * PHI0
    out = {
        "price": max(w * gap, 0.0) if not kink else 0.0,
        "delta": w * eq * ind, "theta": w * (q * S * eq - r * K * er) * ind,
        "rho": w * K * T * er * ind, "epsilon": -w * S * T * eq * ind,
        "gamma": NAN if kink else 0.0, "vega": vega0 if kink else 0.0,
        "vanna": 0.5 * eq * PHI0 * math.sqrt(T) if kink else 0.0, "volga": 0.0,
        "charm": (NAN if (kink and b != 0.0) else w * q * eq * ind),
        "veta": ((vega0 * (q + 0.5 * b) - S * eq * PHI0 / (2.0 * math.sqrt(T)) if T > 0 else NAN)
                 if kink else 0.0),
        "speed": NAN if kink else 0.0, "zomma": NAN if kink else 0.0,
        "color": NAN if kink else 0.0, "ultima": -0.25 * vega0 * T if kink else 0.0,
    }
    out["rho_b"] = -T * out["price"]
    return out


def _expiry_table(S, K, r, q, right):
    """T -> 0+ limits with sigma > 0 (EXPIRED branch, values at T = 0)."""
    w = _w(right)
    at = S == K
    ind = 0.5 if at else (1.0 if w * (S - K) > 0 else 0.0)
    nan_at = NAN if at else 0.0
    return {
        "price": max(w * (S - K), 0.0), "delta": w * ind, "gamma": nan_at, "vega": 0.0,
        "theta": NAN if at else w * (q * S - r * K) * ind, "rho": 0.0, "epsilon": 0.0,
        "rho_b": 0.0, "vanna": 0.0, "volga": 0.0,
        "charm": NAN if at else w * q * ind, "veta": nan_at, "speed": nan_at, "zomma": nan_at,
        "color": nan_at, "ultima": 0.0,
    }


def _dlab(S, K, T, r, sigma, q, right, order=3):
    res = bsm.price(S, K, T, r, sigma, q, right, greeks=True, order=order)
    out = {f: getattr(res.greeks, f) for f in bsm.ORDER_FIELDS[order]}
    out["price"] = res.price
    out["rho_b"] = res.greeks.extras["rho_b"]
    return out, res.diagnostics


def _check(actual, expected, label, atol=1e-12, rtol=1e-12):
    """NaN-aware: an expected NaN (Dirac / divergent cell, R2) must be NaN."""
    if isinstance(expected, float) and math.isnan(expected):
        assert np.isnan(actual), f"{label}: expected NaN (divergent cell), got {actual!r}"
    else:
        assert_close(actual, expected, atol=atol, rtol=rtol, label=label)


# --------------------------------------------------------------------------- FLAT branch

@pytest.mark.parametrize("right", RIGHTS)
@pytest.mark.parametrize("sigma", [0.0, 1e-13, 1e-12])
@pytest.mark.parametrize("S, K, T, r, q", [
    (99.0, 100.0, 1.0, 0.05, 0.00), (100.0, 103.0, 1.0, 0.05, 0.02),  # BS-14, MS-13
    (101.0, 100.0, 0.5, 0.00, 0.05), (120.0, 100.0, 3.0, 0.03, 0.01),
    (80.0, 100.0, 0.25, 0.03, 0.01), (100.0, 99.0, 2.0, -0.01, 0.02),
    (0.0, 100.0, 1.0, 0.05, 0.02), (0.0, 100.0, 0.0, 0.05, 0.02),       # S = 0 (any T)
    (100.0, 100.0, 0.0, 0.05, 0.02), (100.0, 100.0, 0.0, 0.02, 0.05),  # T = 0 ties: sign(r - q)
    (105.0, 100.0, 0.0, 0.05, 0.02),
])
def test_flat_branch_off_kink_every_field(S, K, T, r, q, sigma, right):
    """sigma <= 1e-12 or S = 0, off the forward kink: every field equals its sigma -> 0+ limit
    (forward moneyness; higher-order Greeks 0, charm = w q e_q I, epsilon = -w S T e_q I)."""
    out, _ = _dlab(S, K, T, r, sigma, q, right)
    exp = _flat_table(S, K, T, r, q, right, kink=False)
    for name in exp:
        _check(out[name], exp[name], f"{right} {name} S={S} K={K} T={T} sigma={sigma}")


@pytest.mark.parametrize("right", RIGHTS)
@pytest.mark.parametrize("sigma", [0.0, 1e-12])
@pytest.mark.parametrize("case", ["b_nonzero", "b_zero", "b_zero_T0"])
def test_flat_branch_at_forward_kink_r2(case, sigma, right):
    """R2 at a true forward kink: gamma, speed, zomma, color NaN (divergent), charm NaN iff
    b != 0, veta NaN at T = 0; finite one-sided limits elsewhere (table in bsm docstring);
    a diagnostics warning names the cell."""
    if case == "b_nonzero":
        p = dict(KINK_B)
    elif case == "b_zero":
        p = dict(S=100.0, K=100.0, T=1.0, r=0.05, q=0.05)
    else:
        p = dict(S=100.0, K=100.0, T=0.0, r=0.03, q=0.03)
    out, diag = _dlab(p["S"], p["K"], p["T"], p["r"], sigma, p["q"], right)
    exp = _flat_table(p["S"], p["K"], p["T"], p["r"], p["q"], right, kink=True)
    for name in exp:
        _check(out[name], exp[name], f"kink {case} {right} {name}", atol=1e-13, rtol=1e-13)
    warns = diag.get("warnings", [])
    assert any("forward-ATM" in m and "gamma" in m and "NaN" in m for m in warns), warns


KINK_B0 = dict(S=100.0, K=100.0, T=1.0, r=0.05, q=0.05)     # exact forward kink with b = 0


@pytest.mark.parametrize("right", RIGHTS)
@pytest.mark.parametrize("cell", ["b_nonzero", "b_zero"])
def test_kink_finite_limits_are_the_live_sigma_to_0_limits(cell, right):
    """The finite kink entries (vega, vanna, veta, ultima, volga, delta, theta, rho, epsilon,
    rho_b, price; and charm when b = 0) are the sigma -> 0+ limits of the LIVE formulas at the
    kink point (sigma = 1e-6, 3e-6 where b != 0: O(sigma) error); the NaN entries grow without bound as sigma -> 0.
    The expected values are both the table (``_flat_table``, written from the closed forms) and
    the live branch (an independent code path)."""
    p = KINK_B if cell == "b_nonzero" else KINK_B0
    b0 = cell == "b_zero"
    at0, _ = _dlab(p["S"], p["K"], p["T"], p["r"], 0.0, p["q"], right)
    live, _ = _dlab(p["S"], p["K"], p["T"], p["r"], 1e-6, p["q"], right)
    # b != 0: the live vanna carries x / sigma^2; one ulp of ln(0.9) in x is 2.8e-5 relative at sigma 1e-6 (> rtol),
    # 3.1e-6 at 3e-6, where the O(sigma) error is 1.2e-6 (b = 0 has x = 0 exactly)
    live3, _ = _dlab(p["S"], p["K"], p["T"], p["r"], 1e-6 if b0 else 3e-6, p["q"], right)
    table = _flat_table(p["S"], p["K"], p["T"], p["r"], p["q"], right, kink=True)
    finite = ["delta", "vega", "theta", "rho", "epsilon", "vanna", "veta", "ultima"]
    if b0:
        finite.append("charm")           # w q e_q / 2: finite only where b = 0 (review m5)
    for name in finite:
        # theta's live phi term -S e_q phi sigma / (2 sqrt T) is O(sigma) in absolute terms
        atol = 1e-4 if name == "theta" else 1e-9
        assert_close(live3[name], at0[name], rtol=1e-5, atol=atol, label=f"kink {name}")
        _check(at0[name], table[name], f"kink table {name}", atol=1e-13, rtol=1e-13)
    for name in ("price", "rho_b", "volga"):
        assert_close(live[name], at0[name], atol=1e-4, label=f"kink {name} -> 0")
    prev = None
    divergent = ("gamma", "speed", "zomma", "color") + (() if b0 else ("charm",))
    for s in (1e-3, 1e-4, 1e-5):
        cur, _ = _dlab(p["S"], p["K"], p["T"], p["r"], s, p["q"], right)
        if prev is not None:
            for name in divergent:
                assert abs(cur[name]) > 5.0 * abs(prev[name]), f"{name} must diverge at the kink"
        prev = cur


# --------------------------------------------------------------------------- EXPIRED branch

@pytest.mark.parametrize("right", RIGHTS)
@pytest.mark.parametrize("T", [0.0, 1e-13, 1e-12])
def test_expired_branch_every_field(T, right):
    """sigma > 0, T <= 1e-12: spot moneyness at T = 0. At S = K gamma, theta, charm, veta, speed,
    zomma, color are NaN (divergent, R2 / GV-03 rates) and a warning names the cell; vega, vanna,
    volga, ultima -> 0 (MS-20, GV-03)."""
    K, r, q, sigma = 100.0, 0.05, 0.02, 0.25
    for S in (80.0, 95.0, 100.0, 105.0, 120.0):
        out, diag = _dlab(S, K, T, r, sigma, q, right)
        exp = _expiry_table(S, K, r, q, right)
        for name in exp:
            _check(out[name], exp[name], f"T={T} {right} {name} S={S}")
        if S == K:
            assert any("T=0 at S=K" in m and "gamma" in m for m in diag.get("warnings", []))


# --------------------------------------------------------------------------- continuity

@pytest.mark.crossval
@pytest.mark.parametrize("right", RIGHTS)
def test_expired_strike_finite_entries_are_the_live_T_to_0_limits(right):
    """Review m5: the finite EXPIRED-at-strike entries (price 0, delta w/2, vega, rho, epsilon,
    rho_b, vanna, volga, ultima all 0) are the T -> 0+ limits of the LIVE formulas at S = K: the
    live values approach the table at rate T^1/2 (price, vega ~ S sigma sqrt(T) phi(0); delta - w/2
    ~ d1 ~ sqrt(T); rho, epsilon ~ T)."""
    S = K = 100.0
    r, q, sigma = 0.05, 0.02, 0.25
    table = _expiry_table(S, K, r, q, right)
    at0, _ = _dlab(S, K, 0.0, r, sigma, q, right)
    finite = ("price", "delta", "vega", "rho", "epsilon", "rho_b", "vanna", "volga", "ultima")
    for name in finite:
        _check(at0[name], table[name], f"strike table {name}")
    for T in (1e-6, 1e-8, 1e-10):
        live, _ = _dlab(S, K, T, r, sigma, q, right)
        scale = math.sqrt(T)
        for name in finite:
            # |live - limit| <= C sqrt(T) with C from the leading term (S sigma phi(0) ~ 10, else
            # <= 1); 20 sqrt(T) bounds every entry with margin
            assert abs(live[name] - table[name]) <= 20.0 * scale * (S if name in (
                "price", "vega", "rho", "epsilon", "rho_b") else 1.0), (name, T, live[name])


@pytest.mark.crossval
@pytest.mark.parametrize("right", RIGHTS)
@pytest.mark.parametrize("pair", [(1e-9, 0.0), (1e-11, 1e-12)])
def test_no_jump_across_sigma_threshold_any_order(pair, right):
    """GP-14 extended to third order: live (sigma = 1e-9 / 1e-11) == FLAT (0 / 1e-12) off the
    forward kink, for every field."""
    s_live, s_dead = pair
    S = np.linspace(50.0, 150.0, 41)
    K, r, q = 100.0, 0.05, 0.02
    for T in (0.05, 1.0, 2.0):
        keep = np.abs(np.log(S / K) + (r - q) * T) > 1e-6
        a, _ = _dlab(S[keep], K, T, r, s_live, q, right)
        b, _ = _dlab(S[keep], K, T, r, s_dead, q, right)
        for name in a:
            assert_close(a[name], b[name], atol=1e-10, label=f"{name} sigma {s_live} vs {s_dead}")


@pytest.mark.crossval
@pytest.mark.parametrize("right", RIGHTS)
@pytest.mark.parametrize("pair", [(1e-8, 0.0), (1e-11, 1e-12)])
def test_no_jump_across_T_threshold_any_order(pair, right):
    """Live (T = 1e-8 / 1e-11) == EXPIRED (T = 0 / 1e-12) off the strike for every field (the
    live price at T = 1e-8 differs by the O(rT) discounting only)."""
    t_live, t_dead = pair
    S = np.array([80.0, 95.0, 105.0, 120.0])
    a, _ = _dlab(S, 100.0, t_live, 0.05, 0.25, 0.02, right)
    b, _ = _dlab(S, 100.0, t_dead, 0.05, 0.25, 0.02, right)
    for name in a:
        assert_close(a[name], b[name], atol=1e-5, label=f"{name} T {t_live} vs {t_dead}")


@pytest.mark.crossval
def test_expired_strike_divergence_rates_gv03():
    """GV-03 rates at S = K (sigma .25): gamma, charm, speed, zomma, veta ~ T^-1/2, color ~
    T^-3/2; vanna ~ T^1/2 -> 0 (bounded, not divergent) -- consistent with NaN / 0 at T = 0."""
    T = np.array([1e-4, 1e-6, 1e-8])
    out, _ = _dlab(100.0, 100.0, T, 0.05, 0.25, 0.02, "call")
    slopes = {n: np.polyfit(np.log(T), np.log(np.abs(out[n])), 1)[0]
              for n in ("gamma", "charm", "speed", "zomma", "veta", "color", "vanna")}
    for n in ("gamma", "charm", "speed", "zomma", "veta"):
        assert_close(slopes[n], -0.5, atol=0.02, label=f"{n} rate")
    assert_close(slopes["color"], -1.5, atol=0.02, label="color rate")
    assert_close(slopes["vanna"], 0.5, atol=0.02, label="vanna rate")


# --------------------------------------------------------------------------- edge grid

@pytest.mark.invariant
def test_edge_grid_no_nan_or_inf_except_documented_dirac_cells():
    """Catalog GV.C01: on the tau/sigma edge grid (tau, sigma in {0, 1e-13, 1e-12, 1e-11, 1e-8,
    small, normal}, S in {0, 70, 100, 130, forward-kink}, several carries, both rights) every
    field is finite, except exactly the documented R2 cells (FLAT forward kink; EXPIRED S = K)."""
    taus = np.array([0.0, 1e-13, 1e-12, 1e-11, 1e-8, 1 / 252, 1.0])
    sigs = np.array([0.0, 1e-13, 1e-12, 1e-11, 1e-8, 0.05, 0.3])
    K = 100.0
    for (r, q) in [(0.05, 0.02), (0.03, 0.03), (0.0, 0.0), (KINK_B["r"], 0.0)]:
        Ss = np.array([0.0, 70.0, 90.0, 100.0, 130.0])
        S, T, s = (x.ravel() for x in np.meshgrid(Ss, taus, sigs, indexing="ij"))
        for right in RIGHTS:
            with warnings.catch_warnings():          # review m5: no RuntimeWarning anywhere
                warnings.simplefilter("error", RuntimeWarning)
                out, _ = _dlab(S, K, T, r, s, q, right)
            flat = (s <= 1e-12) | (S == 0.0)
            # the forward-kink cells by construction (S = K with r = q; KINK_B), not by a float gap == 0.0, which
            # one ulp of exp / log flips; the library's kink is a 16 eps band (``_forward_side``)
            kink = flat & (((S == K) & (r == q))
                           | ((r == KINK_B["r"]) & (S == KINK_B["S"]) & (T == KINK_B["T"])))
            strike = ~flat & (T <= 1e-12) & (S == K)
            b = r - q
            allowed = {
                "gamma": kink | strike, "theta": strike, "speed": kink | strike,
                "zomma": kink | strike, "color": kink | strike,
                "charm": (kink & (b != 0.0)) | strike, "veta": (kink & (T == 0.0)) | strike,
            }
            for name, val in out.items():
                bad = ~np.isfinite(val)
                ok_nan = allowed.get(name, np.zeros_like(bad))
                assert not np.any(bad & ~ok_nan), (
                    f"{right} r={r} q={q} {name}: non-finite outside the Dirac cells at "
                    f"S={S[bad & ~ok_nan][:3]} T={T[bad & ~ok_nan][:3]} "
                    f"sigma={s[bad & ~ok_nan][:3]}")
                assert not np.any(np.isinf(val)), f"{name}: inf is never returned"
                assert np.all(np.isnan(val[ok_nan])), f"{name}: documented Dirac cell not NaN"


@pytest.mark.invariant
@pytest.mark.parametrize("right", RIGHTS)
def test_pde_holds_in_every_finite_limit_cell(right):
    """In the FLAT branch (sigma = 0, gamma term 0) the PDE theta + b S delta - r V = 0 and its
    S-derivative charm + (b - r) delta = 0 hold cell by cell; in finite EXPIRED cells too."""
    S = np.array([0.0, 50.0, 99.0, 99.5, 100.0, 101.0, 150.0])
    K, r, q = 100.0, 0.05, 0.02
    for T in (0.0, 1e-13, 0.3, 2.0):
        out, _ = _dlab(S, K, T, r, 0.0, q, right)
        res = out["theta"] + (r - q) * S * out["delta"] - r * out["price"]
        assert_close(res, 0.0, atol=1e-12 * K, label=f"PDE sigma=0 T={T}")
        assert_close(out["charm"] + (r - q - r) * out["delta"], 0.0, atol=1e-14,
                     label=f"d/dS PDE sigma=0 T={T}")


# --------------------------------------------------------------------------- R2 at the pricer level

@pytest.mark.parametrize("right", RIGHTS)
def test_black_scholes_dirac_gamma_is_nan_r2(right):
    """Owner decision R2 (behaviour change): black_scholes.price gamma at T = 0, S = K (sigma > 0)
    and at the sigma = 0 forward kink was 0 (Phase 1) and is now NaN, with the cell flagged."""
    res = bs.price(np.array([90.0, 100.0]), 100.0, 0.0, 0.05, 0.25, 0.02, right=right, greeks=True)
    assert np.isnan(res.greeks.gamma[1]) and res.greeks.gamma[0] == 0.0
    assert any("T=0 at S=K" in m for m in res.diagnostics["warnings"])
    kink = bs.price(100.0, 100.0, 1.0, 0.05, 0.0, 0.05, right=right, greeks=True)
    assert np.isnan(kink.greeks.gamma)
    assert any("forward-ATM" in m for m in kink.diagnostics["warnings"])
    # Phase 1 smooth sigma = 0 cell at S = K with r != q keeps gamma = 0 (not a kink)
    smooth = bs.price(100.0, 100.0, 0.0, 0.05, 0.0, 0.02, right=right, greeks=True)
    assert smooth.greeks.gamma == 0.0 and "warnings" not in smooth.diagnostics
