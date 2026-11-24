"""Self-test of the Phase 4 golden oracle ``dlab.tests._p4_oracle`` (contract §1.2; gate G0).

The oracle is the source of every Phase 4 golden, so it is validated here without reference to the
code it will judge:

1. independence: it imports only numpy / scipy / stdlib and the repo's Lewis oracle (never dlab's
   engines); its BSM agrees with the separately written ``_p3_oracle`` (two transcriptions);
2. the contract §1.2 table, each at its stated point: Lewis with the BS CF vs the closed form
   (<= 5e-14 S), Merton series vs Lewis-Merton (<= 1e-12), the own Gil-Pelaez Heston vs
   ``heston_call_lewis`` (<= 1e-10), CRR / LR / FDM at S = K = 100 (<= 5e-3 / 5e-6 / 5e-3; measured
   +1.828e-3 / -4.640e-7 / -8.645e-4), ``oracle_solve_plug`` skew vs the constant (1e-9), the deep
   call vs forward intrinsic at sigma .16 (0 within 1e-12), the deep put value at sigma 1.0
   (2.2928e-5, rtol 1e-4; ERRATA DO-26);
3. model-free identities: put-call parity, Greeks vs central differences of the oracle's own price,
   the T3 centre cell, payoff slopes and the plateaus as values of nav_T;
4. every golden constant recomputed from the oracle's inputs (catches a transcription error or a
   silent change of the oracle), and its agreement with the contract's printed digits (S15: the
   printed strings are documentation; the 1e-8 cap checks use these constants).

Mock-ATM errors (documentation, not bounds; CRR and PDE errors scale with S): CRR-801 +1.362e-2,
LR-801 -3.46e-6, FDM 301x200 -6.444e-3 (call) and -6.498e-3 (put).

Sources: Phase 4 interface contract §1.2, §1.4, §0.3 (S15), §0.4, Appendix A (G1-G35); ERRATA
DO-01, DO-02, DO-04, DO-05, DO-06, DO-08, DO-09, DO-13, DO-16, DO-24, DO-25, DO-26, MC8, MC9,
MS-03, MS-26, HP-01, GV-02.
"""
from __future__ import annotations

import ast
import math
import pathlib
import sys

import numpy as np
import pytest

from dlab.tests import _p3_oracle as P3
from dlab.tests import _p4_oracle as O
from dlab.tests._helpers import assert_close
from dlab.tests.oracles.heston_lewis import heston_call_lewis

S0, R, Q, T, M = 745.38, 0.042, 0.0118, 1.0, 0.9889
ATM, SL, FL = 0.16, 0.55, 0.09
KD, KA, KB = 0.01 * S0, 1.0 * S0, 0.9 * S0
HES = dict(kappa=2.0, theta=0.0256, xi=0.5, rho=-0.7, v0=0.0256)
MER = dict(lam=0.5, muj=-0.08, dlt=0.15)
TAU5 = 307 / 365
L_B, REF_B, T_B = 739.17, 734.53, 367 / 365
KB4 = (7.39, 739.17, 665.25, 865.49)
RB4 = ("call", "put", "put", "call")
SB4 = (1, 1, -1, -1)


def _skew_pf(atm=ATM, slope=SL, floor=FL, F=None, S=S0, TT=T, r=R, q=Q, bumps=None, level=None):
    """price_fn(K, cp) for BS with skew marks; ``bumps`` maps a role to an absolute vol shift
    (DO-03: fixed legs at their own strike only, "cap" for every trial call strike)."""
    F = O.forward(S, r, q, TT) if F is None else F
    bumps = bumps or {}
    L = S if level is None else level
    roles = {0.01 * L: "deep", 1.0 * L: "buffer_start", 0.9 * L: "buffer_end"}

    def pf(K, cp):
        role = roles.get(K, "cap" if cp == 1 else None)
        return O.bs(S, K, TT, r, q, O.skew(K, atm, slope, floor, F) + bumps.get(role, 0.0), cp)
    return pf


F0 = O.forward(S0, R, Q, T)


def _solve(pf, ref=S0, m=M, **kw):
    return O.oracle_solve_plug(pf, ref, m, **kw)


# --------------------------------------------------------------------------------------------- #
# 1. independence
# --------------------------------------------------------------------------------------------- #
def _imports(path: pathlib.Path) -> set[str]:
    mods = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module or "")
    return mods


def test_oracle_imports_only_numpy_scipy_stdlib_and_oracles():
    allowed_dlab = {"dlab.tests._p3_oracle", "dlab.tests.oracles.heston_lewis"}
    for mod in (O, sys.modules[heston_call_lewis.__module__]):
        bad = []
        for name in _imports(pathlib.Path(mod.__file__)):
            top = name.split(".")[0]
            if name in allowed_dlab or top in ("numpy", "scipy", "__future__"):
                continue
            if top in sys.stdlib_module_names:
                continue
            bad.append(name)
        assert not bad, f"{mod.__name__} imports {bad}"


POINTS = [(100.0, 100.0, 1.0, 0.042, 0.0118, 0.16), (100.0, 105.0, 0.5, 0.05, 0.01, 0.22),
          (745.38, 7.4538, 1.0, 0.042, 0.0118, 0.567913),
          (745.38, 862.22, 1.0, 0.042, 0.0118, 0.15),
          (745.38, 670.842, 307 / 365, 0.042, 0.0118, 0.171929), (50.0, 100.0, 2.0, 0.0, 0.03, 0.4),
          (100.0, 90.0, 0.02, -0.01, 0.0, 0.3)]


@pytest.mark.parametrize("S,K,TT,r,q,sig", POINTS)
@pytest.mark.parametrize("cp", ["call", "put"])
def test_bs_matches_the_p3_oracle_transcription(S, K, TT, r, q, sig, cp):
    """Two separately written BSM transcriptions (price and raw Greeks) agree."""
    assert_close(O.bs(S, K, TT, r, q, sig, cp), P3.price(S, K, TT, r, sig, q, cp), atol=1e-13 * S,
                 rtol=1e-13)
    g = O.bs_greeks(S, K, TT, r, q, sig, cp)
    ref = P3.greeks(S, K, TT, r, sig, q, cp)
    for key in ("delta", "gamma", "vega", "theta", "rho", "epsilon", "rho_b"):
        assert_close(g[key], ref[key], rtol=1e-12, atol=1e-12 * max(1.0, abs(ref["value"])),
                     label=key)


@pytest.mark.parametrize("S,K,TT,r,q,sig", POINTS[:5])
def test_bs_greeks_match_central_differences_of_the_oracle_price(S, K, TT, r, q, sig):
    g = O.bs_greeks(S, K, TT, r, q, sig, 1)
    hs, hv, ht, hr = 1e-4 * S, 1e-5, 1e-6 * min(TT, 1.0), 1e-6
    fd = {
        "delta": (O.bs(S + hs, K, TT, r, q, sig, 1) - O.bs(S - hs, K, TT, r, q, sig, 1)) / (2 * hs),
        "vega": (O.bs(S, K, TT, r, q, sig + hv, 1) - O.bs(S, K, TT, r, q, sig - hv, 1)) / (2 * hv),
        "theta": -(O.bs(S, K, TT + ht, r, q, sig, 1)
                   - O.bs(S, K, TT - ht, r, q, sig, 1)) / (2 * ht),
        "rho": (O.bs(S, K, TT, r + hr, q, sig, 1) - O.bs(S, K, TT, r - hr, q, sig, 1)) / (2 * hr),
    }
    for key, v in fd.items():
        assert_close(g[key], v, rtol=1e-6, atol=1e-6 * S, label=key)


# --------------------------------------------------------------------------------------------- #
# 2. the contract §1.2 table
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("S,TT,r,q,sig", [(100.0, 0.5, 0.05, 0.01, 0.22),
                                          (100.0, 1.0, 0.042, 0.0118, 0.16),
                                          (745.38, 1.0, 0.042, 0.0118, 0.16)])
def test_lewis_with_bs_cf_matches_the_closed_form(S, TT, r, q, sig):
    """Lewis single integral with the lognormal CF vs the BS closed form: <= 5e-14 S (measured
    3.1e-16 S), from the 1% strike to 3 S, calls and puts (puts by parity)."""
    for kr in (0.01, 0.5, 0.9, 1.0, 1.1568, 1.5, 3.0):
        for cp in (1, -1):
            assert_close(O.bs_lewis(S, kr * S, TT, r, q, sig, cp),
                         O.bs(S, kr * S, TT, r, q, sig, cp), atol=5e-14 * S,
                         label=f"K/S {kr} cp {cp}")


@pytest.mark.parametrize("sig,lam,muj,dlt,TT,r,q", [(0.22, 0.75, -0.10, 0.25, 0.5, 0.05, 0.01),
                                                    (0.10559356041, 0.5, -0.08, 0.15, 1.0, 0.042,
                                                     0.0118)])
def test_merton_series_matches_lewis_merton(sig, lam, muj, dlt, TT, r, q):
    """Poisson series vs the Lewis integral with the own Merton CF at S = 100: <= 1e-12 absolute
    (measured 2.9e-14)."""
    for kr in (0.01, 0.9, 1.0, 1.2, 1.5):
        for cp in (1, -1):
            a = O.merton_series(100.0, 100.0 * kr, TT, r, q, sig, lam, muj, dlt, cp)
            b = O.merton_lewis(100.0, 100.0 * kr, TT, r, q, sig, lam, muj, dlt, cp)
            assert_close(a, b, atol=1e-12, label=f"K/S {kr} cp {cp}")


@pytest.mark.parametrize("S,TT,r,q,prm", [
    (100.0, 0.5, 0.05, 0.01, dict(kappa=2.0, theta=0.05, xi=0.6, rho=-0.7, v0=0.0484)),
    (745.38, 1.0, 0.042, 0.0118, HES),
])
def test_own_gil_pelaez_heston_matches_heston_call_lewis(S, TT, r, q, prm):
    """The oracle's own Gil-Pelaez P1/P2 (adaptive quadrature from u = 0) vs the repo Lewis
    oracle: <= 1e-10 (measured 4.3e-13, including the 1%-strike call at S = 745.38)."""
    Ks = np.array([0.01, 0.5, 0.9, 1.0, 1.16, 1.5]) * S
    ref = heston_call_lewis(S, Ks, TT, r, q, **prm)
    for K, c in zip(Ks, ref):
        assert_close(O.heston_gp(S, K, TT, r, q, **prm), c, atol=1e-10, label=f"K {K}")
        assert_close(O.heston_lewis(S, K, TT, r, q, **prm), c, atol=1e-15, label="wrapper")


def test_lattices_and_pde_at_the_self_test_point():
    """S = K = 100, T 1, r .042, q .0118, sigma .16, call: CRR-801 <= 5e-3, LR-801 <= 5e-6,
    FDM 301x200 <= 5e-3 (signed measurements +1.828e-3 / -4.640e-7 / -8.645e-4, pinned loosely
    as a regression of the oracle itself)."""
    b = O.bs(100, 100, 1.0, 0.042, 0.0118, 0.16, 1)
    crr = O.crr(100, 100, 1.0, 0.042, 0.0118, 0.16, 801, 1) - b
    lr = O.lr(100, 100, 1.0, 0.042, 0.0118, 0.16, 801, 1) - b
    fdm = O.fdm(100, 100, 1.0, 0.042, 0.0118, 0.16, 1) - b
    assert abs(crr) <= 5e-3 and abs(lr) <= 5e-6 and abs(fdm) <= 5e-3
    assert_close(crr, 1.828e-3, atol=5e-7, label="CRR-801")
    assert_close(lr, -4.640e-7, atol=5e-11, label="LR-801")
    assert_close(fdm, -8.645e-4, atol=5e-8, label="FDM 301x200")


def test_oracle_solve_plug_skew_reproduces_the_constant():
    res = _solve(_skew_pf(F=F0))
    assert_close(res["cap_vs_level"], O.T1["bs_skew"]["cap"], atol=1e-9)
    assert_close(res["cap_vs_reference"], res["cap_vs_level"], atol=1e-15)     # L = ref
    assert abs(res["residual"]) <= 1e-12 * S0


def test_deep_call_equals_forward_intrinsic_at_sigma_016_and_genuine_put_at_sigma_1():
    fi = O.forward_intrinsic(S0, KD, T, R, Q)
    assert_close(O.bs(S0, KD, T, R, Q, 0.16, 1) - fi, 0.0, atol=1e-12)
    assert_close(O.bs(S0, KD, T, R, Q, 1.0, 1) - fi, 2.2928e-5, rtol=1e-4, label="DO-26")
    assert_close(O.MOCK_FORWARD_INTRINSIC, 729.4889822720, atol=1e-10)


def test_legacy_quadrature_reproduces_the_do01_artifact():
    """GL-160 on (0, 200] misprices the 1%-strike call by -8.0345 (ERRATA DO-01); the adaptive rule
    and the Lewis oracle give forward intrinsic to 1e-10 (true deep put 4.1e-12)."""
    fi = O.forward_intrinsic(S0, KD, T, R, Q)
    assert_close(O.heston_gp(S0, KD, T, R, Q, quad="gl", **HES) - fi, -8.0345, atol=1e-4)
    assert_close(O.heston_gp(S0, KD, T, R, Q, **HES) - fi, 0.0, atol=1e-10)
    assert_close(O.heston_lewis(S0, KD, T, R, Q, **HES) - fi, 0.0, atol=1e-10)


# --------------------------------------------------------------------------------------------- #
# 3. identities and validation
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("K", [KD, KB, KA, 866.0])
def test_put_call_parity_per_engine(K):
    fi = O.forward_intrinsic(S0, K, T, R, Q)
    pairs = {
        "bs": (lambda cp: O.bs(S0, K, T, R, Q, 0.16, cp), 1e-12 * S0),
        "crr": (lambda cp: O.crr(S0, K, T, R, Q, 0.16, 801, cp), 1e-9 * S0),
        "lr": (lambda cp: O.lr(S0, K, T, R, Q, 0.16, 801, cp), 1e-9 * S0),
        "fdm": (lambda cp: O.fdm(S0, K, T, R, Q, 0.16, cp), 1e-3 * S0),
        "merton": (lambda cp: O.merton_series(S0, K, T, R, Q, 0.10559356041, cp=cp, **MER),
                   1e-10 * S0),
    }
    for name, (fn, tol) in pairs.items():
        assert_close(fn(1) - fn(-1), fi, atol=tol, label=name)


def test_bs_limits_and_iv_inversion():
    assert O.bs(100, 90, 0.0, 0.05, 0.0, 0.2, "call") == pytest.approx(10.0, abs=1e-15)
    fi = O.forward_intrinsic(100, 90, 1.0, 0.05, 0.01)
    assert O.bs(100, 90, 1.0, 0.05, 0.01, 0.0, "call") == pytest.approx(fi, abs=1e-13)
    assert O.bs(100, 90, 1.0, 0.05, 0.01, 0.0, "put") == pytest.approx(0.0, abs=1e-15)
    for sig in (0.05, 0.16, 0.6):
        p = O.bs(S0, KB, T, R, Q, sig, -1)
        assert_close(O.bs_iv(p, S0, KB, T, R, Q, -1), sig, atol=1e-12)
    sig_d = O.skew(KD, ATM, SL, FL, F0)                                         # at the bound
    assert_close(O.bs_iv(O.bs(S0, KD, T, R, Q, sig_d, 1), S0, KD, T, R, Q, 1), 0.0, atol=1e-15)
    assert math.isnan(O.bs_iv(0.5 * fi, 100, 90, 1.0, 0.05, 0.01, 1))          # below the bound
    assert_close(O.SKEW_ATM_PUT_IV, 0.1626576, atol=5e-8)


def test_input_validation():
    with pytest.raises(ValueError):
        O.lr(100, 100, 1.0, 0.05, 0.0, 0.2, 800, 1)                          # even steps
    with pytest.raises(ValueError):
        O.fdm(100, 100, 1.0, 0.05, 0.0, 0.2, 1, n_space=300)                 # even nodes
    for bad in (0, 2, True, "Call", 1.0):
        with pytest.raises(ValueError):
            O.bs(100, 100, 1.0, 0.05, 0.0, 0.2, bad)
    with pytest.raises(ValueError):
        O.variance_matched_sigma(0.10, lam=1.0, mu_j=-0.1, delta=0.2)         # radicand <= 0
    with pytest.raises(ValueError):
        O.oracle_solve_plug(lambda K, cp: O.bs(S0, K, T, R, Q, 0.16, cp), S0, 1.02)   # c* < 0
    with pytest.raises(ValueError):
        O.heston_gp(S0, S0, T, R, Q, quad="simpson", **HES)


def test_skew_marks_and_shapes():
    assert isinstance(O.skew(S0, ATM, SL, FL, F0), float)
    arr = O.skew(np.array([KB, KA]), ATM, SL, FL, F0)
    assert isinstance(arr, np.ndarray) and arr.shape == (2,)
    for x, w in ((0.9, 0.171929), (1.0, 0.162658), (1.1568, 0.149840), (0.01, 0.567913)):
        assert_close(O.skew(x * S0, ATM, SL, FL, F0), O.MOCK_MARKS[x], rtol=1e-15)
        assert f"{O.MOCK_MARKS[x]:.6f}" == f"{w:.6f}"                          # MC8
    assert_close(O.skew(3 * S0, ATM, SL, FL, F0), FL, rtol=1e-15)              # floored wing


def test_t3_centre_cell_ordering_and_sticky_strike():
    """Centre cell 0 (identical revaluation); DO-25 row ordering P&L(-3) > P&L(0) > P&L(+3) in every
    spot row (short vega throughout); the grid matches the constant."""
    sig = [O.skew(K, 0.155, SL, FL, O.forward(S0, R, Q, TAU5)) for K in KB4]
    g = O.t3_grid(KB4, RB4, SB4, contracts=206, spot=S0, T=TAU5, r=R, q=Q, sigmas=sig,
                  spot_shocks=(-0.10, -0.05, -0.02, 0.0, 0.02, 0.05, 0.10),
                  vol_shocks=(-0.03, 0.0, 0.03))
    pnl = g["pnl"]
    scale = math.fsum(abs(n) * O.bs(S0, K, TAU5, R, Q, s, cp)
                      for K, cp, n, s in zip(KB4, RB4, g["units"], sig))
    assert pnl.shape == (7, 3)
    assert_close(pnl[3, 1], 0.0, atol=1e-12 * scale, label="centre cell")
    assert np.all(pnl[:, 0] > pnl[:, 1]) and np.all(pnl[:, 1] > pnl[:, 2])
    assert_close(pnl, np.array(O.T3_PNL), rtol=1e-12, atol=1e-9)
    assert_close(g["base_value"], O.T3_BASE_VALUE_USD, rtol=1e-13)
    assert_close(np.array(g["units"]), np.array([20600.0, 20600.0, -20600.0, -20600.0]),
                 rtol=1e-15)


@pytest.mark.parametrize("case", ["mock", "ticket_b"])
def test_payoff_slopes_and_plateaus(case):
    """nav_T has slopes in {0, 1} off the kinks and equals the closed-form plateaus (DO-04, D7)."""
    if case == "mock":
        Ks, ref, st = (KD, KA, KB, O.T1["bs_skew"]["plug"]), S0, O.MOCK_SLEEVE_D7
        strikes, rights = (Ks[0], Ks[1], Ks[2], Ks[3]), ("call", "put", "put", "call")
    else:
        strikes, rights, ref = KB4, RB4, REF_B
        st = O.sleeve(REF_B, M, T_B, R)
        Ks = (KB4[0], KB4[1], KB4[2], KB4[3])
    sides = SB4
    ST = np.linspace(0.3 * ref, 1.6 * ref, 2001)
    nav = O.nav_T(ST, strikes, rights, sides, st)
    slope = np.diff(nav) / np.diff(ST)
    kinks = np.array(strikes)
    clean = ~np.any((ST[:-1, None] < kinks) & (ST[1:, None] > kinks), axis=1)
    off = np.minimum(np.abs(slope[clean]), np.abs(slope[clean] - 1.0))
    assert off.max() <= 1e-12
    assert np.all(np.abs(np.diff(nav)) <= np.abs(np.diff(ST)) * (1 + 1e-12))
    K_d, K_a, K_b, K_c = Ks
    pl = O.plateaus(K_d, K_a, K_b, K_c, ref, st)
    assert_close(O.nav_T(1.5 * K_c, strikes, rights, sides, st) / ref - 1, pl["upside"], atol=1e-14)
    assert_close(O.nav_T(0.5 * (K_a + K_b), strikes, rights, sides, st) / ref - 1, pl["buffer"],
                 atol=1e-14)
    S_low = 0.8 * K_b
    assert_close(O.nav_T(S_low, strikes, rights, sides, st) / ref - S_low / ref,
                 pl["shift_below_buffer_end"], atol=1e-14)


# --------------------------------------------------------------------------------------------- #
# 4. golden constants: recomputed from the inputs, and against the contract's printed digits
# --------------------------------------------------------------------------------------------- #
def test_input_constants_are_the_contract_inputs():
    assert O.MOCK["tag"] == "PROPOSED" and O.TICKET_A["tag"] == O.TICKET_B["tag"] == "OBSERVED"
    assert O.F5["tag"] == "INFERRED" and O.F1["tag"] == "SPEC"
    assert O.TICKET_B["strike_setting_level_tag"] == "INFERRED"
    assert_close(np.array(O.TICKET_B["strikes"]), np.array(KB4), rtol=1e-15)
    assert O.TICKET_B["sides"] == SB4 and O.TICKET_B["rights"] == RB4
    assert O.TICKET_A["contracts"] == 15997 and O.TICKET_B["contracts"] == 206
    assert_close(O.TICKET_A["T_dates"], 364 / 365, rtol=1e-15)
    assert_close(O.TICKET_B["T_dates"], 367 / 365, rtol=1e-15)
    assert_close(O.CONTRACT_MULTIPLIER, 100.0, rtol=1e-15)
    with pytest.raises(TypeError):
        O.MOCK["spot"] = 1.0                                                  # read-only


def test_derived_mock_scalars():
    assert_close(O.MOCK_F0, S0 * math.exp((R - Q) * T), rtol=1e-15)
    assert_close(O.MOCK_FORWARD_INTRINSIC, S0 * math.exp(-Q) - KD * math.exp(-R), rtol=1e-15)
    assert_close(O.MOCK_BUDGET, M * S0, rtol=1e-15)
    assert_close(O.MOCK_SLEEVE_STATIC, (1 - M) * S0, rtol=1e-15)
    assert_close(O.MOCK_SLEEVE_D7, (1 - M) * S0 * math.exp(R), rtol=1e-15)
    assert_close(O.MERTON_SIGMA_DIFF, math.sqrt(0.16**2 - 0.5 * (0.08**2 + 0.15**2)), rtol=1e-15)
    assert f"{O.MOCK_F0:.10f}" == "768.2338319210"
    assert f"{O.MOCK_SLEEVE_D7:.8f}" == "8.62861482"
    assert f"{O.MERTON_SIGMA_DIFF:.11f}" == "0.10559356041"


T1_ENGINES = {
    "bs_flat": lambda K, cp: O.bs(S0, K, T, R, Q, 0.16, cp),
    "crr801": lambda K, cp: O.crr(S0, K, T, R, Q, 0.16, 801, cp),
    "lr801": lambda K, cp: O.lr(S0, K, T, R, Q, 0.16, 801, cp),
    "fdm301": lambda K, cp: O.fdm(S0, K, T, R, Q, 0.16, cp),
    "bs_skew": _skew_pf(F=F0),
    "merton": lambda K, cp: O.merton_series(S0, K, T, R, Q, O.MERTON_SIGMA_DIFF, cp=cp, **MER),
    "merton_sigma_0_1055936": lambda K, cp: O.merton_series(S0, K, T, R, Q, 0.1055936, cp=cp,
                                                            **MER),
    "heston": lambda K, cp: O.heston_lewis(S0, K, T, R, Q, cp=cp, **HES),
}
#: contract §6 / §8 printed digits (S15: documentation; checked alongside the 1e-8 constants)
T1_PRINTED = {"bs_flat": ("866.267118", "16.2182"), "crr801": ("866.196911", "16.2088"),
              "lr801": ("866.267129", "16.2182"), "fdm301": ("866.279184", "16.2198"),
              "bs_skew": ("862.223119", "15.6756"), "merton": ("862.825872", "15.7565"),
              "merton_sigma_0_1055936": ("862.825889", "15.7565"),
              "heston": ("848.306606", "13.8086")}


@pytest.mark.parametrize("name", list(T1_ENGINES))
def test_t1_constants_recomputed(name):
    res = _solve(T1_ENGINES[name])
    c = O.T1[name]
    assert_close(res["plug"], c["plug"], atol=1e-9, label="plug")
    assert_close(res["cap_vs_level"], c["cap"], atol=1e-11, label="cap")
    for key in ("c_star", "fixed", "C_d", "P_a", "P_b"):
        assert_close(res[key], c[key], atol=1e-10, label=key)
    plug, cap = T1_PRINTED[name]
    assert f"{c['plug']:.6f}" == plug and f"{100 * c['cap']:.4f}" == cap


def test_t1_informational_and_t2_constants_recomputed():
    fi = O.MOCK_FORWARD_INTRINSIC
    info = {
        "fdm401": lambda K, cp: O.fdm(S0, K, T, R, Q, 0.16, cp, n_space=401),
        "fdm301_deep_forward_intrinsic": lambda K, cp: (fi if (cp == 1 and K == KD)
                                                        else O.fdm(S0, K, T, R, Q, 0.16, cp)),
        "heston_legacy_gl160": lambda K, cp: O.heston_gp(S0, K, T, R, Q, cp=cp, quad="gl", **HES),
    }
    for name, fn in info.items():
        # the GL-160 nodes of numpy's leggauss differ at ulp level between numpy 1.26 and 2.x and
        # the artifact's shallow root (c* 1.69) amplifies that to ~1e-11 of cap; never pinned
        tol = 1e-9 if name == "heston_legacy_gl160" else 1e-11
        assert_close(_solve(fn)["cap_vs_level"], O.T1_INFORMATIONAL[name]["cap"], atol=tol,
                     label=name)
    assert f"{100 * O.T1_INFORMATIONAL['heston_legacy_gl160']['cap']:.6f}" == "23.615758"
    t2 = {"base": _solve(_skew_pf(F=F0))["cap_vs_level"]}
    for role in ("deep", "buffer_start", "buffer_end", "cap"):
        t2[role] = _solve(_skew_pf(F=F0, bumps={role: 0.01}))["cap_vs_level"]
    t2["parallel"] = _solve(_skew_pf(F=F0, bumps=dict.fromkeys(
        ("deep", "buffer_start", "buffer_end", "cap"), 0.01)))["cap_vs_level"]
    printed = {"base": "15.675644", "deep": "15.675644", "buffer_start": "14.015418",
               "buffer_end": "17.025119", "cap": "17.143854", "parallel": "16.626082"}
    for k, v in t2.items():
        assert_close(v, O.T2[k], atol=1e-11, label=k)
        assert f"{100 * O.T2[k]:.6f}" == printed[k]


def test_d6_and_ticket_b_constants_recomputed():
    printed = {(734.53, "m*ref"): ("845.8980", "14.4389", "15.1618"),
               (739.17, "m*ref"): ("836.4707", "13.1635", "13.8784"),
               (739.17, "m*L"): ("855.8137", "15.7804", "16.5117"),
               (734.53, "m*L"): ("869.1608", "17.5861", "18.3288")}
    for (spot, basis), (plug, cl, cr) in printed.items():
        pf = _skew_pf(S=spot, TT=T_B, level=L_B)
        budget = M * (REF_B if basis == "m*ref" else L_B)
        res = O.oracle_solve_plug(pf, REF_B, M, level=L_B, budget=budget)
        c = O.D6[(spot, basis)]
        assert_close(res["plug"], c["plug"], atol=1e-9)
        assert_close(res["cap_vs_level"], c["cap_vs_level"], atol=1e-11)
        assert_close(res["cap_vs_reference"], c["cap_vs_reference"], atol=1e-11)
        assert (f"{c['plug']:.4f}", f"{100 * c['cap_vs_level']:.4f}",
                f"{100 * c['cap_vs_reference']:.4f}") == (plug, cl, cr)
        obs = O.oracle_solve_plug(pf, REF_B, M, ratios=(7.39 / L_B, 1.0, 665.25 / L_B), level=L_B)
        if basis == "m*ref":
            assert_close(obs["plug"], O.TICKET_B_OBSERVED_STRIKE_PLUGS[spot]["observed"], atol=1e-9)
            assert_close(res["plug"], O.TICKET_B_OBSERVED_STRIKE_PLUGS[spot]["spec_ratio"],
                         atol=1e-9)
            assert_close(obs["K_d"], 7.39, rtol=1e-12)
            assert_close(obs["K_b"], 665.25, rtol=1e-12)
    assert f"{100 * O.TICKET_B_CAP_VS_REFERENCE:.4f}" == "17.8291"
    assert f"{100 * O.TICKET_B_CAP_VS_LEVEL:.4f}" == "17.0894"
    assert f"{(O.TICKET_B_CAP_VS_REFERENCE - O.TICKET_B_CAP_VS_LEVEL) / 1e-4:.2f}" == "73.96"
    assert_close(O.TICKET_B_SLEEVE_60D, O.sleeve(REF_B, M, 60 / 365, R), rtol=1e-15)
    assert f"{O.TICKET_B_SLEEVE_60D:.6f}" == "8.209769"
    assert f"{O.TICKET_B_SLEEVE_STATIC:.6f}" == "8.153283"


def test_plateau_and_greek_constants_recomputed():
    plug = O.T1["bs_skew"]["plug"]
    printed = {("mock", 0.0): ("15.785644", "0.110000", "10.110000"),
               ("mock", R): ("15.833257", "0.157613", "10.157613"),
               ("ticket_b", 0.0): ("17.933002", "0.735611", "10.167493"),
               ("ticket_b", R): ("17.980882", "0.783490", "10.215372")}
    for (name, rs), strs in printed.items():
        if name == "mock":
            st = O.sleeve(S0, M, 1.0, rs)
            pl = O.plateaus(KD, KA, KB, plug, S0, st)
        else:
            st = O.sleeve(REF_B, M, T_B, rs)
            pl = O.plateaus(*KB4, REF_B, st)
        c = O.PLATEAUS[(name, rs)]
        assert_close(st, c["sleeve_T"], rtol=1e-15)
        for k, s in zip(("upside", "buffer", "shift_below_buffer_end"), strs):
            assert_close(pl[k], c[k], atol=1e-15, label=k)
            assert f"{100 * c[k]:.6f}" == s
    assert f"{O.PLATEAUS[('ticket_b', R)]['sleeve_T']:.8f}" == "8.50497091"
    for name, sigf, pk in (("bs_skew", lambda K: O.skew(K, ATM, SL, FL, F0), plug),
                           ("bs_flat", lambda K: 0.16, O.T1["bs_flat"]["plug"])):
        Ks = (KD, KA, KB, pk)
        g = O.package_greeks(S0, Ks, RB4, SB4, T, R, Q, [sigf(K) for K in Ks])
        c = O.INCEPTION_GREEKS[name]
        for k in ("price", "delta", "gamma", "vega", "theta", "rho", "epsilon", "rho_b"):
            assert_close(g[k], c[k], rtol=1e-12, atol=1e-12, label=k)
        ld = [s * lg["delta"] for lg, s in zip(g["legs"], SB4)]
        assert_close(np.array(ld), np.array(c["leg_deltas"]), atol=1e-13)
    sk = O.INCEPTION_GREEKS["bs_skew"]
    assert [f"{d:+.6f}" for d in sk["leg_deltas"]] == ["+0.988269", "-0.390106", "+0.188702",
                                                        "-0.240562"]
    assert (f"{sk['delta']:.6f}", f"{sk['vega']:.6f}", f"{sk['theta']:.6f}",
            f"{sk['rho']:.6f}") == ("0.546303", "-147.685025", "30.122914", "-329.903080")
    fl = O.INCEPTION_GREEKS["bs_flat"]
    assert [f"{d:+.6f}" for d in fl["leg_deltas"]] == ["+0.988269", "-0.389438", "+0.174822",
                                                        "-0.248284"]
    assert f"{fl['delta']:.6f}" == "0.525369"
    assert abs(sk["deep_vega"]) < 1e-8 * S0


def test_existence_item2_monotonicity_and_f3_constants_recomputed():
    pf = _skew_pf(F=F0)
    fixed = pf(KD, 1) + pf(KA, -1) - pf(KB, -1)
    e = O.EXISTENCE
    assert_close(fixed, e["fixed"], atol=1e-12)
    clo = pf(1.01 * S0, 1)
    assert_close(clo, e["C_lower_bracket"], atol=1e-12)
    assert_close(e["m_no_short_call"], fixed / S0, rtol=1e-15)
    assert_close(e["m_unattainable"], (fixed - S0 * math.exp(-Q)) / S0, rtol=1e-13)
    assert_close(e["m_plug_below_lower_bracket"], (fixed - clo) / S0, rtol=1e-15)
    for k, s in (("m_no_short_call", "1.00873426"), ("m_unattainable", "0.02046491"),
                 ("m_plug_below_lower_bracket", "0.93526003")):
        assert f"{e[k]:.8f}" == s
    for name, atm, floor in (("atm_0.05_floor_0.05", 0.05, 0.05),
                             ("atm_0.05_floor_0.09", 0.05, 0.09)):
        p2 = _skew_pf(atm=atm, floor=floor, F=F0)
        assert_close(p2(KD, 1) + p2(KA, -1) - p2(KB, -1) - M * S0, e[name + "_c_star"], atol=1e-12)
    assert_close(_solve(_skew_pf(atm=0.05, F=F0))["cap_vs_level"], e["atm_0.05_floor_0.09_cap"],
                 atol=1e-11)
    assert_close(_solve(pf, m=0.93, bracket=(1.0001, 3.0))["plug"],
                 e["m_0.93_plug_bracket_1.0001"], atol=1e-9)
    assert_close(_solve(pf, m=0.94)["cap_vs_level"], e["m_0.94_cap"], atol=1e-11)
    assert e["C_3S0"] < 1e-30
    assert (f"{e['atm_0.05_floor_0.05_c_star']:.6f}", f"{e['atm_0.05_floor_0.09_c_star']:.6f}",
            f"{e['m_0.93_plug_bracket_1.0001']:.6f}") == ("-1.406722", "7.135328", "745.587696")
    plug = O.T1["bs_skew"]["plug"]
    assert_close(fixed - pf(1.05 * S0, 1) - M * S0, O.ITEM2["g_1.05"], atol=1e-12)
    assert_close(fixed - pf(1.5 * S0, 1) - M * S0, O.ITEM2["g_1.5"], atol=1e-12)
    h = 1e-3
    fd = (pf(plug + h, 1) - pf(plug - h, 1)) / (2 * h)
    assert_close(fd, O.ITEM2["dCdK"], atol=1e-7, label="central FD of C(K, sigma(K))")
    assert f"{O.ITEM2['dCdK']:.6f}" == "-0.214369"
    grid = np.linspace(1.01 * S0, 3.0 * S0, 400)
    for slope in (0.55, -1.0, -3.0):
        c = np.array([O.bs(S0, K, T, R, Q, O.skew(K, ATM, slope, FL, F0), 1) for K in grid])
        d = np.diff(c)
        assert_close(d.max(), O.MONOTONICITY[slope][0], atol=1e-15, label=f"slope {slope}")
    assert O.MONOTONICITY[-3.0][0] > 1e-12 * S0 and O.MONOTONICITY[-2.75][0] > 1e-12 * S0
    assert all(O.MONOTONICITY[s][0] <= 1e-12 * S0 for s in (0.0, 0.55, 1.0, -1.0, -2.5))
    assert f"{O.MONOTONICITY[-3.0][0]:.4e}" == "1.0355e-02"
    for x, s in ((1.02, "700.989125"), (1.1568, "737.113240"), (1.5, "751.839993")):
        assert_close(fixed - pf(x * S0, 1), O.F3_POINTS[x], atol=1e-12)
        assert f"{O.F3_POINTS[x]:.6f}" == s


def test_cap_grid_constants_recomputed():
    """Item 3 (DO-13, DO-16) grids, the floor counter-example (non-monotone by construction), the
    slope regression and the F7 endpoints."""
    G = O.CAP_GRIDS
    calls = {
        "atm": lambda x: _skew_pf(atm=x, F=F0),
        "rate_reanchored": lambda x: _skew_pf(r=x, F=O.forward(S0, x, Q, T)),
        "rate_frozen": lambda x: _skew_pf(r=x, F=F0),
        "floor_counter_example": lambda x: _skew_pf(atm=x, F=F0),
        "atm_below_floor": lambda x: _skew_pf(atm=x, F=F0),
        "slope": lambda x: _skew_pf(slope=x, F=F0),
        "f7_atm_endpoints": lambda x: _skew_pf(atm=x, F=F0),
    }
    for name, mk in calls.items():
        for x, cap in G[name].items():
            assert_close(_solve(mk(x))["cap_vs_level"], cap, atol=1e-11, label=f"{name} {x}")
    for x, cap in G["multiplier"].items():
        assert_close(_solve(_skew_pf(F=F0), m=x)["cap_vs_level"], cap, atol=1e-11)
    for name in ("atm", "rate_reanchored", "rate_frozen", "multiplier"):
        v = list(G[name].values())
        assert v[0] < v[1] < v[2], name
    fc = list(G["floor_counter_example"].values())
    assert fc[1] > fc[2], "DO-16 floor counter-example must stay non-monotone"
    printed = {"atm": "12.5529 15.6756 19.5877", "rate_reanchored": "11.0913 15.6756 19.6396",
               "rate_frozen": "11.2732 15.6756 19.4974", "multiplier": "12.0818 15.6756 18.9356",
               "floor_counter_example": "11.6923 11.7830 11.3064 11.4898",
               "atm_below_floor": "11.5965 11.5965 11.5965",
               "slope": "16.2182 15.9449 15.6756 15.3695", "f7_atm_endpoints": "11.4898 25.1509"}
    for name, s in printed.items():
        assert " ".join(f"{100 * v:.4f}" for v in G[name].values()) == s, name


def test_deep_put_and_smile_constants_recomputed():
    fi = O.MOCK_FORWARD_INTRINSIC
    D = O.DEEP_PUT
    for s in (0.16, 0.5, 0.8, 0.9, 1.0):
        assert_close(O.bs(S0, KD, T, R, Q, s, 1) - fi, D[f"bs_sigma_{s}"], atol=1e-15)
    s1 = O.skew(KD, ATM, 1.0, FL, F0)
    assert_close(s1, D["skew_slope_1_sigma"], rtol=1e-15)
    assert_close(O.bs(S0, KD, T, R, Q, s1, 1) - fi, D["skew_slope_1"], atol=1e-15)
    s25 = O.skew(KD, 0.25, SL, FL, F0)
    assert_close(O.bs(S0, KD, T, R, Q, s25, 1) - fi, D["skew_atm_0.25"], atol=1e-15)
    alt = dict(kappa=1.0, theta=0.04, xi=1.0, rho=-0.9, v0=0.04)
    for TT in (1.0, 2.0):
        v = O.heston_lewis(S0, KD, TT, R, Q, **alt) - O.forward_intrinsic(S0, KD, TT, R, Q)
        assert_close(v, D[f"heston_alt_T{TT:g}"], atol=1e-11)
    v = O.heston_lewis(S0, KD, 5.0, R, Q, **HES) - O.forward_intrinsic(S0, KD, 5.0, R, Q)
    assert_close(v, D["heston_mock_T5"], atol=1e-11)
    assert_close(O.fdm(S0, KD, T, R, Q, 0.16, 1) - O.bs(S0, KD, T, R, Q, 0.16, 1),
                 D["fdm301_sigma_0.16"], atol=1e-12)
    assert_close(O.fdm(S0, KD, T, R, Q, 0.6, 1) - O.bs(S0, KD, T, R, Q, 0.6, 1),
                 D["fdm301_sigma_0.6"], atol=1e-12)
    printed = {"bs_sigma_0.8": "3.02e-08", "bs_sigma_0.9": "1.4022e-06",
               "bs_sigma_1.0": "2.2928e-05", "skew_slope_1": "1.4794e-06",
               "skew_atm_0.25": "9.2333e-07", "heston_alt_T1": "1.4712e-05",
               "heston_alt_T2": "8.8806e-04", "heston_mock_T5": "1.8007e-06",
               "fdm301_sigma_0.16": "3.3606e-03", "fdm301_sigma_0.6": "-1.338641e-02"}
    for k, s in printed.items():
        digits = len(s.split("e")[0].split(".")[1])
        assert f"{D[k]:.{digits}e}" == s, k
    assert f"{D['skew_slope_1_sigma']:.6f}" == "0.901659"
    fns = {"flat": lambda K: O.bs(S0, K, T, R, Q, 0.16, 1),
           "skew": lambda K: O.bs(S0, K, T, R, Q, O.skew(K, ATM, SL, FL, F0), 1),
           "merton": lambda K: O.merton_series(S0, K, T, R, Q, O.MERTON_SIGMA_DIFF, cp=1, **MER),
           "heston": lambda K: O.heston_lewis(S0, K, T, R, Q, **HES)}
    printed_iv = {"flat": ".16000 .16000 .16000", "skew": ".19404 .16266 .13957",
                  "merton": ".20093 .15033 .14374", "heston": ".23315 .14774 .10908"}
    for name, fn in fns.items():
        for x, iv in O.SMILES[name].items():
            assert_close(O.bs_iv(fn(x * S0), S0, x * S0, T, R, Q, 1), iv, atol=1e-11,
                         label=f"{name} {x}")
        assert " ".join(f"{v:.5f}"[1:] for v in O.SMILES[name].values()) == printed_iv[name]


def test_f5_t3_edge_t4_and_ticket_a_constants_recomputed():
    F5 = O.forward(S0, R, Q, TAU5)
    assert_close(F5, O.F5_FORWARD, rtol=1e-15)
    sig = tuple(O.skew(K, 0.155, SL, FL, F5) for K in KB4)
    assert_close(np.array(sig), np.array(O.F5_SIGMAS), rtol=1e-15)
    g = O.package_greeks(S0, KB4, RB4, SB4, TAU5, R, Q, sig)
    assert_close(np.array([lg["price"] for lg in g["legs"]]), np.array(O.F5_LEG_VALUES),
                 rtol=1e-14)
    for k, v in O.F5_PACKAGE.items():
        assert_close(g[k], v, rtol=1e-12, atol=1e-12, label=k)
    assert [f"{s:.6f}" for s in O.F5_SIGMAS] == ["0.550489", "0.157879", "0.166861", "0.144429"]
    assert [f"{v:.6f}" for v in O.F5_LEG_VALUES] == ["730.885247", "30.765857", "10.384814",
                                                     "9.758225"]
    assert (f"{O.F5_PACKAGE['price']:.6f}", f"{O.F5_PACKAGE['delta']:.6f}") == ("741.508065",
                                                                                "0.584192")
    N = 206 * O.CONTRACT_MULTIPLIER
    assert f"{O.F5_PACKAGE['delta'] * N * S0:,.2f}" == "8,970,160.86"               # §3 hand math
    assert f"{O.F5_PACKAGE['vega'] * N * 0.01:,.2f}" == "-19,234.89"
    assert f"{O.F5_PACKAGE['theta'] * N / 365.0:,.2f}" == "1,476.68"
    assert f"{O.F5_PACKAGE['gamma'] * N * 0.5 * (0.01 * S0) ** 2:,.2f}" == "-788.49"
    a = O.F5_ASYMPTOTES
    assert_close(a["up"], (865.49 - 7.39) * math.exp(-R * TAU5), rtol=1e-15)
    assert_close(O.package_value(3 * 865.49, KB4, RB4, SB4, TAU5, R, Q, sig), a["up"],
                 atol=1e-8 * 3 * 865.49)
    assert_close(O.package_value(0.3 * 665.25, KB4, RB4, SB4, TAU5, R, Q, sig), a["down"],
                 atol=1e-8 * 0.3 * 665.25)
    assert (f"{a['up']:.6f}", f"{a['down']:.6f}") == ("828.315910", "261.824816")
    t3 = np.array(O.T3_PNL)
    printed = [[-926618.38, -962191.94, -1015302.64], [-442556.47, -466080.36, -522975.48],
               [-153683.71, -182407.23, -247464.98], [37869.27, 0.00, -72751.22],
               [226897.67, 176087.39, 94305.27], [500925.45, 426194.68, 329580.22],
               [911988.44, 797387.20, 677722.43]]
    assert [[f"{x:.2f}" for x in row] for row in t3] == [[f"{x:.2f}" for x in row]
                                                          for row in printed]
    assert f"{O.T3_BASE_VALUE_USD:,.2f}" == "15,275,066.13"
    assert f"{O.T3_BASE_VALUE_USD_STAMPED_AT_TRADE:,.2f}" == "15,183,278.87"
    edge = {"r0_q0_T1": (0.0, 0.0, 1.0), "r0_q0118_T1": (0.0, 0.0118, 1.0),
            "r03_q03_T1": (0.03, 0.03, 1.0), "T91d": (R, Q, 91 / 365)}
    for name, (rr, qq, TT) in edge.items():
        res = _solve(_skew_pf(r=rr, q=qq, TT=TT))
        assert_close(res["plug"], O.EDGE_CASES[name]["plug"], atol=1e-9, label=name)
        assert_close(res["cap_vs_level"], O.EDGE_CASES[name]["cap"], atol=1e-11, label=name)
    assert [f"{100 * O.EDGE_CASES[k]['cap']:.6f}" for k in edge] == ["5.780160", "7.142121",
                                                                     "19.097989", "2.700586"]
    p7 = _skew_pf(TT=7 / 365)
    c7 = p7(KD, 1) + p7(KA, -1) - p7(KB, -1) - M * S0
    assert_close(c7, O.EDGE_CASES["T7d"]["c_star"], atol=1e-12)
    assert c7 > p7(1.01 * S0, 1) == pytest.approx(O.EDGE_CASES["T7d"]["C_lower_bracket"], abs=1e-12)
    d6_pf = _skew_pf(S=L_B, TT=T_B, level=L_B)
    for name, pf, ref, L in (("bs_skew", _skew_pf(F=F0), S0, S0),
                             ("ticket_b_d6_739.17", d6_pf, REF_B, L_B)):
        fx = pf(0.01 * L, 1) + pf(L, -1) - pf(0.9 * L, -1)
        m_star = (fx - pf(1.15 * L, 1)) / ref
        assert_close(m_star, O.T4_M_STAR[name], rtol=1e-14)
        res = O.oracle_solve_plug(pf, ref, m_star, level=L)
        assert_close(res["plug"], 1.15 * L, atol=2e-12 * L, label=f"T4 {name}")
    assert f"{O.T4_M_STAR['bs_skew']:.10f}" == "0.9874110424"
    assert f"{O.T4_M_STAR['ticket_b_d6_739.17']:.10f}" == "0.9934165221"
    TA = 364 / 365
    assert_close(_solve(_skew_pf(TT=TA))["cap_vs_level"], O.TICKET_A_DATES_CAP["reanchored"],
                 atol=1e-11)
    assert_close(_solve(_skew_pf(TT=TA, F=F0))["cap_vs_level"],
                 O.TICKET_A_DATES_CAP["frozen_T1_forward"], atol=1e-11)
    assert f"{100 * O.TICKET_A_DATES_CAP['reanchored']:.6f}" == "15.623342"


def test_f1_f2_constants_recomputed():
    b = O.bs(100, 105, 0.5, 0.05, 0.01, 0.22, 1)
    assert_close(b, O.F1_VALUES["bs"], rtol=1e-15)
    assert_close(O.lr(100, 105, 0.5, 0.05, 0.01, 0.22, 201, 1) - b, O.F1_VALUES["lr201_minus_bs"],
                 atol=1e-14)
    assert_close(O.crr(100, 105, 0.5, 0.05, 0.01, 0.22, 201, 1) - b,
                 O.F1_VALUES["crr201_minus_bs"], atol=1e-14)
    assert (f"{O.F1_VALUES['bs']:.10f}", f"{O.F1_VALUES['lr201_minus_bs']:.6e}",
            f"{O.F1_VALUES['crr201_minus_bs']:.6e}") == ("4.9125167407", "-7.406702e-06",
                                                          "4.043070e-03")
    f2 = O.F2
    assert_close(O.bs(f2["S"], f2["K"], f2["T"], f2["r"], f2["q"], 0.22, 1), O.F2_VALUES["bs"],
                 rtol=1e-15)
    mer = f2["merton"]
    assert_close(O.merton_series(100, 100, 0.5, 0.05, 0.01, mer["sigma"], mer["lam"], mer["mu_j"],
                                 mer["delta"], 1), O.F2_VALUES["merton"], atol=1e-12)
    assert_close(O.heston_lewis(100, 100, 0.5, 0.05, 0.01, **f2["heston"]), O.F2_VALUES["heston"],
                 atol=1e-12)
    assert (f"{O.F2_VALUES['bs']:.12f}", f"{O.F2_VALUES['merton']:.12f}",
            f"{O.F2_VALUES['heston']:.12f}") == ("7.143268427414", "9.155656795338",
                                                  "6.799271139612")
