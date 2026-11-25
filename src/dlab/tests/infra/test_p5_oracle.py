"""Self-test of the Phase 5 golden oracle ``dlab.tests._p5_oracle`` (contract §1.4; gate G0).

The oracle is the source of every Phase 5 golden, so it is validated here without reference to the code
it will judge:

1. independence: it imports only numpy / scipy / stdlib and the repo's test oracles (an AST scan); its BSM
   agrees with the separately written ``_p3_oracle`` and its Merton series with ``_p4_oracle`` (two
   transcriptions each);
2. the contract §1.4 table, each at its stated point and tolerance: Hull 10.450583572186; Eq. 38 Phi =
   Eq. 40 erfc = BS; Eq. 46 gammaincc vs the positive-integrand quadrature; Eq. 46 against an independent
   ``solve_bvp`` of its ODE (full 4001-node version @slow, reduced non-slow version); Eq. 55 =
   Reiner-Rubinstein at eta = 0; Eq. 52 value matching and smooth pasting; the [X] q-put at q = 0 = Eq. 52;
   own CRR-5000 at 100 y; the strip and the log-contract quadrature on G11; E[accumulator] closed form vs
   its quadrature version; the BS-01 warrant; the Kim boundary at N = 1000 (non-slow) and N = 2000 (@slow);
3. model-free identities of the oracle itself (strip contributions, parity of the generalized BSM, the
   escrowed lattice without dividends, E + D = V, the two warrant routes, the BS-73 illustration);
4. the golden index: every contract Appendix A id is present, its ERRATA ids exist in specs/ERRATA.md, and
   every closed-form or lattice constant is recomputed from the oracle's functions (catches a
   transcription error or a silent change of the oracle). The contract's printed digits are
   documentation (S15): they are compared at their printed precision only.

Measured runtimes (numpy 2.5.5): Kim N 1000 0.8 s, N 2000 2.1 s + 2.4 s; full BVP 6.2 s; CRR-5000 0.2 s;
E[acc] closed + quad (5 cases x 252 dates) 0.2 s.

Sources: Phase 5 interface contract §1.4, §0.4, Appendix A, Appendix B; ERRATA VS-02, VS-03, VS-15, HP-09,
ME-01, ME-02, ME-03, ME-05, ME-10, ME-12, ME-13, ME-20, ME-25, BS-01, BS-24, BS-25.
"""
from __future__ import annotations

import ast
import math
import pathlib
import re
import sys

import numpy as np
import pytest

from dlab.tests import _p3_oracle as P3
from dlab.tests import _p4_oracle as P4
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

REPO = pathlib.Path(__file__).resolve().parents[4]
G = O.GOLDENS
S11, T11, R11, Q11, SIG11 = (O.G11[k] for k in ("S", "T", "r", "q", "sigma"))
F11 = S11 * math.exp((R11 - Q11) * T11)
DF11 = math.exp(-R11 * T11)


# --------------------------------------------------------------------------------------------- #
# 1. independence
# --------------------------------------------------------------------------------------------- #
ALLOWED_DLAB = {"dlab.tests._p3_oracle", "dlab.tests._p4_oracle", "dlab.tests.oracles.heston_lewis"}


def _imports(source: str) -> set[str]:
    mods = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mods.add(("." * node.level) + (node.module or ""))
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
    src = ("import math\nimport numpy as np\nfrom scipy import stats\nfrom dlab.greeks import bsm\n"
           "from . import x\nimport dlab.models.binomial\nfrom dlab.tests._p4_oracle import bs\n"
           "import pandas\n")
    assert _bad_imports(src) == [".", "dlab.greeks", "dlab.models.binomial", "pandas"]


def test_oracle_imports_only_numpy_scipy_stdlib_and_oracles():
    bad = _bad_imports(pathlib.Path(O.__file__).read_text(encoding="utf-8"))
    assert not bad, f"_p5_oracle imports {bad}"


@pytest.mark.parametrize("right", ["call", "put"])
def test_bs_matches_p3_oracle_on_a_grid(right):
    """Two transcriptions of BSM agree to 1e-13 S (contract §1.4 row 1)."""
    S = np.array([50.0, 80.0, 100.0, 120.0, 400.0])
    for K, T, r, sig, q in ((100.0, 1.0, 0.05, 0.2, 0.0), (90.0, 0.25, -0.01, 0.35, 0.02),
                            (130.0, 3.0, 0.03, 0.15, 0.04), (100.0, 0.01, 0.0, 0.8, 0.0)):
        mine = O.bs(S, K, T, r, sig, q, right)
        ref = np.asarray(P3.price(S, K, T, r, sig, q, right), dtype=float)
        assert_close(mine / S, ref / S, atol=1e-13, label=f"bs vs _p3_oracle {right} K {K} T {T} (/S)")


def test_hull_call():
    assert_close(O.bs(100.0, 100.0, 1.0, 0.05, 0.2), 10.450583572186, atol=1e-13 * 100.0, label="Hull")


def test_merton_series_matches_p4_oracle():
    """Own vectorized series vs the Phase 4 scalar series (contract G22-G24 points)."""
    for (S, K, T, r, sig, q, lam, mj, d) in ((100.0, 100.0, 1.0, 0.02, 0.2, 0.0, 1.0, 0.0, 0.3),
                                            (100.0, 90.0, 0.5, 0.03, 0.2, 0.01, 0.5, -0.05, 0.15),
                                            (100.0, 120.0, 2.0, 0.0, 0.25, 0.02, 0.8, -0.1, 0.2)):
        for cp, right in ((1, "call"), (-1, "put")):
            assert_close(O.merton_series(S, K, T, r, sig, q, lam, mj, d, right),
                         P4.merton_series(S, K, T, r, q, sig, lam, mj, d, cp), rtol=1e-12,
                         label=f"merton {right} K {K}")


# --------------------------------------------------------------------------------------------- #
# 2. contract §1.4 table
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("S,K,DF,Teff", [(100.0, 100.0, math.exp(-0.05), 0.04),
                                         (80.0, 100.0, 0.97, 0.09), (130.0, 95.0, 1.02, 0.25),
                                         (100.0, 105.0, 0.927092228421747, 0.07545)])
def test_eq38_phi_eq40_erfc_and_bs_agree(S, K, DF, Teff):
    """GV-ME-01: Eq. 38 Phi form = Eq. 40 erfc form = BS with the flat equivalents."""
    tol = 1e-12 * max(S, K)
    phi = O.gen_bsm(S, K, DF, Teff)
    assert_close(O.gen_bsm_erfc(S, K, DF, Teff), phi, atol=tol, label="Eq. 40 erfc vs Eq. 38")
    T = 1.5
    flat = O.bs(S, K, T, -math.log(DF) / T, math.sqrt(Teff / T))
    assert_close(phi, flat, atol=tol, label="Eq. 38 vs flat-equivalent BS")


def test_generalized_bsm_parity_and_hull():
    assert_close(O.gen_bsm(100.0, 100.0, math.exp(-0.05), 0.04), 10.450583572186, atol=1e-12 * 100.0,
                 label="GV-ME-01")
    for S, K, DF, Te, c in ((100.0, 105.0, 0.9271, 0.07545, math.exp(-0.0225)), (50.0, 80.0, 1.03, 1.0, 0.9)):
        diff = O.gen_bsm(S, K, DF, Te, c) - O.gen_bsm(S, K, DF, Te, c, "put")
        assert_close(diff, S * c - K * DF, atol=1e-12 * max(S, K), label="parity")


EQ46_S = (0.5, 2.0, 3.0, 5.0, 20.0, 50.0, 100.0, 400.0, 1e4)


@pytest.mark.parametrize("S", EQ46_S)
def test_eq46_gammaincc_matches_positive_integrand_quadrature(S):
    """ME-01 / ME-12: the gammaincc form against the cancellation-free U-integral (2e-12 relative)."""
    assert_close(O.eq46_call(S, 0.05, 0.3, 3.0), O.eq46_reference(S, 0.05, 0.3, 3.0), rtol=2e-12,
                 label=f"Eq. 46 S {S}")


EQ46_BVP_S = (2.0, 5.0, 10.0, 20.0, 40.0, 60.0, 100.0, 200.0, 400.0, 1000.0, 1e4)


def _bvp_check(sol, K=100.0):
    assert sol.status == 0, sol.message
    for S in EQ46_BVP_S:
        W = O.eq46_call(S, 0.05, 0.3, 3.0)
        assert_close(float(sol.sol(math.log(S))[0]), W, atol=1e-4 * max(W, 1e-8 * K), label=f"BVP S {S}")


@pytest.mark.slow
def test_eq46_solves_its_ode_full_bvp():
    """ME-20 / ME.C17 as specified: u = ln S in [0, ln 1e5], 4001 nodes, tol 1e-10, Robin BC (6.2 s)."""
    _bvp_check(O.eq46_bvp(0.05, 0.3, 3.0, n_nodes=4001, tol=1e-10))


def test_eq46_solves_its_ode_reduced_bvp():
    """Non-slow companion: 1201 nodes, tol 1e-8 (0.02 s; measured worst relative error 5.8e-9)."""
    _bvp_check(O.eq46_bvp(0.05, 0.3, 3.0, n_nodes=1201, tol=1e-8))


@pytest.mark.parametrize("case", [(100.0, 100.0, 1.0, 0.05, 0.30, 0.9), (110.0, 100.0, 1.0, 0.05, 0.30, 1.0)])
def test_eq55_equals_reiner_rubinstein_at_eta0(case):
    """GV-ME-10 cases 1 and 3 (ME-03): erfc form = Reiner-Rubinstein with H = bK, q = 0; image form too."""
    S, K, T, r, sig, b = case
    f = O.eq55_down_and_out(S, K, T, r, sig, b, 0.0)
    assert_close(f, O.doc_reiner_rubinstein(S, K, b * K, T, r, 0.0, sig), rtol=1e-10, label="Eq. 55 vs RR")
    assert_close(O.eq55_image(S, K, T, r, sig, b, 0.0), f, rtol=1e-10, label="image vs erfc")


def test_eq55_b0_branch_is_the_vanilla():
    assert_close(O.eq55_down_and_out(100.0, 100.0, 1.0, 0.05, 0.3, 0.0), O.bs(100.0, 100.0, 1.0, 0.05, 0.3),
                 rtol=1e-15, label="b = 0")
    assert_close(O.eq55_down_and_out(80.0, 100.0, 1.0, 0.05, 0.3, 0.9), 0.0, atol=1e-300, label="S <= B")


def test_eq52_value_matching_and_smooth_pasting():
    K, r, sig = 100.0, 0.05, 0.3
    Cs = O.perpetual_put_boundary(K, r, sig)
    assert_close(O.perpetual_put(Cs, K, r, sig), K - Cs, atol=1e-12 * K, label="G(C*) = K - C*")
    h = 1e-5
    slope = (O.perpetual_put(Cs + h, K, r, sig) - O.perpetual_put(Cs, K, r, sig)) / h
    assert_close(slope, -1.0, atol=1e-5, label="one-sided slope at C*+")


@pytest.mark.parametrize("S", [30.0, 52.0, 100.0, 300.0])
def test_q_put_at_q0_equals_eq52(S):
    res = O.perpetual_put_q(S, 100.0, 0.05, 0.0, 0.3)
    assert_close(res["value"], O.perpetual_put(S, 100.0, 0.05, 0.3), rtol=1e-14, label="value")
    assert_close(res["S_star"], O.perpetual_put_boundary(100.0, 0.05, 0.3), rtol=1e-14, label="S*")
    assert_close(res["root"], -2.0 * 0.05 / 0.3**2, rtol=1e-14, label="root = -gamma")


def test_crr5000_american_put_100y():
    """ME-02 / GV-ME-05b: own CRR-5000 at T = 100 y (contract 23.204934, rtol 1e-6)."""
    assert_close(O.crr(100.0, 100.0, 100.0, 0.05, 0.3, n=5000), 23.204934, rtol=1e-6, label="CRR-5000 100 y")


def test_strip_on_g11():
    v, K0, contrib, atm = O.bs_strip(np.arange(50.0, 200.0, 5.0), S11, T11, R11, Q11, SIG11)
    assert_close(v, 0.04085333182286, rtol=1e-12, label="strip arange(50, 200, 5)")
    assert_close(K0, 100.0, rtol=1e-15, label="K0")
    assert_close(contrib.sum() - atm, v, rtol=1e-14, label="contributions identity")


def test_log_contract_quad_on_g11():
    otm = lambda k: (O.bs(S11, k, T11, R11, SIG11, Q11, "put") if k < F11  # noqa: E731
                     else O.bs(S11, k, T11, R11, SIG11, Q11, "call"))
    assert_close(O.log_contract_quad(otm, F11, T11, R11), 0.04, atol=1e-12, label="G11 log contract")


@pytest.mark.parametrize("case", O.HEDGE_CASES)
def test_expected_accumulator_closed_form_vs_quadrature(case):
    sr, mu, r, q = case
    kw = dict(mu=mu, sigma_real=sr, n_steps=252)
    a = O.expected_accumulator(100.0, 100.0, 0.25, r, q, 0.2, **kw)
    b = O.expected_accumulator_quad(100.0, 100.0, 0.25, r, q, 0.2, **kw)
    assert_close(a, b, rtol=1e-12, label=f"E[acc] {case}")


def test_warrant_doubling_bs01():
    assert_close(O.warrant_brentq(10.0, 10.0, 1.0, 0.05, 0.3, 1.0), 1.0842899487, rtol=1e-10, label="BS-01")


def _kim_at(u, B, taus):
    return [float(np.interp(t, u, B)) for t in taus]


def test_kim_boundary_n1000():
    u, B = O.kim_boundary(100.0, 1.0, 0.05, 0.3, 0.0, 1000)
    assert_close(_kim_at(u, B, (1.0, 0.5, 0.1)), [69.1241, 74.0886, 84.2028], atol=2e-3, label="Kim N 1000")


@pytest.mark.slow
def test_kim_boundary_n2000():
    u, B = O.kim_boundary(100.0, 1.0, 0.05, 0.3, 0.0, 2000)
    assert_close(_kim_at(u, B, (1.0, 0.5, 0.1)), [69.1241, 74.0887, 84.2030], atol=2e-3, label="Kim q 0")
    u, B = O.kim_boundary(100.0, 1.0, 0.05, 0.3, 0.02, 2000)
    assert_close(_kim_at(u, B, (1.0, 0.5)), [65.8975, 71.4595], atol=2e-3, label="Kim q 2%")


# --------------------------------------------------------------------------------------------- #
# 3. identities of the oracle itself
# --------------------------------------------------------------------------------------------- #
def test_strip_raises_without_a_strike_below_F_and_legacy_fallback_reproduces_the_defect():
    K = np.arange(110.0, 300.0, 1.0)
    C, P = O.bs(S11, K, T11, R11, SIG11, Q11, "call"), O.bs(S11, K, T11, R11, SIG11, Q11, "put")
    with pytest.raises(ValueError, match="no strike"):
        O.strip(K, C, P, F11, T11, R11)
    assert_close(O.legacy_k0_fallback_strip(K, C, P, F11, T11, R11), -0.003215, atol=5e-7, label="G19")


def test_flat_edge_truncation_equals_true_truncation_under_flat_vol():
    K = np.arange(85.0, 116.0, 1.0)
    split = O.mfiv_error_split(K, S11, T11, R11, Q11, SIG11)
    est = O.flat_edge_truncation(K, F11, T11, DF=DF11, sigma_lo=SIG11, sigma_hi=SIG11)
    assert_close(est, split["truncation"], rtol=1e-6, label="flat edge = true truncation")
    assert_close(split["strip"] - split["full"], split["truncation"] + split["discretization"], atol=1e-15,
                 label="split adds up")


@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("american", [True, False])
def test_crr_escrow_without_dividends_equals_crr(right, american):
    a = O.crr_escrow(100.0, 95.0, 1.0, 0.05, 0.25, [], right, american=american, n=400)
    b = O.crr(100.0, 95.0, 1.0, 0.05, 0.25, 0.0, right, american=american, n=400)
    assert_close(a, b, rtol=1e-13, label="escrow with no dividends")


def test_crr_escrow_european_tends_to_escrowed_bs_and_ex_date_on_a_node_is_ex_dividend():
    divs = [(0.99, 3.0)]
    eu = O.crr_escrow(150.0, 100.0, 1.0, 0.05, 0.3, divs, american=False, n=2000)
    St = 150.0 - 3.0 * math.exp(-0.05 * 0.99)
    assert_close(eu, O.bs(St, 100.0, 1.0, 0.05, 0.3), atol=1e-2, label="European escrowed limit")
    # contract §7.3: at n = 100 the ex-date 0.99 is node 99 up to rounding; a node on (or just after) the
    # ex-date is EX-dividend (remaining dividends need t_ex > t_i + 1e-15), so moving the ex-date to just
    # before the node changes nothing, while moving it past the node makes that node cum-dividend (the
    # American call may then exercise there and capture the dividend: value up)
    kw = dict(n=100)
    on = O.crr_escrow(150.0, 100.0, 1.0, 0.05, 0.3, [(0.99, 3.0)], **kw)
    before = O.crr_escrow(150.0, 100.0, 1.0, 0.05, 0.3, [(0.99 - 1e-13, 3.0)], **kw)
    after = O.crr_escrow(150.0, 100.0, 1.0, 0.05, 0.3, [(0.99 + 1e-13, 3.0)], **kw)
    assert_close(before, on, rtol=1e-12, label="ex-date on the node = just before it")
    assert after > on + 1e-6


def test_crr_boundary_capture_rules():
    """ME-26 gate (r = 0 put: no curve) and the earliest-step rule (contract §7.4 / GV-ME-20)."""
    _, cv0 = O.crr(100.0, 100.0, 1.0, 0.0, 0.3, n=501, boundary=True)
    assert cv0["boundary_at_valuation"] is None and not np.isfinite(cv0["S_star"]).any()
    _, cv = O.crr(100.0, 100.0, 1.0, 0.05, 0.3, n=5000, boundary=True)
    bav = cv["boundary_at_valuation"]
    assert bav["step"] == 87
    assert_close(bav["tau"], 0.9826, rtol=1e-12, label="earliest tau")
    assert_close(bav["S_star"], 69.13495377415127, rtol=1e-12, label="earliest S*")


@pytest.mark.parametrize("S, right, r, q, sig", [(50.0, "put", 0.05, 0.0, 0.3),
                                                 (200.0, "call", 0.03, 0.08, 0.25)])
def test_crr_boundary_censors_steps_inside_the_exercise_region(S, right, r, q, sig):
    """Contract §7.4 rule as fixed in review R3-F1 (cross-area to the oracle): a step's S* is a
    boundary reading only when the exercised set is bracketed within the step (put: the step's top
    node is not exercised; call: its bottom node is not). With the spot inside the exercise region
    the first steps are wholly exercised: censored (NaN), and boundary_at_valuation comes from the
    earliest bracketed step, within one node spacing of the Kim integral-equation boundary (call by
    put-call symmetry C_call(r, q) = K²/C_put(q, r)). ``censor=False`` keeps the raw capture, whose
    step-0 reading is the spot itself (the pre-fix defect)."""
    K, T, n = 100.0, 1.0, 500
    _, cv = O.crr(S, K, T, r, sig, q, right, n=n, boundary=True)
    s = cv["S_star"]
    u = math.exp(sig * math.sqrt(T / n))
    edge = S * u ** np.arange(n) if right == "put" else S * u ** -np.arange(n)
    fin = np.isfinite(s)
    assert not fin[0] and fin.any()
    assert ((s[fin] < edge[fin] * (1 - 1e-12)) if right == "put" else (s[fin] > edge[fin] * (1 + 1e-12))).all()
    bav = cv["boundary_at_valuation"]
    i = bav["step"]
    assert i == int(np.flatnonzero(fin)[0]) and i > 0
    tau_ie, C_ie = (O.kim_boundary(K, T, r, sig, q, n) if right == "put"
                    else O.kim_boundary(K, T, q, sig, r, n))
    ref = C_ie[n - i] if right == "put" else K * K / C_ie[n - i]
    assert abs(tau_ie[n - i] - (T - i * T / n)) < 1e-12
    assert abs(bav["S_star"] - ref) <= cv["node_spacing"][i], (bav, ref)
    _, raw = O.crr(S, K, T, r, sig, q, right, n=n, boundary=True, censor=False)
    assert_close(raw["boundary_at_valuation"]["S_star"], S, rtol=1e-15)
    assert raw["boundary_at_valuation"]["step"] == 0
    assert_close(raw["S_star"][fin], s[fin], rtol=1e-15)


def test_structural_identity_and_signs_on_a_grid():
    V = np.geomspace(0.05, 20.0, 30) * 100.0
    for T, r, s in ((0.05, -0.03, 0.005), (1.0, 0.05, 0.2), (30.0, 0.1, 1.2)):
        st = O.structural(V, 100.0, T, r, s)
        assert (st["default_discount"] >= 0).all() and (st["debt"] >= 0).all() and (st["credit_spread"] >= 0).all()
        scale = np.maximum(V, st["riskless_debt"])
        assert_close((st["equity"] + st["debt"] - V) / scale, 0.0, atol=1e-14, label=f"E + D = V T {T}")


def test_warrant_routes_agree():
    for (S, K, T, r, s) in ((10.0, 10.0, 1.0, 0.05, 0.3), (15.0, 20.0, 2.0, 0.05, 0.4)):
        W = O.warrant_brentq(S, K, T, r, s, 1.0)
        assert_close(O.warrant_from_equity(S + W, K, T, r, s, n_shares=1.0, n_warrants=1.0), W, rtol=1e-12,
                     label="equity route")
        assert_close(O.bs((S + W) / 2.0, K / 2.0, T, r, s), W, rtol=1e-12, label="BS((S + W)/2, K/2)")
    assert_close(O.warrant_brentq(10.0, 10.0, 1.0, 0.05, 0.3, 0.0), O.bs(10.0, 10.0, 1.0, 0.05, 0.3), rtol=1e-15,
                 label="m = 0")


def test_bs73_illustration_definition():
    ill = O.bs73_illustration()
    assert_close(ill["delta"], 0.5, rtol=1e-14, label="Delta = 1/2")
    for dS in (5.0, -5.0, 1.0, -1.0):
        assert_close(ill["gamma_term"][dS] + ill["remainder"][dS], ill["instantaneous"][dS], rtol=1e-14, label="split")
        assert ill["instantaneous"][dS] < 0.0


def test_delta_hedge_ledger_sign_convention():
    """N = -1 (BS-73 short-option hedger) is exactly minus the long-option ledger."""
    rng = np.random.default_rng(20261124)
    z = rng.standard_normal((50, 16))
    dt = 0.25 / 16
    paths = 100.0 * np.exp(np.concatenate([np.zeros((50, 1)), np.cumsum(-0.02 * dt + 0.2 * math.sqrt(dt) * z, 1)], 1))
    long_pnl, long_acc = O.delta_hedge_ledger(paths, 100.0, 0.25, 0.02, 0.0, 0.2, N=1.0)
    short_pnl, short_acc = O.delta_hedge_ledger(paths, 100.0, 0.25, 0.02, 0.0, 0.2, N=-1.0)
    assert_close(short_pnl, -long_pnl, rtol=1e-15, atol=1e-300, label="pnl")
    assert_close(short_acc, -long_acc, rtol=1e-15, atol=1e-300, label="accumulator")


# --------------------------------------------------------------------------------------------- #
# 4. the golden index
# --------------------------------------------------------------------------------------------- #
APPENDIX_A_IDS = (
    "G01-G03", "G04", "G05,G10", "G06,G07", "G08", "G09", "G11", "G12", "G13", "G14,G15", "G16", "G17", "G18",
    "G19", "G20,G21", "G22,G23", "G24", "G25", "G26", "G27", "G28", "G29", "G30", "G31", "G32", "G33", "G34",
    "GV-ME-01-03b", "GV-ME-04", "GV-ME-05,05b", "GV-ME-06", "GV-ME-07-09", "GV-ME-10-13", "GV-ME-14",
    "GV-ME-15-19", "GV-ME-20", "FDM-auto", "GV-ME-21-25", "GV-ME-26-28", "Derived Greeks", "BS-structural",
    "BS-warrants", "BS-figure", "BS-hedge", "bsm defect",
)
LABELS = ("R-exact", "Corrected", "Derived", "MC", "Measured", "[H]")


def test_every_appendix_a_id_is_indexed_with_a_label():
    assert set(G) == set(APPENDIX_A_IDS)
    for gid, g in G.items():
        assert any(lab in g.label for lab in LABELS), (gid, g.label)
        assert g.values, gid


def test_golden_errata_ids_exist_in_the_register():
    errata = REPO / "specs" / "ERRATA.md"
    if not errata.is_file():                                       # pragma: no cover
        pytest.skip("specs/ERRATA.md is not next to the source tree (installed copy)")
    known = set(re.findall(r"\b([A-Z]{2}-\d{2})\b", errata.read_text(encoding="utf-8")))
    missing = {gid: [e for e in g.errata if e not in known] for gid, g in G.items()}
    assert not {k: v for k, v in missing.items() if v}, missing
    assert {"BS-24", "BS-25"} <= known


def _v(gid, *keys):
    out = G[gid].values
    for k in keys:
        out = out[k]
    return out


def _recomputed():
    """(label, stored, recomputed, rtol) for the closed-form and lattice constants (cheap ones)."""
    rows = []

    def add(label, stored, value, rtol=1e-12):
        rows.append((label, stored, value, rtol))

    p = [100.0, 101.0, 99.0, 100.0]
    add("G01 N3", _v("G01-G03", "realized_N3"), O.realized_variance_pts(p, n_expected=3))
    add("G01 accrual", _v("G01-G03", "accrual_N3"), O.realized_accrual_pts(p, n_expected=3))
    add("G03 N4", _v("G01-G03", "realized_N4"), O.realized_variance_pts(p, n_expected=4))
    rr = 0.01 * np.sin(np.arange(1, 31) * 0.7) + 0.003 * np.cos(np.arange(1, 31) * 1.3)
    add("G04 total", _v("G04", "total"), 1e4 * 252.0 / 30 * float(np.sum(rr**2)))
    Nv = O.notional_variance(100_000.0, 20.0)
    add("G05 N_var", _v("G05,G10", "notional_variance"), Nv)
    for sR, (pay, tan, gap) in _v("G05,G10", "payoff_tangent_gap").items():
        add(f"G05 payoff {sR}", pay, float(O.swap_payoff(Nv, sR, 20.0)), 1e-15)
        add(f"G05 tangent {sR}", tan, float(O.swap_tangent(100_000.0, sR, 20.0)), 1e-15)
        add(f"G05 gap {sR}", gap, float(O.swap_payoff(Nv, sR, 20.0) - O.swap_tangent(100_000.0, sR, 20.0)), 1e-15)
    add("G10 cap", _v("G05,G10", "capped_payoff_sigma60"), float(O.capped_payoff(2500.0, 60.0, 20.0)))
    add("G06 mtm", _v("G06,G07", "mtm_r5_tau05"),
        O.mtm_value(notional_var=2500.0, sigma2_elapsed=625.0, K2_remaining=324.0, K2=400.0, w=0.5,
                    DF=math.exp(-0.025)))
    s2e = O.realized_variance_pts(p)
    add("G07 r0", _v("G06,G07", "midlife_r0"),
        O.mtm_value(notional_var=2500.0, sigma2_elapsed=s2e, K2_remaining=324.0, K2=400.0, w=0.5))
    add("G07 r4", _v("G06,G07", "midlife_r4_5d"),
        O.mtm_value(notional_var=2500.0, sigma2_elapsed=s2e, K2_remaining=324.0, K2=400.0, w=0.5,
                    DF=math.exp(-0.04 * 5 / 365)))
    add("G08", _v("G08", "basis_var_pts"), O.basis_fair_strike_pts(0.04, 30 / 365, 21))
    add("G09", _v("G09", "vega_per_vol_pt"), O.swap_vega_per_vol_pt(2500.0, 20.0, 0.0, math.exp(-0.05)))
    add("G09 seasoned", _v("G09", "seasoned_per_vol_pt"), O.swap_vega_per_vol_pt(2500.0, 18.0, 0.5, math.exp(-0.025)))
    for key, val in G["G12"].values.items():
        if isinstance(key, tuple):
            add(f"G12 {key}", val, O.bs_strip(np.arange(*key), S11, T11, R11, Q11, SIG11)[0])
    add("G12 r=q=0", _v("G12", "85_116_1_r0q0"), O.bs_strip(np.arange(85.0, 116.0, 1.0), S11, T11, 0.0, 0.0, SIG11)[0])
    for dk, val in zip(_v("G13", "dK"), _v("G13", "strip_minus_sigma2")):
        add(f"G13 dK {dk}", val, O.bs_strip(np.arange(50.0, 200.0, dk), S11, T11, R11, Q11, SIG11)[0] - 0.04, 1e-9)
    add("G14 E", _v("G14,G15", "heston_E_int_v"), O.heston_expected_variance(0.5, 2.0, 0.04, 0.06))
    K = np.arange(50.0, 200.0, 2.5)
    C, P = O.bs(S11, K, T11, R11, SIG11, Q11, "call"), O.bs(S11, K, T11, R11, SIG11, Q11, "put")
    P2 = P.copy()
    P2[int(np.argmin(np.abs(K - 80.0)))] += 0.01
    add("G18", _v("G18", "delta_sigma2"), O.strip(K, C, P2, F11, T11, R11)[0] - O.strip(K, C, P, F11, T11, R11)[0], 1e-9)
    for (lam, mj, d), (sv, bias) in _v("G20,G21", "analytic").items():
        add(f"G20 strip {lam, mj, d}", sv, O.merton_strip_variance(0.2, lam, mj, d))
        add(f"G20 bias {lam, mj, d}", bias, O.merton_strip_variance(0.2, lam, mj, d) - 0.04 - lam * (mj**2 + d * d), 1e-10)
    add("G22", _v("G22,G23", "ms04_merton"), O.merton_series(100.0, 100.0, 1.0, 0.02, 0.2, 0.0, 1.0, 0.0, 0.3))
    add("G23", _v("G22,G23", "ms17_merton_delta0"), O.merton_series(100.0, 100.0, 1.0, 0.03, 0.2, 0.0, 1.0, -0.1, 0.0))
    add("G24 rv", _v("G24", "discrete_rv"), O.merton_discrete_rv(0.0, 0.2, 0.5, -0.05, 0.15, 0.5, 126))
    add("G24 rv carry", _v("G24", "discrete_rv_r03_q01"), O.merton_discrete_rv(0.02, 0.2, 0.5, -0.05, 0.15, 0.5, 126))
    add("G24 call", _v("G24", "atm_call"), O.merton_series(100.0, 100.0, 0.5, 0.0, 0.2, 0.0, 0.5, -0.05, 0.15))
    add("G25 E[S]", _v("G25", "E_S_t"), O.gbm_moments(100.0, 0.08, 0.3, 2.0)["mean"])
    add("G25 rv", _v("G25", "discrete_rv"), O.gbm_discrete_rv(0.05, 0.2, 1.0, 252))
    add("G26 doc", _v("G26", "doc_continuous"), O.doc_reiner_rubinstein(100.0, 100.0, 90.0, 1.0, 0.05, 0.02, 0.25))
    for n, val in _v("G26", "bgk").items():
        add(f"G26 bgk {n}", val, O.doc_bgk(100.0, 100.0, 90.0, 1.0, 0.05, 0.02, 0.25, n))
    add("G27", _v("G27", "touch_mu03"), O.abm_touch_prob_up(0.0, 1.0, 0.3, 1.0, 1.0))
    for case, d_val, c_val in zip(O.HEDGE_CASES, _v("G28", "discrete"), _v("G28", "continuous")):
        sr, mu, r, q = case
        add(f"G28 {case}", d_val, O.expected_accumulator(100.0, 100.0, 0.25, r, q, 0.2, mu=mu, sigma_real=sr, n_steps=252))
        add(f"G28 cont {case}", c_val,
            O.continuous_accumulator(100.0, 100.0, 0.25, r, q, 0.2, mu=mu, sigma_real=sr), 1e-9)
    for n, val in _v("G29", "derman_kamal").items():
        add(f"G29 {n}", val, O.derman_kamal(100.0, 100.0, 0.25, 0.0, 0.0, 0.2, n))
    for n, val in _v("G30", "rms_vs_rv").items():
        add(f"G30 rv {n}", val, O.log_contract_rms(0.2, 1.0, n)["rms_vs_rv"], 1e-9)
    for n, val in _v("G30", "rms_vs_sigma2").items():
        add(f"G30 s2 {n}", val, O.log_contract_rms(0.2, 1.0, n)["rms_vs_sigma2"], 1e-9)
    for s, val in _v("G31", "atm_dollar_gamma").items():
        add(f"G31 {s}", val, O.bs_gamma(s, s, 0.5, 0.0, 0.2) * s * s)
    add("G32", _v("G32", "bs_vega"), O.bs_vega(100.0, 105.0, 0.5, 0.05, 0.2, 0.02))
    gk = O.gen_bsm_greeks(100.0, 105.0, 0.927092228421747, 0.07545, math.exp(-0.0225), tau=1.5)
    for k in ("dV_dDF", "dV_dTeff", "dV_dcarry", "vega", "rho", "theta", "delta", "gamma"):
        add(f"GV-ME-03 {k}", _v("GV-ME-01-03b", "greeks", k), gk[k], 1e-10)
    add("GV-ME-02 call", _v("GV-ME-01-03b", "curve_call"),
        O.gen_bsm(100.0, 105.0, O.curve_df_loglinear(1.5, (0.5, 1.0, 2.0), (0.98, 0.955, 0.90)),
                  O.piecewise_total_variance(1.5, (0.5, 1.0, 2.0), (0.25, 0.20, 0.22)), math.exp(-0.0225)))
    for key, val in G["GV-ME-04"].values.items():
        if isinstance(key, tuple):
            add(f"GV-ME-04 {key}", val, O.call_tail_reference(*key), 1e-10)
    add("GV-ME-05 G", _v("GV-ME-05,05b", "G"), O.perpetual_put(100.0, 100.0, 0.05, 0.3))
    add("GV-ME-05 sigma 1%", _v("GV-ME-05,05b", "sigma1pct_G100"), O.perpetual_put(100.0, 100.0, 0.05, 0.01))
    add("GV-ME-05 r 1e-6", _v("GV-ME-05,05b", "r1e-6_G100"), O.perpetual_put(100.0, 100.0, 1e-6, 0.3))
    add("GV-ME-05b CRR-5000", _v("GV-ME-05,05b", "crr5000_100y"), O.crr(100.0, 100.0, 100.0, 0.05, 0.3, n=5000))
    for qk, q in (("q2", 0.02), ("q5", 0.05)):
        res = O.perpetual_put_q(100.0, 100.0, 0.05, q, 0.3)
        for k in ("root", "S_star", "value"):
            add(f"GV-ME-06 {qk} {k}", _v("GV-ME-06", qk, k), res[k])
    for S, val in _v("GV-ME-07-09", "W").items():
        add(f"GV-ME-07 W({S})", val, O.eq46_call(S, 0.05, 0.3, 3.0))
    for key, val in _v("GV-ME-10-13", "eq55").items():
        add(f"GV-ME-10 {key}", val, O.eq55_down_and_out(*key))
    for (b, S), val in _v("GV-ME-10-13", "eq57").items():
        add(f"GV-ME-13 b {b} S {S}", val, O.eq57_perpetual_doc(S, 100.0, 0.05, 0.3, b))
    for (S, E, Kc), val in G["GV-ME-14"].values.items():
        add(f"GV-ME-14 {S, E, Kc}", val, O.eq62_callable_warrant(S, E, Kc), 1e-15)
    add("GV-ME-15 escrow Am", _v("GV-ME-15-19", "escrow_crr5000_am"),
        O.crr_escrow(150.0, 100.0, 1.0, 0.05, 0.3, [(0.99, 3.0)], n=5000))
    add("GV-ME-21 G", _v("GV-ME-21-25", "me09", (100.0, 100.0, 1.0, 0.01, 0.06, 0.20), "G"),
        O.crr(100.0, 100.0, 1.0, 0.01, 0.2, 0.06, "put", n=5000))
    add("GV-ME-26 call", _v("GV-ME-26-28", "bachelier_call"), O.bachelier(100.0, 1.0, 1.0, 0.0, 100.0))
    for k, val in _v("Derived Greeks", "eq52").items():
        add(f"Eq. 52 {k}", val, O.perpetual_put_greeks(100.0, 100.0, 0.05, 0.3)[k])
    for k, val in _v("Derived Greeks", "q_put_q2").items():
        add(f"q-put {k}", val, O.perpetual_put_q_greeks(100.0, 100.0, 0.05, 0.02, 0.3)[k])
    add("Eq. 46 delta", _v("Derived Greeks", "eq46", "delta_100"), O.eq46_greeks(100.0, 0.05, 0.3, 3.0)["delta"])
    add("Eq. 46 gamma", _v("Derived Greeks", "eq46", "gamma_100"), O.eq46_greeks(100.0, 0.05, 0.3, 3.0)["gamma"])
    st = O.structural(100.0, 80.0, 5.0, 0.05, 0.25)
    for k, val in _v("BS-structural", "base").items():
        add(f"structural {k}", val, st[k])
    for V, val in _v("BS-structural", "insolvent_spread").items():
        add(f"insolvent {V}", val, O.structural(V, 80.0, 5.0, 0.05, 0.25)["credit_spread"])
    add("BS-01", _v("BS-warrants", "doubling_S10"), O.warrant_brentq(10.0, 10.0, 1.0, 0.05, 0.3, 1.0), 1e-10)
    add("BS-13", _v("BS-warrants", "bs13_m3"), O.warrant_brentq(10.0, 10.0, 1.0, 0.05, 0.3, 3.0), 1e-10)
    for T in (1.5, 0.75, 0.25):
        add(f"BS fig T {T}", _v("BS-figure", T), O.bs(np.array(_v("BS-figure", "S")), 20.0, T, 0.05, 0.3))
    ill = O.bs73_illustration()
    for k in ("sigma", "C", "gamma", "equity"):
        add(f"illustration {k}", _v("BS-hedge", k), ill[k])
    for dt, (up, down) in _v("BS-hedge", "one_sd").items():
        add(f"one-sd {dt}", (up, down), (ill["one_sd"][dt]["up"], ill["one_sd"][dt]["down"]), 1e-10)
    return rows


def test_golden_constants_recompute_from_the_oracle():
    rows = _recomputed()
    assert len(rows) > 150
    for label, stored, value, rtol in rows:
        assert_close(value, stored, rtol=rtol, atol=1e-300, label=label)


@pytest.mark.parametrize("value,printed", [
    (O.GOLDENS["G12"].values[(50.0, 200.0, 5.0)], "0.04085333"),
    (O.GOLDENS["G28"].values["discrete"][0], "0.996305"),
    (O.GOLDENS["GV-ME-05,05b"].values["G"], "23.2146791256"),
    (O.GOLDENS["GV-ME-07-09"].values["W"][100.0], "53.73209962368"),
    (O.GOLDENS["BS-structural"].values["base"]["credit_spread"], "0.015933334629"),
    (O.GOLDENS["BS-warrants"].values["doubling_S10"], "1.0842899487"),
    (O.GOLDENS["BS-hedge"].values["sigma"], "0.6894665655"),
    (O.GOLDENS["G09"].values["vega_per_vol_pt"], "95122.942450"),
])
def test_contract_printed_digits_are_documentation(value, printed):
    """S15: the contract's printed strings agree with the full-precision constants at their own
    printed precision (half a unit in the last printed digit)."""
    decimals = len(printed.split(".")[1])
    assert_close(value, float(printed), atol=0.5 * 10.0**-decimals * (1 + 1e-9), label=printed)
