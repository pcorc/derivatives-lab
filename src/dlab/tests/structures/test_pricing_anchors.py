"""Pricing anchors of the structures adapters (contract §5 acceptance; battery item 11, F1 / F2).

* ``test_invariant_11_f1_f2_anchors`` (replication, EXACT at the stated parameters):
  F1 (SPEC §4 F1: S 100, K 105, T .5, r .05, q .01, sigma .22): BS 4.9125167407;
  LR(201) - BS = -7.406702e-6 (|.| < 1e-5; ERRATA DO-08: "within 7e-6" is rounded down) and
  CRR(201) - BS = +4.043070e-3, both signed and vs the oracle lattices at runtime; log-log
  convergence slopes over odd n = 11, 21, ..., 401: CRR in (-1.2, -0.8), LR in (-2.2, -1.8).
  F2 (S = K = 100, T .5, r .05, q .01 INFERRED per ERRATA DO-09; model sets SPEC): BS 22%
  7.143268427414, Merton (lam .75, mu_J -.10, delta .25, sigma .22) 9.155656795338, Heston
  (kappa 2, theta .05, xi .6, rho -.7, v0 .0484) 6.799271139612 (= the Lewis oracle).
* ``test_t1_fixed_leg_values_every_engine`` (cross-method): the T1 fixed legs C(K_d), P(K_a),
  P(K_b) of the seven mock pricers vs the oracle's own engines (ERRATA DO-01, DO-02).
* ``test_f5_leg_values_and_sigmas`` (replication, APPROXIMATE: inferred r, q, slope, floor, F;
  DO.C09): Ticket-B legs at 2026-07-18, spot 745.38, T 307/365, skew (.155, .55, .09) with F
  frozen at the F5 forward.

Goldens: ``dlab.tests._p4_oracle`` (own BSM, CRR, LR, PDE, Merton series and Lewis-Merton, Lewis
Heston) at runtime and its constants; never ``dlab.structures`` nor the wrapped engines.

Sources: Phase 4 interface contract §5 acceptance (item 11, F1, F2), §10 item 11, Appendix A G16,
G17, G22; SPEC §4 F1, F2, T1, §9 item 11; ERRATA DO-01, DO-02, DO-08, DO-09, MC9.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.structures import marks as MK
from dlab.structures import pricing as PR
from dlab.tests import _p4_oracle as O
from dlab.tests._helpers import assert_close, loglog_slope

S0, R, Q, T = O.MOCK["spot"], O.MOCK["r"], O.MOCK["q"], O.MOCK["T"]
KD, KA, KB = 0.01 * S0, 1.0 * S0, 0.9 * S0
MKT = dict(spot=S0, r=R, q=Q, T=T)


@pytest.mark.replication
def test_invariant_11_f1_f2_anchors():
    """Battery item 11 (F1, F2): exact replication at the stated (F1) and inferred (F2, DO-09)
    parameters."""
    # ---- F1 -----------------------------------------------------------------------------------
    f1 = O.F1
    mk = dict(spot=f1["S"], r=f1["r"], q=f1["q"], T=f1["T"])
    K, sig = f1["K"], f1["sigma"]
    bs = PR.BSMarksPricer(**mk, marks=MK.FlatVol(sig)).price(K, "call")
    bs_or = O.bs(f1["S"], K, f1["T"], f1["r"], f1["q"], sig, 1)
    assert_close(bs, bs_or, rtol=1e-12, label="F1 BS vs oracle")
    assert_close(bs, O.F1_VALUES["bs"], rtol=1e-12, label="F1 BS constant")
    assert f"{bs:.10f}" == "4.9125167407"

    def lattice(n, method):
        return PR.LatticePricer(**mk, sigma=sig, steps=n, method=method).price(K, "call")

    lr_err = lattice(201, "lr") - bs_or
    crr_err = lattice(201, "crr") - bs_or
    assert_close(lr_err, O.lr(f1["S"], K, f1["T"], f1["r"], f1["q"], sig, 201, 1) - bs_or,
                 atol=1e-9, label="LR(201) - BS")
    assert_close(lr_err, -7.406702e-6, atol=1e-9)
    assert abs(lr_err) < 1e-5                                       # SPEC's test (DO-08)
    assert_close(crr_err, O.crr(f1["S"], K, f1["T"], f1["r"], f1["q"], sig, 201, 1) - bs_or,
                 atol=1e-7, label="CRR(201) - BS")
    assert_close(crr_err, 4.043070e-3, atol=1e-7)
    ns = np.arange(11, 402, 10)                                     # odd n = 11, 21, ..., 401
    assert ns.size == 40 and (ns % 2 == 1).all()
    crr_slope = loglog_slope(ns, [lattice(int(n), "crr") - bs_or for n in ns])
    lr_slope = loglog_slope(ns, [lattice(int(n), "lr") - bs_or for n in ns])
    assert -1.2 < crr_slope < -0.8, crr_slope                       # measured -0.987
    assert -2.2 < lr_slope < -1.8, lr_slope                         # measured -1.976

    # ---- F2 -----------------------------------------------------------------------------------
    f2 = O.F2
    mk2 = dict(spot=f2["S"], r=f2["r"], q=f2["q"], T=f2["T"])
    K2 = f2["K"]
    v_bs = PR.BSMarksPricer(**mk2, marks=MK.FlatVol(f2["bs"]["sigma"])).price(K2, "call")
    mp = f2["merton"]
    v_m = PR.MertonPricer(**mk2, sigma=mp["sigma"], lam=mp["lam"], mu_j=mp["mu_j"],
                          delta=mp["delta"]).price(K2, "call")
    v_h = PR.HestonPricer(**mk2, **f2["heston"]).price(K2, "call")
    S, T2, r2, q2 = f2["S"], f2["T"], f2["r"], f2["q"]
    assert_close(v_bs, O.bs(S, K2, T2, r2, q2, f2["bs"]["sigma"], 1), rtol=1e-12)
    assert_close(v_bs, 7.143268427414, rtol=1e-12)
    assert_close(v_m, O.merton_series(S, K2, T2, r2, q2, mp["sigma"], mp["lam"], mp["mu_j"],
                                      mp["delta"], 1), atol=1e-10)
    assert_close(v_m, O.merton_lewis(S, K2, T2, r2, q2, mp["sigma"], mp["lam"], mp["mu_j"],
                                     mp["delta"], 1), atol=1e-10)
    assert_close(v_m, 9.155656795338, atol=1e-10)
    assert_close(v_h, O.heston_lewis(S, K2, T2, r2, q2, **f2["heston"]), atol=1e-9)
    assert_close(v_h, 6.799271139612, atol=1e-9)
    for got, key in ((v_bs, "bs"), (v_m, "merton"), (v_h, "heston")):
        assert_close(got, O.F2_VALUES[key], atol=1e-9, label=f"F2 {key} constant")
    assert (f"{v_bs:.4f}", f"{v_m:.4f}", f"{v_h:.4f}") == ("7.1433", "9.1557", "6.7993")


def _t1():
    skew = MK.LogMoneynessSkew(atm=0.16, slope=0.55, floor=0.09, forward=O.MOCK_F0)
    return {
        "bs_flat": PR.BSMarksPricer(**MKT, marks=MK.FlatVol(0.16)),
        "crr801": PR.LatticePricer(**MKT, sigma=0.16, steps=801, method="crr"),
        "lr801": PR.LatticePricer(**MKT, sigma=0.16, steps=801, method="lr"),
        "fdm301": PR.FDMPricer(**MKT, sigma=0.16, n_space=301, n_time=200),
        "bs_skew": PR.BSMarksPricer(**MKT, marks=skew),
        "merton": PR.MertonPricer(**MKT, sigma=PR.variance_matched_sigma(
            0.16, lam=0.5, mu_j=-0.08, delta=0.15), lam=0.5, mu_j=-0.08, delta=0.15),
        "merton_sigma_0_1055936": PR.MertonPricer(**MKT, sigma=0.1055936, lam=0.5, mu_j=-0.08,
                                                  delta=0.15),
        "heston": PR.HestonPricer(**MKT, **O.MOCK["heston"]),
    }


# per engine: (atol on each leg vs the oracle constant, oracle function at runtime)
T1_TOL = {"bs_flat": 1e-11, "bs_skew": 1e-11, "crr801": 1e-9, "lr801": 1e-9, "fdm301": 1e-9,
          "merton": 1e-10, "merton_sigma_0_1055936": 1e-10, "heston": 1e-9}


@pytest.mark.crossval
@pytest.mark.parametrize("name", list(T1_TOL))
def test_t1_fixed_leg_values_every_engine(name):
    """C(K_d), P(K_a), P(K_b) of the T1 mock pricers vs the oracle (its constants and, for the
    model engines, its independent second method at runtime). Measured agreement <= 3.4e-13."""
    p = _t1()[name]
    g = O.T1[name]
    got = (p.price(KD, "call", role="deep"), p.price(KA, "put", role="buffer_start"),
           p.price(KB, "put", role="buffer_end"))
    assert_close(got, (g["C_d"], g["P_a"], g["P_b"]), atol=T1_TOL[name], label=name)
    assert_close(got[0] + got[1] - got[2], g["fixed"], atol=3 * T1_TOL[name])
    if name == "merton":
        for K, cp, v in ((KA, -1, got[1]), (KB, -1, got[2])):
            assert_close(v, O.merton_lewis(S0, K, T, R, Q, O.MERTON_SIGMA_DIFF, 0.5, -0.08, 0.15,
                                           cp), atol=1e-10)
    if name == "heston":
        for K, cp, v in ((KD, 1, got[0]), (KA, -1, got[1]), (KB, -1, got[2])):
            assert_close(v, O.heston_lewis(S0, K, T, R, Q, **O.MOCK["heston"], cp=cp),
                         atol=1e-9)


@pytest.mark.replication
def test_f5_leg_values_and_sigmas():
    """F5 / DO.C09 (APPROXIMATE replication: inferred r, q, slope, floor and frozen F): leg sigma
    inputs 0.550489 / 0.157879 / 0.166861 / 0.144429 and per-share leg values 730.885247 /
    30.765857 / 10.384814 / 9.758225 (1e-9 abs vs the oracle)."""
    f5 = O.F5
    TB = 307 / 365
    marks = MK.LogMoneynessSkew(atm=f5["skew"]["atm"], slope=f5["skew"]["slope"],
                                floor=f5["skew"]["floor"],
                                forward=O.forward(f5["spot"], f5["r"], f5["q"], TB))
    assert_close(marks.forward, O.F5_FORWARD, rtol=1e-15)
    p = PR.BSMarksPricer(spot=f5["spot"], r=f5["r"], q=f5["q"], T=TB, marks=marks)
    roles = ("deep", "buffer_start", "buffer_end", "cap")
    strikes, rights = O.TICKET_B["strikes"], O.TICKET_B["rights"]
    sig = [p.leg_sigma(K, role=ro) for K, ro in zip(strikes, roles)]
    val = [p.price(K, rt, role=ro) for K, rt, ro in zip(strikes, rights, roles)]
    assert_close(sig, O.F5_SIGMAS, rtol=1e-12)
    want = [O.bs(f5["spot"], K, TB, f5["r"], f5["q"], s, rt) for K, rt, s in
            zip(strikes, rights, O.F5_SIGMAS)]
    assert_close(val, want, atol=1e-9)
    assert_close(val, O.F5_LEG_VALUES, atol=1e-9)
    assert [f"{s:.6f}" for s in sig] == ["0.550489", "0.157879", "0.166861", "0.144429"]
    assert [f"{v:.6f}" for v in val] == ["730.885247", "30.765857", "10.384814", "9.758225"]
    package = sum(side * v for side, v in zip(O.TICKET_B["sides"], val))
    assert_close(package, O.F5_PACKAGE["price"], atol=1e-9)
