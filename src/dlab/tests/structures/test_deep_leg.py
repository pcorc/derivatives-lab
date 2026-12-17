"""``dlab.structures.pricing.deep_leg_check``: the S5 deep-leg guard (contract §5.2; ERRATA DO-26).

The deep call C(K_d), K_d = 0.01 L, is checked against an EXACT reference where one exists and
against the forward intrinsic FI = S e^{-qT} - K_d e^{-rT} otherwise:

| pricers (vol_basis)           | reference       | tolerance / share    | nature                   |
|-------------------------------|-----------------|----------------------|--------------------------|
| BS marks, lattice ("bs_iv")   | BS at sigma_leg | DEEP_LEG_ATOL 1e-6   | exact reference          |
| FDM ("bs_iv", PDE grid)       | BS at sigma_leg | DEEP_LEG_RTOL_GRID S | exact (validated domain) |
| Merton, Heston (model params) | FI              | DEEP_LEG_ATOL 1e-6   | negligibility assumption |

Pinned here: the mock T1 residuals of the seven engines (BS 0, Merton <= 1e-12, CRR / LR <= 1e-9,
Heston <= 1e-10, FDM 301x200 +3.3606e-3 vs the oracle PDE minus oracle BS, inside 1e-5 S); the
genuine deep put that passes on ``bs_iv`` pricers (skew slope 1: 1.4794e-6 at sigma_ref
0.901659; sigma 1.0: 2.2928e-5; CRR at sigma .9: 1.4022e-6); and the negative controls (legacy
GL-160 Heston: residual -8.0345, kind "arbitrage", ERRATA DO-01; Heston kappa 1, theta .04, xi 1,
rho -.9, v0 .04: +1.4712e-5 = the true model deep put, kind "negligibility"; FDM sigma .6 at
301x200: -1.339e-2 > 7.454e-3, kind "vs_reference", while the automatic grid passes). Test-local
pricers live in this file, never in ``dlab/structures``.

Goldens: ``dlab.tests._p4_oracle`` (own BS, PDE, Gil-Pelaez Heston with the legacy GL rule) and
the repo Lewis oracle; never the engine an adapter wraps.

Sources: Phase 4 interface contract §0.3 S5, §0.4 DO-26, §5.2, §5 acceptance; SPEC §3.2 (deep
leg note), §3.7, §10 risk (e); catalog DO.C04-DO.C06; ERRATA DO-01, DO-14, DO-15, DO-26.
"""
from __future__ import annotations

import dataclasses
import math
import pickle

import numpy as np
import pytest

from dlab.models import finite_difference, heston
from dlab.structures import _schema as SC
from dlab.structures import marks as MK
from dlab.structures import pricing as PR
from dlab.tests import _p4_oracle as O
from dlab.tests._helpers import assert_close

S0, R, Q, T = O.MOCK["spot"], O.MOCK["r"], O.MOCK["q"], O.MOCK["T"]
KD = 0.01 * S0
HES = dict(O.MOCK["heston"])
HES_ALT = dict(kappa=1.0, theta=0.04, xi=1.0, rho=-0.9, v0=0.04)
MKT = dict(spot=S0, r=R, q=Q, T=T)
FI = O.forward_intrinsic(S0, KD, T, R, Q)


def skew(slope=0.55):
    return MK.LogMoneynessSkew(atm=0.16, slope=slope, floor=0.09, forward=O.MOCK_F0)


def t1():
    return {
        "bs_flat": PR.BSMarksPricer(**MKT, marks=MK.FlatVol(0.16), name="bs_flat"),
        "crr801": PR.LatticePricer(**MKT, sigma=0.16, steps=801, method="crr", name="crr801"),
        "lr801": PR.LatticePricer(**MKT, sigma=0.16, steps=801, method="lr", name="lr801"),
        "fdm301": PR.FDMPricer(**MKT, sigma=0.16, n_space=301, n_time=200, name="fdm301"),
        "bs_skew": PR.BSMarksPricer(**MKT, marks=skew(), name="bs_skew"),
        "merton": PR.MertonPricer(**MKT, sigma=O.MERTON_SIGMA_DIFF, **O.MOCK["merton"],
                                  name="merton"),
        "heston": PR.HestonPricer(**MKT, **HES, name="heston"),
    }


# residual bound and reference per T1 engine (contract §5 acceptance)
T1_BOUND = {"bs_flat": 1e-15, "bs_skew": 1e-15, "merton": 1e-12, "crr801": 1e-9, "lr801": 1e-9,
            "heston": 1e-10}


@dataclasses.dataclass(frozen=True, kw_only=True)
class LegacyHestonPricer(PR.HestonPricer):
    """NEGATIVE CONTROL (test-local): the legacy fixed 160-node Gauss-Legendre rule on (0, 200]
    that misprices the 1%-strike call (ERRATA DO-01). Never a pricer of dlab.structures."""

    def price(self, K, right, *, role=None):
        Ka = np.asarray(K, dtype=float)
        res = heston.price(self.spot, np.atleast_1d(Ka), self.T, self.r, q=self.q, right=right,
                           kappa=self.kappa, theta=self.theta, xi=self.xi, rho=self.rho,
                           v0=self.v0, u_max=200.0, n_nodes=160)
        out = np.asarray(res.price, dtype=float).reshape(Ka.shape)
        return float(out) if Ka.ndim == 0 else out


# --------------------------------------------------------------------------------------------- #
# T1 residuals (all pass)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ["bs_flat", "crr801", "lr801", "fdm301", "bs_skew", "merton",
                                  "heston"])
def test_t1_deep_leg_residuals(name):
    p = t1()[name]
    c = PR.deep_leg_check(p, KD)
    assert isinstance(c, PR.DeepLegCheck)
    bs_ref = p.vol_basis == "bs_iv"
    assert c.reference == ("bs_closed_form" if bs_ref else "forward_intrinsic")
    assert c.assumption == SC.DEEP_LEG_ASSUMPTIONS[c.reference]
    assert c.assumption == ("exact reference" if bs_ref else "negligible deep put")
    assert_close(c.strike, 7.4538, rtol=1e-15)
    assert_close(c.forward_intrinsic, O.MOCK_FORWARD_INTRINSIC, rtol=1e-15)
    assert f"{c.forward_intrinsic:.10f}" == "729.4889822720"
    assert_close(c.log_moneyness, math.log(O.MOCK_F0 / KD), rtol=1e-14)
    assert c.log_moneyness > SC.DEEP_LEG_MIN_LOG_MONEYNESS and c.applicable
    assert c.ok is True and c.kind is None
    assert_close(c.tol, p.deep_leg_tol, rtol=1e-15)
    # identities of the record
    assert_close(c.residual, c.price - c.reference_price, atol=1e-15 * S0)
    assert_close(c.deep_put_value, c.price - c.forward_intrinsic, atol=1e-15 * S0)
    if bs_ref:
        assert_close(c.sigma_ref, p.leg_sigma(KD, role="deep"), rtol=1e-15)
        assert_close(c.reference_price, O.bs(S0, KD, T, R, Q, c.sigma_ref, 1), rtol=1e-14)
    else:
        assert math.isnan(c.sigma_ref)
        assert_close(c.reference_price, O.MOCK_FORWARD_INTRINSIC, rtol=1e-15)
    if name == "fdm301":
        # +3.3606e-3 vs the oracle PDE minus the oracle BS (1e-6 abs); passes at 1e-5 S
        want = O.fdm(S0, KD, T, R, Q, 0.16, 1, 301, 200) - O.bs(S0, KD, T, R, Q, 0.16, 1)
        assert_close(c.residual, want, atol=1e-6)
        assert_close(c.residual, O.DEEP_PUT["fdm301_sigma_0.16"], atol=1e-6)
        assert f"{c.residual:.4e}" == "3.3606e-03"
        assert abs(c.residual) <= SC.DEEP_LEG_RTOL_GRID * S0
    else:
        assert abs(c.residual) <= T1_BOUND[name], (name, c.residual)
        assert abs(c.residual) <= SC.DEEP_LEG_ATOL
    # at sigma .16 the BS deep put is 0.0 in float, so residual-vs-reference = residual-vs-FI
    assert_close(O.bs(S0, KD, T, R, Q, 0.16, 1) - FI, 0.0, atol=1e-12)


def test_deep_leg_check_record_labels_units_and_dict():
    p = t1()["heston"]
    c = PR.deep_leg_check(p, KD)
    assert not hasattr(c, "measure")                         # mixed labels -> measures only
    assert dict(c.measures) == {
        "price": ("Q-model:heston",), "deep_put_value": ("Q-model:heston",),
        "residual": ("Q-model:heston",), "reference_price": ("Q-model-free",),
        "forward_intrinsic": ("Q-model-free",)}
    cb = PR.deep_leg_check(t1()["bs_skew"], KD)
    assert cb.measures["reference_price"] == ("Q",) and cb.measures["forward_intrinsic"] == \
        ("Q-model-free",)
    numeric = [f.name for f in dataclasses.fields(c)
               if isinstance(getattr(c, f.name), float)]
    assert set(numeric) == {"strike", "price", "reference_price", "sigma_ref",
                            "forward_intrinsic", "deep_put_value", "residual", "tol",
                            "log_moneyness"}
    for f in numeric:
        assert isinstance(c.units[f], str) and c.units[f], f
    assert set(c.measures) <= {f.name for f in dataclasses.fields(c)}
    for m in (c.measures, c.units):
        with pytest.raises(TypeError):
            m["x"] = 1                                                 # read-only
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.ok = False                                                   # type: ignore[misc]
    d = c.as_dict()
    assert type(d) is dict and d["reference"] == "forward_intrinsic" and d["ok"] is True
    assert type(d["measures"]) is dict and type(d["units"]) is dict
    back = pickle.loads(pickle.dumps(d))
    assert back.keys() == d.keys() and math.isnan(back["sigma_ref"])
    floats = [k for k, v in d.items() if isinstance(v, float) and k != "sigma_ref"]
    assert_close([back[k] for k in floats], [d[k] for k in floats], rtol=1e-15)
    assert {k: v for k, v in back.items() if k not in floats and k != "sigma_ref"} == \
        {k: v for k, v in d.items() if k not in floats and k != "sigma_ref"}
    err = SC.DeepLegError(kind="arbitrage", check=d, pricer=p.name)    # the S5 raise shape
    assert_close(err.check["residual"], c.residual, rtol=1e-15)


def test_wiring_deep_leg_check_uses_the_role():
    """The BS reference is evaluated at the ROLE's sigma (leg_marks override for "deep")."""
    p = PR.BSMarksPricer(**MKT, marks=MK.FlatVol(0.16), leg_marks={"deep": MK.FlatVol(1.0)})
    c = PR.deep_leg_check(p, KD)                                  # default role "deep"
    assert_close(c.sigma_ref, 1.0, rtol=1e-15)
    assert c.ok
    c_none = PR.deep_leg_check(p, KD, role=None)
    assert_close(c_none.sigma_ref, 0.16, rtol=1e-15)
    with pytest.raises(ValueError, match="role"):
        PR.deep_leg_check(p, KD, role="plug")


# --------------------------------------------------------------------------------------------- #
# genuine deep put passes on bs_iv pricers (revision 2; DO-26)
# --------------------------------------------------------------------------------------------- #
def test_genuine_deep_put_passes_on_bs_marks_skew_slope_1():
    """Slope-1 mock skew: sigma(K_d) = 0.901659, deep put 1.4794e-6 > 1e-6. Against FI the check
    would refuse a correct price; against the exact BS reference the residual is 0.0."""
    c = PR.deep_leg_check(PR.BSMarksPricer(**MKT, marks=skew(1.0)), KD)
    assert c.ok and c.kind is None and c.reference == "bs_closed_form"
    assert_close(c.residual, 0.0, atol=1e-15)
    sig = O.skew(KD, 0.16, 1.0, 0.09, O.MOCK_F0)
    assert_close(c.sigma_ref, sig, rtol=1e-12)
    assert_close(c.sigma_ref, O.DEEP_PUT["skew_slope_1_sigma"], rtol=1e-12)
    assert f"{c.sigma_ref:.6f}" == "0.901659"
    assert_close(c.deep_put_value, O.bs(S0, KD, T, R, Q, sig, 1) - FI, atol=1e-10)
    assert_close(c.deep_put_value, 1.4794e-6, atol=5e-11)
    assert c.deep_put_value > SC.DEEP_LEG_ATOL                    # would fail vs FI at 1e-6


def test_genuine_deep_put_passes_on_per_leg_marks_sigma_1():
    marks = MK.PerLegMarks(strikes=np.array([KD, 0.9 * S0, S0, 1.5 * S0]),
                           vols=np.array([1.0, 0.17, 0.16, 0.14]), extrapolation="flat")
    p = PR.BSMarksPricer(**MKT, marks=marks)
    c = PR.deep_leg_check(p, KD)
    assert c.ok and c.kind is None and c.sigma_ref == pytest.approx(1.0, rel=1e-15)
    assert_close(c.deep_put_value, O.bs(S0, KD, T, R, Q, 1.0, 1) - FI, atol=1e-10)
    assert_close(c.deep_put_value, O.DEEP_PUT["bs_sigma_1.0"], atol=1e-10)
    assert f"{c.deep_put_value:.4e}" == "2.2928e-05"


def test_genuine_deep_put_passes_on_lattice_sigma_0_9():
    """CRR-801 at sigma .9, T 1: residual vs the BS closed form -1.1106e-7 (oracle CRR minus
    oracle BS), inside 1e-6, so the lattice passes although its deep put (1.4022e-6) exceeds
    1e-6: against FI it would be refused."""
    c = PR.deep_leg_check(PR.LatticePricer(**MKT, sigma=0.9, steps=801), KD)
    want = O.crr(S0, KD, T, R, Q, 0.9, 801, 1) - O.bs(S0, KD, T, R, Q, 0.9, 1)
    assert_close(c.residual, want, atol=1e-12)
    assert_close(c.residual, -1.1106e-7, atol=5e-12)
    assert c.ok and c.reference == "bs_closed_form"
    assert_close(c.deep_put_value, O.DEEP_PUT["bs_sigma_0.9"], atol=2e-7)
    assert c.deep_put_value > SC.DEEP_LEG_ATOL


def test_lattice_deep_leg_validated_domain():
    """NEW FINDING (reported to the lead; refines the DO-26 line "CRR-801 stays within 3.8e-9 of
    the BS closed form at every sigma", which holds on its measured grid sigma <= .8 at T 1):
    the CRR-801 deep-leg error vs BS grows with sigma sqrt(T): -3.77e-9 at .8, -1.11e-7 at .9,
    -4.14e-7 at .95 and -1.0569e-6 at sigma 1.0 (T 1), beyond DEEP_LEG_ATOL = 1e-6, so the check
    refuses it (kind "vs_reference"); LR-801 stays at +1.15e-9 there and passes. Oracle lattices
    and BS; dlab equals the oracle CRR to 0.0."""
    crr = PR.deep_leg_check(PR.LatticePricer(**MKT, sigma=1.0, steps=801), KD)
    want = O.crr(S0, KD, T, R, Q, 1.0, 801, 1) - O.bs(S0, KD, T, R, Q, 1.0, 1)
    assert_close(crr.residual, want, atol=1e-12)
    assert_close(crr.residual, -1.0569e-6, atol=5e-11)
    assert crr.ok is False and crr.kind == "vs_reference"
    lr = PR.deep_leg_check(PR.LatticePricer(**MKT, sigma=1.0, steps=801, method="lr"), KD)
    # 1 ulp in the LR u, d, p (np.exp vs math.exp) compounds over the steps: steps x eps x S = 1.3e-10 (3.8e-11 seen)
    assert_close(lr.residual, O.lr(S0, KD, T, R, Q, 1.0, 801, 1) - O.bs(S0, KD, T, R, Q, 1.0, 1),
                 atol=801 * np.finfo(float).eps * S0)
    assert lr.ok and abs(lr.residual) < 1e-8


# --------------------------------------------------------------------------------------------- #
# negative controls
# --------------------------------------------------------------------------------------------- #
def test_negative_control_legacy_heston_quadrature_is_arbitrage():
    """Legacy GL-160 on (0, 200]: deep call 721.454433 vs FI 729.4890, residual -8.0345 (DO-01).
    The oracle's own Gil-Pelaez with the same rule reproduces it (an artifact, not a price)."""
    p = LegacyHestonPricer(**MKT, **HES, name="heston_gl160")
    c = PR.deep_leg_check(p, KD)
    gl = O.heston_gp(S0, KD, T, R, Q, **HES, cp=1, quad="gl", n_nodes=160, u_max=200.0)
    assert_close(c.price, gl, atol=1e-8)
    assert f"{c.price:.6f}" == "721.454433"
    assert_close(c.residual, gl - FI, atol=1e-8)
    assert_close(c.residual, -8.0345, atol=1e-4)
    assert c.reference == "forward_intrinsic" and c.applicable
    assert c.ok is False and c.kind == "arbitrage"
    err = SC.DeepLegError(kind=c.kind, check=c.as_dict(), pricer=p.name)
    assert err.kind == "arbitrage" and err.pricer == "heston_gl160"


def test_negative_control_heston_negligibility():
    """Heston kappa 1, theta .04, xi 1, rho -.9, v0 .04 at the mock market, T 1: residual
    +1.4712e-5 equals the TRUE model deep put (Lewis oracle), so the negligibility assumption
    fails: ok False, kind "negligibility"; the error message says the value may be genuine and
    names on_deep_leg='flag'."""
    p = PR.HestonPricer(**MKT, **HES_ALT, name="heston_alt")
    c = PR.deep_leg_check(p, KD)
    want = O.heston_lewis(S0, KD, T, R, Q, **HES_ALT) - FI
    assert_close(c.residual, want, atol=1e-10)
    assert_close(c.residual, O.DEEP_PUT["heston_alt_T1"], atol=1e-10)
    assert f"{c.residual:.4e}" == "1.4712e-05"
    assert c.ok is False and c.kind == "negligibility"
    msg = str(SC.DeepLegError(kind=c.kind, check=c.as_dict(), pricer=p.name))
    assert "genuine" in msg and "on_deep_leg='flag'" in msg


def test_heston_mock_parameters_at_T5_exceed_the_negligibility_assumption():
    """The mock Heston at T 5 has a true deep put of 1.8007e-6 (Lewis), also > 1e-6 (DO-26)."""
    p = PR.HestonPricer(spot=S0, r=R, q=Q, T=5.0, **HES)
    c = PR.deep_leg_check(p, KD)
    want = O.heston_lewis(S0, KD, 5.0, R, Q, **HES) - O.forward_intrinsic(S0, KD, 5.0, R, Q)
    assert_close(c.residual, want, atol=1e-10)
    assert_close(c.residual, O.DEEP_PUT["heston_mock_T5"], atol=1e-10)
    assert c.kind == "negligibility" and not c.ok


def test_negative_control_fdm_outside_validated_domain():
    """FDM sigma .6, T 1 (sigma sqrt T = 0.6 > 0.5) on 301x200: residual -1.3386e-2 vs the BS
    closed form (oracle PDE minus oracle BS, 1e-6 abs) exceeds 1e-5 S = 7.4538e-3: refused with
    kind "vs_reference". The same sigma on the automatic grid passes: -6.5753e-3, equal to the
    oracle PDE on the grid the engine chooses (429 x 200, read from the engine's diagnostics as
    an input) minus the oracle BS (1e-9 abs; contract §5 acceptance: -6.575e-3)."""
    p = PR.FDMPricer(**MKT, sigma=0.6, n_space=301, n_time=200)
    c = PR.deep_leg_check(p, KD)
    want = O.fdm(S0, KD, T, R, Q, 0.6, 1, 301, 200) - O.bs(S0, KD, T, R, Q, 0.6, 1)
    assert_close(c.residual, want, atol=1e-6)
    assert_close(c.residual, O.DEEP_PUT["fdm301_sigma_0.6"], atol=1e-6)
    assert f"{c.residual:.3e}" == "-1.339e-02"
    assert c.tol == pytest.approx(7.4538e-3, rel=1e-12) and abs(c.residual) > c.tol
    assert c.ok is False and c.kind == "vs_reference"
    auto = PR.FDMPricer(**MKT, sigma=0.6, n_space=None, n_time=None)
    ca = PR.deep_leg_check(auto, KD)
    grid = finite_difference.price(S0, KD, T, R, 0.6, Q, "call").diagnostics   # input: the grid
    n_space, n_time = int(grid["n_space"]), int(grid["n_time"])
    want_auto = O.fdm(S0, KD, T, R, Q, 0.6, 1, n_space, n_time) - O.bs(S0, KD, T, R, Q, 0.6, 1)
    assert_close(ca.residual, want_auto, atol=1e-9, label="auto grid vs oracle PDE")
    assert_close(ca.residual, -6.5753e-3, atol=5e-8, label="contract -6.575e-3")
    assert f"{ca.residual:.3e}" == "-6.575e-03"
    assert ca.ok and abs(ca.residual) <= ca.tol and ca.residual < 0.0


# --------------------------------------------------------------------------------------------- #
# FDM deep-leg domain (R2-F1): the residual is the spatial truncation error, driven by carry and T
# --------------------------------------------------------------------------------------------- #
def _fdm_spatial_error(S, K, T, r, q, sig, n_space):
    """Leading-order spatial truncation error of the log-space central differences on the
    linear-in-S deep call (derived in-test; the half-width max(5 w, |ln(K/S)| + 3 w), w = sigma
    sqrt(T), is the documented grid of both the engine and the oracle PDE):
    eps = S e^{-qT} T dx^2 [(r - q)/6 - sigma^2/24], dx = 2 half / (n_space - 1)."""
    w = sig * math.sqrt(T)
    half = max(5.0 * w, abs(math.log(K / S)) + 3.0 * w)
    dx = 2.0 * half / (n_space - 1)
    return S * math.exp(-q * T) * T * dx * dx * ((r - q) / 6.0 - sig * sig / 24.0)


# (T, sigma, r, q, n_space): carry-driven (+), vol-driven (-), r = q = 0, negative carry, grids
_FDM_MODEL_POINTS = [
    (1.0, 0.16, R, Q, 301), (2.0, 0.10, R, Q, 301), (2.0, 0.10, R, Q, 601),
    (2.0, 0.10, R, Q, 1201), (5.0, 0.16, R, Q, 301), (5.0, 0.16, 0.0, 0.0, 301),
    (1.0, 0.16, 0.08, 0.0, 301), (1.0, 0.6, R, Q, 301), (1.0, 0.16, 0.0, 0.03, 301),
    (0.25, 0.9, R, Q, 301), (307 / 365, 0.5, R, Q, 301)]


def test_fdm_deep_leg_residual_is_the_spatial_truncation_error():
    """R2-F1: the oracle PDE's deep-leg residual vs the oracle BS equals the in-test truncation
    estimate eps = S e^{-qT} T dx^2 [(r - q)/6 - sigma^2/24] to 1% (+ 2e-8 S) at every point:
    carry (r - q) T pushes it up, sigma^2 T down (r = q = 0, T 5: -0.76 tol; r .08, q 0, T 1:
    +1.41 tol); it is scale-free in S, falls about 4x per doubling of n_space and does not move
    with n_time. dlab's FDMPricer equals the oracle PDE (1e-9 abs) on the same points."""
    for T_, sig, r, q, ns in _FDM_MODEL_POINTS:
        lab = f"T={T_:.4f} sigma={sig} r={r} q={q} n_space={ns}"
        res = O.fdm(S0, KD, T_, r, q, sig, 1, ns, 200) - O.bs(S0, KD, T_, r, q, sig, 1)
        eps = _fdm_spatial_error(S0, KD, T_, r, q, sig, ns)
        assert_close(res, eps, rtol=0.01, atol=2e-8 * S0, label=lab)
        p = PR.FDMPricer(spot=S0, r=r, q=q, T=T_, sigma=sig, n_space=ns, n_time=200)
        c = PR.deep_leg_check(p, KD)
        assert_close(c.residual, res, atol=1e-9, label=f"dlab vs oracle PDE {lab}")
        assert c.ok is (abs(res) <= SC.DEEP_LEG_RTOL_GRID * S0), lab
    # scale-free in S; n_time does nothing; n_space 301 -> 601 -> 1201 about 4x each
    rel = [(O.fdm(s, 0.01 * s, 2.0, R, Q, 0.10, 1, 301, 200)
            - O.bs(s, 0.01 * s, 2.0, R, Q, 0.10, 1)) / s for s in (100.0, S0, 6000.0)]
    assert_close(rel, rel[1], rtol=1e-8, label="residual / S across S")
    r200 = O.fdm(S0, KD, 2.0, R, Q, 0.10, 1, 301, 200) - O.bs(S0, KD, 2.0, R, Q, 0.10, 1)
    r1000 = O.fdm(S0, KD, 2.0, R, Q, 0.10, 1, 301, 1000) - O.bs(S0, KD, 2.0, R, Q, 0.10, 1)
    assert_close(r1000, r200, rtol=2e-3, label="n_time 200 vs 1000")
    r601 = O.fdm(S0, KD, 2.0, R, Q, 0.10, 1, 601, 200) - O.bs(S0, KD, 2.0, R, Q, 0.10, 1)
    assert 3.9 < r200 / r601 < 4.1


def test_fdm_deep_leg_refused_at_low_sigma_sqrt_t_long_term():
    """R2-F1 regression: T 2, sigma .10 (sigma sqrt(T) = 0.14, inside the old "sigma sqrt(T) <=
    0.5 at 301x200" claim) is refused on 301x200: residual +7.5662e-3 (oracle PDE minus oracle
    BS, 1e-9 abs) > 1e-5 S = 7.4538e-3, kind "vs_reference". The cause is spatial and
    carry-driven: 301x1000 is still refused (+7.5577e-3), 601x200 passes (+1.8982e-3)."""
    mkt2 = dict(spot=S0, r=R, q=Q, T=2.0)
    ref = O.bs(S0, KD, 2.0, R, Q, 0.10, 1)
    for ns, nt, ok, golden in ((301, 200, False, 7.5662e-3), (301, 1000, False, 7.5577e-3),
                               (601, 200, True, 1.8982e-3)):
        c = PR.deep_leg_check(PR.FDMPricer(**mkt2, sigma=0.10, n_space=ns, n_time=nt), KD)
        assert_close(c.residual, O.fdm(S0, KD, 2.0, R, Q, 0.10, 1, ns, nt) - ref, atol=1e-9,
                     label=f"{ns}x{nt}")
        assert_close(c.residual, golden, atol=5e-8, label=f"{ns}x{nt} constant")
        assert_close(c.tol, 7.4538e-3, rtol=1e-12)
        assert c.ok is ok and c.kind == (None if ok else "vs_reference"), (ns, nt)


def test_fdm_documented_deep_leg_domain_passes():
    """R2-F1: every point of the domain documented in the FDMPricer docstring passes the S5
    check, residual vs the oracle BS. 301x200 at the mock carry: 0.05 <= sigma <= 0.5 and
    T <= 367/365 (worst -0.89 tol at sigma .5). Automatic grid at the mock carry: sigma sqrt(T)
    <= 0.5 for 0.25 <= T <= 5 and sigma sqrt(T) <= 0.6 for 1 <= T <= 5 (worst -0.88 tol).
    Outside: 301x200 at T .25, sigma .9 (sigma sqrt(T) .45) is refused (-1.13 tol), and so are the
    automatic grid at T .25, sigma sqrt(T) .6 (-1.23 tol) and at T 7, sigma sqrt(T) .5 (+1.43)."""
    def check(T_, sig, ns, nt):
        c = PR.deep_leg_check(PR.FDMPricer(spot=S0, r=R, q=Q, T=T_, sigma=sig, n_space=ns,
                                           n_time=nt), KD)
        assert_close(c.residual, c.price - O.bs(S0, KD, T_, R, Q, sig, 1), atol=1e-12)
        return c

    for T_ in (1 / 365, 7 / 365, 0.25, 0.5, 0.75, 1.0, 367 / 365):
        for sig in (0.05, 0.10, 0.16, 0.30, 0.40, 0.50):
            c = check(T_, sig, 301, 200)
            assert c.ok and abs(c.residual) <= 0.9 * c.tol, ("301x200", T_, sig, c.residual)
    for T_ in (0.25, 0.5, 1.0, 2.0, 3.0, 5.0):
        for w in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5) + ((0.6,) if T_ >= 1.0 else ()):
            c = check(T_, w / math.sqrt(T_), None, None)
            assert c.ok and abs(c.residual) <= 0.9 * c.tol, ("auto", T_, w, c.residual)
    for T_, sig, ns, nt in ((0.25, 0.9, 301, 200), (0.25, 1.2, None, None),
                            (7.0, 0.5 / math.sqrt(7.0), None, None)):
        c = check(T_, sig, ns, nt)
        assert c.ok is False and c.kind == "vs_reference", (T_, sig, ns, c.residual)


# --------------------------------------------------------------------------------------------- #
# lattice deep-leg domain (R2-F5): the CRR error is proportional to S
# --------------------------------------------------------------------------------------------- #
def test_lattice_deep_leg_error_scales_with_spot():
    """R2-F5: the CRR-801 deep-leg error is c(sigma sqrt(T)) x S (residual / S identical at
    S 100, 745.38 and 6000: -5.557e-10 at sigma .95, T 1), while DEEP_LEG_ATOL = 1e-6 is absolute,
    so the validated domain shrinks as S grows: sigma .95 passes at S 745.38 (-4.142e-7) and is
    refused at S 6000 (-3.334e-6, kind "vs_reference"). Oracle CRR minus oracle BS."""
    rel = []
    for s, ok in ((100.0, True), (S0, True), (6000.0, False)):
        kd = 0.01 * s
        c = PR.deep_leg_check(PR.LatticePricer(spot=s, r=R, q=Q, T=T, sigma=0.95, steps=801), kd)
        want = O.crr(s, kd, T, R, Q, 0.95, 801, 1) - O.bs(s, kd, T, R, Q, 0.95, 1)
        assert_close(c.residual, want, atol=1e-12 * s, label=f"S={s}")
        assert c.ok is ok and c.kind == (None if ok else "vs_reference"), s
        rel.append(c.residual / s)
    assert_close(rel, -5.5574e-10, rtol=1e-4, label="residual / S")
    assert_close(rel[2] * 6000.0, -3.3344e-6, atol=5e-11)


# --------------------------------------------------------------------------------------------- #
# applicability, NaN, validation
# --------------------------------------------------------------------------------------------- #
def test_check_not_applicable_below_log_moneyness_3():
    """ln(F/K) < 3 records applicable=False and ok=True, still reporting the residual: Merton
    with diffusion sigma 1.0 at K = 0.06 S0 has a large genuine put (vs FI) but is not checked."""
    p = PR.MertonPricer(**MKT, sigma=1.0, lam=0.5, mu_j=-0.08, delta=0.15)
    K = 0.06 * S0
    c = PR.deep_leg_check(p, K)
    assert_close(c.log_moneyness, math.log(O.MOCK_F0 / K), rtol=1e-14)
    assert c.log_moneyness < SC.DEEP_LEG_MIN_LOG_MONEYNESS
    assert c.applicable is False and c.ok is True and c.kind is None
    assert c.residual > 100 * c.tol
    c_d = PR.deep_leg_check(p, KD)                                 # at K_d it applies and fails
    assert c_d.applicable and not c_d.ok and c_d.kind == "negligibility"


def test_nan_deep_price_is_never_ok():
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class NaNDeep(PR.BSMarksPricer):
        def price(self, K, right, *, role=None):
            return float("nan") if role == "deep" else super().price(K, right, role=role)

    c = PR.deep_leg_check(NaNDeep(**MKT, marks=MK.FlatVol(0.16)), KD)
    assert math.isnan(c.residual) and c.ok is False and c.kind == "vs_reference"
    # the NaN came from the pricer, not from the wrapped BS engine (which reports nothing)
    assert c.diagnostics["engine_nan"] is True and c.diagnostics["engine_warnings"] == ()


_ENGINE_NAN_CASES = {
    # the mock Heston about 3 s before expiry: quadrature non-convergence (forward intrinsic ref.)
    "heston_mock_T_1e-7": ("heston", 1e-7, dict(HES)),
    # a T 1 Heston with a near-singular variance (forward intrinsic reference)
    "heston_T1_extreme": ("heston", 1.0, dict(kappa=0.05, theta=0.04, xi=1.0, rho=-0.99,
                                               v0=1e-4)),
    # a PDE grid whose cell Peclet number exceeds 3 (BS closed-form reference)
    "fdm_sigma_0.01": ("fdm", 1.0, dict(sigma=0.01, n_space=301, n_time=200)),
}


@pytest.mark.parametrize("case", list(_ENGINE_NAN_CASES))
def test_engine_nan_deep_price_is_diagnosed(case):
    """R2-F2 / F6(a): a NaN deep price from the WRAPPED ENGINE (finite inputs) is returned as NaN
    by the adapter (contract §5.1), the check is not ok, kind stays in the contract set
    ("vs_reference"), and the record carries the engine's own explanation
    (``diagnostics["engine_nan"]`` True and ``diagnostics["engine_warnings"]``, which equal the
    engine's PricingResult diagnostics for the same inputs: its ``warnings`` and ``error``), so a
    DeepLegError raised from it carries the right cause instead of only the BS / PDE hint."""
    engine, T_, kw = _ENGINE_NAN_CASES[case]
    mkt = dict(spot=S0, r=R, q=Q, T=T_)
    if engine == "heston":
        p = PR.HestonPricer(**mkt, **kw)
        diag = heston.price(S0, KD, T_, R, q=Q, right="call", **kw).diagnostics
        assert diag["quad_converged"] is False                     # the engine's own cause
        ref = "forward_intrinsic"
    else:
        p = PR.FDMPricer(**mkt, **kw)
        diag = finite_difference.price(S0, KD, T_, R, kw["sigma"], Q, "call",
                                       n_space=kw["n_space"], n_time=kw["n_time"]).diagnostics
        ref = "bs_closed_form"
    want = tuple(diag.get("warnings", ())) + ((diag["error"],) if diag.get("error") else ())
    assert len(want) >= 1
    assert math.isnan(p.price(KD, "call", role="deep"))
    c = PR.deep_leg_check(p, KD)
    assert math.isnan(c.price) and math.isnan(c.residual)
    assert c.reference == ref and c.applicable
    assert c.ok is False and c.kind == "vs_reference"
    assert c.kind in SC.DEEP_LEG_FAILURE_KINDS
    assert c.diagnostics["engine_nan"] is True
    assert c.diagnostics["engine_warnings"] == want
    assert isinstance(c.units["diagnostics"], str) and c.units["diagnostics"]
    with pytest.raises(TypeError):
        c.diagnostics["engine_nan"] = False                        # read-only
    d = c.as_dict()
    assert type(d["diagnostics"]) is dict and d["diagnostics"]["engine_warnings"] == want
    err = SC.DeepLegError(kind=c.kind, check=d, pricer=p.name)
    assert err.check["diagnostics"]["engine_nan"] is True
    msg = str(err)                     # the message names the NaN and quotes the engine's cause
    assert "returned NaN" in msg and all(w in msg for w in want)
    assert "truncation error" not in msg and "BS closed form" not in msg   # no grid-error hint
    back = pickle.loads(pickle.dumps(err))
    assert back.check["diagnostics"]["engine_warnings"] == want


def test_finite_deep_price_records_no_engine_nan():
    for name in ("bs_skew", "fdm301", "heston"):
        c = PR.deep_leg_check(t1()[name], KD)
        assert dict(c.diagnostics) == {"engine_nan": False, "engine_warnings": ()}, name


def test_deep_leg_check_validation():
    p = t1()["bs_flat"]
    for bad in (0.0, -1.0, np.nan, np.inf, True, "7.45", np.array([KD, KD])):
        with pytest.raises(ValueError, match="strike"):
            PR.deep_leg_check(p, bad)
    with pytest.raises(ValueError, match="pricer"):
        PR.deep_leg_check(object(), KD)
    c = PR.deep_leg_check(p, np.float64(KD))
    assert type(c.strike) is float and type(c.price) is float


def test_expired_pricer_deep_leg_equals_forward_intrinsic():
    """At T = 0 the BS engine gives undiscounted intrinsic, which equals FI at T = 0, so the
    check passes (mark at expiry; DO-23)."""
    p = PR.BSMarksPricer(spot=700.0, r=R, q=Q, T=0.0, marks=skew())
    c = PR.deep_leg_check(p, KD)
    assert c.ok and abs(c.residual) <= 1e-12 and abs(c.deep_put_value) <= 1e-12
    assert_close(c.forward_intrinsic, 700.0 - KD, rtol=1e-15)
