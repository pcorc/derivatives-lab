"""``dlab.structures.sensitivity``: cap curves and the leg-bump Jacobian (contract §8; gate G5).

Battery items owned here (contract §10):
* item 3  ``test_invariant_03_cap_monotonicity_feasible_grids`` (invariant): the cap is strictly
  increasing on the DO-13 feasible grids (atm above the floor; rate with the forward re-anchored
  and frozen, stated; multiplier) and pinned there; the DO-16 floor counter-example is asserted
  NON-monotone, so a later "fix" cannot hide it; atm <= 0.08 gives a constant cap.
* item 4  ``test_invariant_04_jacobian_signs`` (invariant): +1 vol point on one role at a time
  (ERRATA DO-03 semantics): buffer_start cap down, buffer_end up, cap up, |deep| < 1e-6.
* item 11 ``test_invariant_11_t2_anchors`` (replication, R-exact): T2 caps vs the runtime oracle
  (|dcap| <= 1e-8) plus the 4-dp strings 14.0154 / 17.0251 / 17.1439 (S15: 17.143854 lies 0.4e-5
  pts from a rounding boundary), the parallel contrast 16.6261, and the binding wall clock
  < 10 s (SPEC §8 Phase 3).

Goldens: ``dlab.tests._p4_oracle`` only (its own BS closed form and skew, ``oracle_solve_plug``
at xtol 1e-12 at runtime; its CAP_GRIDS / T2 constants cross-checked); inputs from
``dlab.tests._p4_structures``. dlab solves at xtol 1e-6 in strike, i.e. at most 1e-6 / L =
1.3e-9 of cap, inside the 1e-8 anchor tolerance (contract S15).

Sources: contract §8, §10 items 3, 4, 11, §0.3 S5, S9, S15, Appendix A G8, G12, G30; SPEC
§3.9, §4 F7/T2, §6.4, §9 items 3, 4, 11; catalog DO.C11; ERRATA DO-03, DO-13, DO-16, DO-17,
DO-26.
"""
from __future__ import annotations

import dataclasses
import math
import time

import numpy as np
import pytest

from dlab.structures import _schema as SC
from dlab.structures import roll as RL
from dlab.structures import sensitivity as SE
from dlab.structures.marks import FlatVol, LogMoneynessSkew, PerLegMarks
from dlab.tests import _p4_oracle as O
from dlab.tests import _p4_structures as P4
from dlab.tests._helpers import assert_close

S0, R, Q, T = O.MOCK["spot"], O.MOCK["r"], O.MOCK["q"], O.MOCK["T"]
M = O.MOCK["multiplier"]
SK = O.MOCK["skew"]
MKT = {"spot": S0, "r": R, "q": Q, "T": T}
K_D, K_A, K_B, K_LO = 0.01 * S0, 1.00 * S0, 0.90 * S0, 1.01 * S0
ROLES = ("deep", "buffer_start", "buffer_end", "cap")


def mock_marks(**changes) -> LogMoneynessSkew:
    """The mock skew (0.16, 0.55, 0.09) with F frozen at S0 e^{(r - q) T} (inputs only)."""
    return LogMoneynessSkew(atm=changes.get("atm", SK["atm"]), slope=changes.get("slope",
                            SK["slope"]), floor=changes.get("floor", SK["floor"]),
                            forward=O.MOCK_F0)


# --------------------------------------------------------------------------------------------- #
# oracle (independent BS closed form and skew; runtime solves)
# --------------------------------------------------------------------------------------------- #
def _bumped(role, K, cp) -> bool:
    """DO-03: which oracle prices see the bump. The deep call is the only call below S0, the cap
    trial strikes are the calls above S0, the buffer puts sit above / below 0.95 S0."""
    if role is None:
        return False
    if role == "parallel":
        return True
    if role == "deep":
        return cp == 1 and K < S0
    if role == "cap":
        return cp == 1 and K > S0
    if role == "buffer_start":
        return cp == -1 and K > 0.95 * S0
    if role == "buffer_end":
        return cp == -1 and K < 0.95 * S0
    raise KeyError(role)


def skew_fn(*, atm=SK["atm"], slope=SK["slope"], floor=SK["floor"], F=O.MOCK_F0, r=R, role=None,
            bump=0.01):
    """Oracle price_fn(K, cp): BS at sigma(K) = skew(K) (+ bump on the DO-03 role)."""
    def fn(K, cp):
        s = O.skew(K, atm, slope, floor, F) + (bump if _bumped(role, K, cp) else 0.0)
        return O.bs(S0, K, T, r, Q, s, cp)
    return fn


def flat_fn(sigma, *, role=None, bump=0.01):
    def fn(K, cp):
        return O.bs(S0, K, T, R, Q, sigma + (bump if _bumped(role, K, cp) else 0.0), cp)
    return fn


def ocap(fn, m=M) -> float:
    return O.oracle_solve_plug(fn, S0, m)["cap_vs_level"]


# --------------------------------------------------------------------------------------------- #
# leg_bump_jacobian (T2; items 4 and 11)
# --------------------------------------------------------------------------------------------- #
_JAC: dict = {}


def mock_jacobian():
    """The T2 Jacobian on the mock skew, timed (computed once per module)."""
    if "jac" not in _JAC:
        t0 = time.perf_counter()
        _JAC["jac"] = SE.leg_bump_jacobian(P4.ticket_a_mock(), mock_marks(), **MKT)
        _JAC["seconds"] = time.perf_counter() - t0
    return _JAC["jac"], _JAC["seconds"]


@pytest.mark.invariant
def test_invariant_04_jacobian_signs():
    """+1 vol point (absolute 0.01) on one role at a time: the long 100% put (buffer_start)
    lowers the cap, the short 90% put (buffer_end) and the short call (cap) raise it, and the
    deep call does nothing (|dcap| < 1e-6; measured 0.0: deep vega 9.5e-14 per share)."""
    jac, _ = mock_jacobian()
    d = dict(zip(jac.roles.tolist(), jac.dcap.tolist()))
    assert tuple(jac.roles.tolist()) == ROLES
    assert abs(d["deep"]) < 1e-6
    assert d["buffer_start"] < 0.0
    assert d["buffer_end"] > 0.0
    assert d["cap"] > 0.0
    assert jac.parallel_dcap > 0.0
    # signs AND values (|dcap| <= 1e-8 vs the runtime oracle; contract §8)
    base = ocap(skew_fn())
    for role in ROLES:
        assert_close(d[role], ocap(skew_fn(role=role)) - base, atol=2e-8, label=role)


@pytest.mark.replication
def test_invariant_11_t2_anchors():
    """R-exact T2 (SPEC §4 T2 under ERRATA DO-03 bump semantics): base 15.675644%, deep
    15.675644% (+0), buffer_start 14.015418% (-1.660226), buffer_end 17.025119% (+1.349475), cap
    17.143854% (+1.468210), parallel 16.626082% (+0.950438); |dcap| <= 1e-8 vs the runtime
    oracle, 4-dp strings as documentation (S15), wall clock < 10 s (binding; SPEC §8 Phase 3)."""
    jac, seconds = mock_jacobian()
    assert seconds < 10.0                                   # binding (measured ~0.07 s for BS)
    base = ocap(skew_fn())
    assert_close(jac.cap_base, base, atol=1e-8)
    assert_close(base, O.T2["base"], rtol=1e-12)            # oracle self-consistency
    caps = dict(zip(jac.roles.tolist(), jac.cap_bumped.tolist()))
    for role in ROLES:
        o = ocap(skew_fn(role=role))
        assert_close(caps[role], o, atol=1e-8, label=role)
        assert_close(o, O.T2[role], rtol=1e-12, label=f"oracle {role}")
    o_par = ocap(skew_fn(role="parallel"))
    assert_close(jac.parallel_cap, o_par, atol=1e-8)
    assert_close(o_par, O.T2["parallel"], rtol=1e-12)
    assert_close(jac.dcap, jac.cap_bumped - jac.cap_base, rtol=1e-15, atol=1e-18)
    assert_close(jac.parallel_dcap, jac.parallel_cap - jac.cap_base, rtol=1e-15)
    strings = {role: f"{100.0 * c:.4f}" for role, c in caps.items()}
    assert strings == {"deep": "15.6756", "buffer_start": "14.0154", "buffer_end": "17.0251",
                       "cap": "17.1439"}
    assert f"{100.0 * jac.cap_base:.4f}" == "15.6756"
    assert f"{100.0 * jac.parallel_cap:.4f}" == "16.6261"
    # T2 dcap in percentage points (SPEC: -1.6602 / +1.3495 / +1.4682; parallel +0.9504)
    pts = {role: f"{round(100.0 * d, 4) + 0.0:+.4f}"            # + 0.0: no "-0.0000"
           for role, d in zip(jac.roles.tolist(), jac.dcap.tolist())}
    assert pts == {"deep": "+0.0000", "buffer_start": "-1.6602", "buffer_end": "+1.3495",
                   "cap": "+1.4682"}
    assert f"{100.0 * jac.parallel_dcap:+.4f}" == "+0.9504"


class RecordingMarks:
    """TEST-LOCAL VolMarks that records every strike it prices; ``shifted`` returns a recording
    child (registered on the root) so each bumped role's strikes can be inspected (DO-03)."""

    def __init__(self, base, dv=0.0, registry=None):
        self.base, self.dv = base, dv
        self.log: list[float] = []
        self.children = registry if registry is not None else []
        self.name = f"recording{dv:+g}"

    def __call__(self, K):
        a = np.asarray(K, dtype=float)
        self.log.extend(np.atleast_1d(a).ravel().tolist())
        out = np.asarray(self.base(K), dtype=float) + self.dv
        return float(out) if a.ndim == 0 else out

    def shifted(self, dv):
        child = RecordingMarks(self.base, self.dv + dv, registry=self.children)
        self.children.append(child)
        return child


def test_jacobian_bump_semantics_do03():
    """ERRATA DO-03: a fixed leg sees sigma(K_i) + bump at its own strike only; the cap role sees
    sigma(K) + bump at every trial strike of the short call (all >= K_lo = 1.01 L) and never at
    K_d (keyed by role, not by right); the parallel shift sees every strike. The recording marks
    reproduce the mock skew, so the result also equals the T2 caps."""
    rec = RecordingMarks(mock_marks())
    jac = SE.leg_bump_jacobian(P4.ticket_a_mock(), rec, **MKT)
    kids = rec.children
    assert len(kids) == 5 and all(k.dv == pytest.approx(0.01, abs=1e-15) for k in kids)

    def only(k, K):
        return bool(k.log) and all(abs(x - K) <= 1e-12 * K for x in k.log)

    deep = [k for k in kids if only(k, K_D)]
    put_a = [k for k in kids if only(k, K_A)]
    put_b = [k for k in kids if only(k, K_B)]
    cap = [k for k in kids if k.log and min(k.log) >= K_LO * (1 - 1e-15)]
    assert len(deep) == len(put_a) == len(put_b) == len(cap) == 1
    rest = [k for k in kids if k not in (*deep, *put_a, *put_b, *cap)]
    assert len(rest) == 1                                        # the parallel shift
    par = rest[0].log
    for K in (K_D, K_A, K_B):
        assert any(abs(x - K) <= 1e-12 * K for x in par)
    assert max(par) > K_LO
    assert len(cap[0].log) > 400                                # S6 grid + probes + trials
    assert all(abs(x - K_D) > 1.0 for x in cap[0].log)           # deep never sees the cap bump
    caps = dict(zip(jac.roles.tolist(), jac.cap_bumped.tolist()))
    assert_close(caps["cap"], O.T2["cap"], atol=1e-8)
    assert_close(caps["buffer_start"], O.T2["buffer_start"], atol=1e-8)


def test_jacobian_flat_marks_vs_oracle():
    """The Jacobian under FlatVol(0.16): each role's cap vs the oracle with the DO-03 bump (BS
    flat base 16.218186%)."""
    jac = SE.leg_bump_jacobian(P4.ticket_a_mock(), FlatVol(0.16), **MKT)
    assert_close(jac.cap_base, ocap(flat_fn(0.16)), atol=1e-8)
    for role, c in zip(jac.roles.tolist(), jac.cap_bumped.tolist()):
        assert_close(c, ocap(flat_fn(0.16, role=role)), atol=1e-8, label=role)
    assert_close(jac.parallel_cap, ocap(flat_fn(0.17)), atol=1e-8)
    assert f"{100.0 * jac.cap_base:.4f}" == "16.2182"


def test_jacobian_result_type_and_labels():
    jac, _ = mock_jacobian()
    assert isinstance(jac, SE.LegJacobian)
    assert jac.measure == "Q" and jac.basis == "cap_vs_level"
    assert_close(jac.bump, 0.01, rtol=1e-15)
    for name in ("roles", "cap_bumped", "dcap"):
        a = getattr(jac, name)
        assert isinstance(a, np.ndarray) and a.shape == (4,) and not a.flags.writeable
    for name in ("cap_base", "parallel_cap", "parallel_dcap", "bump"):
        assert type(getattr(jac, name)) is float
    for name in ("roles", "cap_base", "cap_bumped", "dcap", "parallel_cap", "parallel_dcap",
                 "bump", "basis"):
        assert name in jac.units, name
    assert "vol" in jac.units["bump"] and "cap" in jac.units["dcap"]
    params = dataclasses.fields(jac)
    assert jac.__dataclass_params__.frozen and not jac.__dataclass_params__.eq
    assert {f.name for f in params} >= {"roles", "cap_base", "cap_bumped", "dcap",
                                         "parallel_cap", "parallel_dcap", "bump", "basis",
                                         "measure", "units", "diagnostics"}
    dg = jac.diagnostics
    assert_close(dg["plug_base"], O.T1["bs_skew"]["plug"], atol=1e-5)
    assert len(dg["plug_bumped"]) == 4 and dg["failures"] == ()
    assert_close(dg["cap_vs_reference_bumped"], jac.cap_bumped, rtol=1e-15)   # L = ref (mock)
    assert all(dg["deep_leg_ok"])
    with pytest.raises(dataclasses.FrozenInstanceError):
        jac.bump = 0.02                                        # type: ignore[misc]


def test_jacobian_validation():
    terms = P4.ticket_a_mock()
    with pytest.raises(ValueError, match="bump"):
        SE.leg_bump_jacobian(terms, mock_marks(), **MKT, bump=0.0)
    with pytest.raises(ValueError, match="bump"):
        SE.leg_bump_jacobian(terms, mock_marks(), **MKT, bump=math.nan)
    with pytest.raises(ValueError, match="bump"):
        SE.leg_bump_jacobian(terms, mock_marks(), **MKT, bump=True)
    with pytest.raises(ValueError, match="marks"):
        SE.leg_bump_jacobian(terms, 0.16, **MKT)
    with pytest.raises(ValueError, match="terms"):
        SE.leg_bump_jacobian(P4.ticket_b(), mock_marks(), **MKT)
    with pytest.raises(ValueError, match="spot"):
        SE.leg_bump_jacobian(terms, mock_marks(), spot=-1.0, r=R, q=Q, T=T)
    with pytest.raises(ValueError, match=r"^r \("):
        SE.leg_bump_jacobian(terms, mock_marks(), spot=S0, r=math.inf, q=Q, T=T)
    with pytest.raises(SC.ClockError) as ei:
        SE.leg_bump_jacobian(terms, mock_marks(), spot=S0, r=R, q=Q, T=0.9)
    assert ei.value.kind == "mismatch"


# --------------------------------------------------------------------------------------------- #
# cap_curve (item 3, slope regression, F7 endpoints, arguments, failures)
# --------------------------------------------------------------------------------------------- #
def curve(over, grid, *, marks=None, **kw):
    return SE.cap_curve(P4.ticket_a_mock(), mock_marks() if marks is None else marks,
                        over=over, grid=grid, **MKT, **kw)


def strictly_increasing(a) -> bool:
    return bool(np.all(np.diff(np.asarray(a, dtype=float)) > 0.0))


@pytest.mark.invariant
def test_invariant_03_cap_monotonicity_feasible_grids():
    """DO-13 / DO-16: strictly increasing and pinned (|dcap| <= 1e-8 vs the runtime oracle) on
    atm 0.12 / 0.16 / 0.20 (12.5529 / 15.6756 / 19.5877%), rate 0.02 / 0.042 / 0.06 with the
    forward re-anchored (11.0913 / 15.6756 / 19.6396%) and frozen (11.2732 / 15.6756 / 19.4974%),
    multiplier 0.98 / 0.9889 / 0.995 (12.0818 / 15.6756 / 18.9356%). The floor counter-example
    atm 0.085 / 0.09 / 0.095 / 0.10 (11.6923 / 11.7830 / 11.3064 / 11.4898%) is asserted
    NON-monotone, and atm <= 0.08 gives the constant 11.5965% (every priced strike floored)."""
    F_re = {x: S0 * math.exp((x - Q) * T) for x in (0.02, 0.042, 0.06)}
    cases = {
        "atm": (curve("atm", (0.12, 0.16, 0.20)), {x: skew_fn(atm=x) for x in (0.12, 0.16, 0.2)},
                {x: M for x in (0.12, 0.16, 0.2)}, O.CAP_GRIDS["atm"]),
        "rate_reanchored": (curve("rate", (0.02, 0.042, 0.06), reanchor_forward=True),
                            {x: skew_fn(r=x, F=F_re[x]) for x in F_re}, {x: M for x in F_re},
                            O.CAP_GRIDS["rate_reanchored"]),
        "rate_frozen": (curve("rate", (0.02, 0.042, 0.06), reanchor_forward=False),
                        {x: skew_fn(r=x) for x in F_re}, {x: M for x in F_re},
                        O.CAP_GRIDS["rate_frozen"]),
        "multiplier": (curve("multiplier", (0.98, 0.9889, 0.995)),
                       {x: skew_fn() for x in (0.98, 0.9889, 0.995)},
                       {x: x for x in (0.98, 0.9889, 0.995)}, O.CAP_GRIDS["multiplier"]),
    }
    four_dp = {"atm": ("12.5529", "15.6756", "19.5877"),
               "rate_reanchored": ("11.0913", "15.6756", "19.6396"),
               "rate_frozen": ("11.2732", "15.6756", "19.4974"),
               "multiplier": ("12.0818", "15.6756", "18.9356")}
    for key, (cc, fns, ms, const) in cases.items():
        assert strictly_increasing(cc.cap_vs_level), key
        assert cc.diagnostics["failures"] == ()
        for x, c in zip(cc.grid.tolist(), cc.cap_vs_level.tolist()):
            o = ocap(fns[x], ms[x])
            assert_close(c, o, atol=1e-8, label=f"{key} {x}")
            assert_close(o, const[x], rtol=1e-12, label=f"oracle {key} {x}")
        assert tuple(f"{100.0 * c:.4f}" for c in cc.cap_vs_level) == four_dp[key]
    # the rate treatment is stated, and the two treatments differ (11.0913% vs 11.2732% at 2%)
    assert cases["rate_reanchored"][0].reanchor_forward is True
    assert cases["rate_frozen"][0].reanchor_forward is False
    assert_close(cases["rate_frozen"][0].diagnostics["forwards"], (O.MOCK_F0,) * 3, rtol=1e-15)
    assert_close(cases["rate_reanchored"][0].diagnostics["forwards"],
                 [F_re[x] for x in (0.02, 0.042, 0.06)], rtol=1e-14)
    # floor counter-example (DO-16): NOT monotone
    grid = (0.085, 0.09, 0.095, 0.10)
    cc = curve("atm", grid)
    caps = cc.cap_vs_level
    assert not strictly_increasing(caps)
    assert caps[1] > caps[2]                                   # 11.7830% > 11.3064%
    for x, c in zip(grid, caps.tolist()):
        assert_close(c, ocap(skew_fn(atm=x)), atol=1e-8, label=f"floor {x}")
        assert_close(c, O.CAP_GRIDS["floor_counter_example"][x], atol=1e-8)
    assert tuple(f"{100.0 * c:.4f}" for c in caps) == ("11.6923", "11.7830", "11.3064", "11.4898")
    # atm <= 0.08: every priced strike is floored, so the cap is constant (11.5965%)
    low = curve("atm", (0.05, 0.07, 0.08)).cap_vs_level
    assert_close(low, ocap(skew_fn(atm=0.05)), atol=1e-8)
    assert_close(low, low[0], rtol=1e-13)
    assert f"{100.0 * low[0]:.4f}" == "11.5965"


@pytest.mark.replication
def test_cap_curve_slope_regression():
    """Regression only (sign not asserted a priori; SPEC §4 F7): slope 0 / 0.25 / 0.55 / 1 gives
    16.2182 / 15.9449 / 15.6756 / 15.3695% (R-exact vs the oracle). Slope 1 carries the genuine
    deep put 1.4794e-6 (sigma(K_d) 0.901659) and passes the S5 guard only through the exact bs_iv
    reference (ERRATA DO-26)."""
    grid = (0.0, 0.25, 0.55, 1.0)
    cc = curve("slope", grid)
    for x, c in zip(grid, cc.cap_vs_level.tolist()):
        o = ocap(skew_fn(slope=x))
        assert_close(c, o, atol=1e-8, label=f"slope {x}")
        assert_close(o, O.CAP_GRIDS["slope"][x], rtol=1e-12)
    assert tuple(f"{100.0 * c:.4f}" for c in cc.cap_vs_level) == ("16.2182", "15.9449",
                                                                   "15.6756", "15.3695")
    assert all(cc.diagnostics["deep_leg_ok"])
    dp = dict(zip(grid, cc.diagnostics["deep_put_value"]))
    assert_close(dp[1.0], O.DEEP_PUT["skew_slope_1"], atol=1e-10)
    assert dp[1.0] > SC.DEEP_LEG_ATOL                          # the old FI guard would refuse
    assert_close(cc.diagnostics["deep_leg_residual"], 0.0, atol=1e-12)


@pytest.mark.replication
def test_cap_curve_f7_endpoints():
    """F7 endpoints (R-exact): atm 0.10 gives 11.4898%, 0.25 gives 25.1509% (deep put 9.2333e-7,
    which was within 8% of the old forward-intrinsic guard)."""
    cc = curve("atm", (0.10, 0.25))
    for x, c in zip((0.10, 0.25), cc.cap_vs_level.tolist()):
        assert_close(c, ocap(skew_fn(atm=x)), atol=1e-8)
        assert_close(c, O.CAP_GRIDS["f7_atm_endpoints"][x], atol=1e-8)
    assert tuple(f"{100.0 * c:.4f}" for c in cc.cap_vs_level) == ("11.4898", "25.1509")
    assert_close(cc.diagnostics["deep_put_value"][1], O.DEEP_PUT["skew_atm_0.25"], atol=1e-10)


def test_cap_direction_follows_the_implicit_function_sign():
    """The docstring's direction rule (corrected DO-16 form; ERRATA DO-13, DO-16, DO-27):
    sign(dK/datm) = sign(vega_C(K_c) dsigma_c/datm - vega_P(K_a) dsigma_a/datm
    + vega_P(K_b) dsigma_b/datm), dsigma/datm = sigma/atm above the floor and 0 on it. It
    matches the re-solve direction at atm 0.0925 (the floor binds at the cap strike: the cap
    FALLS) and at 0.16 (it rises). The DO-16 text's form vega_C - [vega_P(K_a) sigma_a -
    vega_P(K_b) sigma_b]/atm is positive at 0.0925, the wrong sign (ERRATA DO-27)."""
    h = 1e-4

    def leg(K, cp, atm):
        """(oracle vega, sigma, dsigma/datm) of one leg under the mock skew at ``atm``."""
        raw = atm - SK["slope"] * math.log(K / O.MOCK_F0) * atm
        s = max(raw, SK["floor"])
        return (O.bs_greeks(S0, K, T, R, Q, s, cp)["vega"], s,
                raw / atm if raw > SK["floor"] else 0.0)

    for x, expect in ((0.0925, -1.0), (0.16, +1.0)):
        cc = curve("atm", (x - h, x + h))
        fd = (cc.plug[1] - cc.plug[0]) / (2 * h)               # re-solve direction dK/datm
        o = O.oracle_solve_plug(skew_fn(atm=x), S0, M)
        vC, _, dC = leg(o["plug"], 1, x)
        vA, sA, dA = leg(o["K_a"], -1, x)
        vB, sB, dB = leg(o["K_b"], -1, x)
        exact = vC * dC - vA * dA + vB * dB
        do16_text = vC - (vA * sA - vB * sB) / x
        assert math.copysign(1.0, fd) == expect
        assert math.copysign(1.0, exact) == expect
        if x == 0.0925:
            assert_close(dC, 0.0, atol=1e-300)                  # the floor binds at the cap
            assert do16_text > 0.0                              # DO-16 text: wrong sign here


def test_cap_curve_arguments():
    terms, marks = P4.ticket_a_mock(), mock_marks()
    with pytest.raises(ValueError, match="reanchor_forward"):
        SE.cap_curve(terms, marks, over="rate", grid=(0.03,), **MKT)
    with pytest.raises(ValueError, match="reanchor_forward"):
        SE.cap_curve(terms, marks, over="rate", grid=(0.03,), reanchor_forward="yes", **MKT)
    with pytest.raises(ValueError, match="reanchor_forward"):
        SE.cap_curve(terms, marks, over="atm", grid=(0.16,), reanchor_forward=True, **MKT)
    with pytest.raises(ValueError, match="slope"):
        SE.cap_curve(terms, FlatVol(0.16), over="slope", grid=(0.5,), **MKT)
    with pytest.raises(ValueError, match="over"):
        SE.cap_curve(terms, marks, over="vol", grid=(0.16,), **MKT)
    with pytest.raises(ValueError, match="grid"):
        SE.cap_curve(terms, marks, over="atm", grid=(), **MKT)
    with pytest.raises(ValueError, match="grid"):
        SE.cap_curve(terms, marks, over="atm", grid=(0.16, math.nan), **MKT)
    with pytest.raises(ValueError, match="grid"):
        SE.cap_curve(terms, marks, over="atm", grid=[[0.16]], **MKT)
    with pytest.raises(ValueError, match="grid"):
        SE.cap_curve(terms, marks, over="atm", grid=(True, False), **MKT)
    with pytest.raises(ValueError, match="terms"):
        SE.cap_curve(P4.ticket_b(), marks, over="atm", grid=(0.16,), **MKT)
    with pytest.raises(ValueError, match="marks"):
        SE.cap_curve(terms, "skew", over="atm", grid=(0.16,), **MKT)
    nodes = PerLegMarks(strikes=(0.005 * S0, S0, 4.0 * S0), vols=(0.5, 0.16, 0.12),
                        extrapolation="flat")
    with pytest.raises(ValueError, match="atm"):
        SE.cap_curve(terms, nodes, over="atm", grid=(0.16,), **MKT)
    with pytest.raises(ValueError, match="re-anchor"):
        SE.cap_curve(terms, nodes, over="rate", grid=(0.03,), reanchor_forward=True, **MKT)
    # a value the marks refuse is a validation error before any solve (atm must be > 0)
    with pytest.raises(ValueError, match="atm"):
        SE.cap_curve(terms, marks, over="atm", grid=(0.16, -0.1), **MKT)
    with pytest.raises(ValueError, match="multiplier"):
        SE.cap_curve(terms, marks, over="multiplier", grid=(0.98, 0.0), **MKT)
    # a scalar grid is one point
    one = SE.cap_curve(terms, marks, over="atm", grid=0.16, **MKT)
    assert one.grid.shape == (1,) and f"{100.0 * one.cap_vs_level[0]:.4f}" == "15.6756"


def test_cap_curve_flat_marks_rate_records_na():
    """FlatVol with over="rate": reanchor_forward is still required (uniform API), has no effect
    and is recorded as "n/a (flat)"; the caps equal the oracle at each r."""
    a = curve("rate", (0.03, 0.05), marks=FlatVol(0.16), reanchor_forward=True)
    b = curve("rate", (0.03, 0.05), marks=FlatVol(0.16), reanchor_forward=False)
    assert a.diagnostics["reanchor_forward"] == "n/a (flat)"
    assert b.diagnostics["reanchor_forward"] == "n/a (flat)"
    assert a.reanchor_forward is True and b.reanchor_forward is False
    assert_close(a.cap_vs_level, b.cap_vs_level, rtol=1e-15)
    for x, c in zip((0.03, 0.05), a.cap_vs_level.tolist()):
        o = ocap(lambda K, cp, x=x: O.bs(S0, K, T, x, Q, 0.16, cp))
        assert_close(c, o, atol=1e-8)
    with pytest.raises(ValueError, match="reanchor_forward"):
        curve("rate", (0.03,), marks=FlatVol(0.16))
    # FlatVol over atm is BS flat at sigma = x
    f = curve("atm", (0.16,), marks=FlatVol(0.16))
    assert_close(f.cap_vs_level[0], O.T1["bs_flat"]["cap"], atol=1e-8)
    assert f.diagnostics["reanchor_forward"] is None


def test_cap_curve_failures_are_nan_with_diagnostics():
    """Per-point typed failures give NaN plus diagnostics["failures"] = (x, type, case or at_K,
    message): multiplier 1.02 has c* <= 0 (PlugExistenceError case "a"; m >= 1.00873426); slope
    -3 admits call-spread arbitrage (MarksArbitrageError, max increase +1.0355e-2)."""
    cc = curve("multiplier", (0.9889, 1.02))
    assert math.isfinite(cc.cap_vs_level[0]) and math.isnan(cc.cap_vs_level[1])
    assert math.isnan(cc.plug[1]) and math.isnan(cc.cap_vs_reference[1])
    assert_close(cc.cap_vs_level[0], O.T1["bs_skew"]["cap"], atol=1e-8)
    (x, kind, case, msg), = cc.diagnostics["failures"]
    assert_close(x, 1.02, rtol=1e-15)
    assert kind == "PlugExistenceError" and case == "a" and isinstance(msg, str) and msg
    assert cc.diagnostics["n_failures"] == 1
    assert cc.diagnostics["failed"] == (False, True)
    sl = curve("slope", (0.55, -3.0))
    assert math.isfinite(sl.cap_vs_level[0]) and math.isnan(sl.cap_vs_level[1])
    (x, kind, at_K, msg), = sl.diagnostics["failures"]
    assert_close(x, -3.0, rtol=1e-15)
    assert kind == "MarksArbitrageError"
    assert K_LO <= at_K <= 3.0 * S0
    assert math.isnan(sl.diagnostics["required_credit"][1])


def test_cap_curve_clock_mismatch_raises_not_nan():
    with pytest.raises(SC.ClockError) as ei:
        SE.cap_curve(P4.ticket_a_mock(), mock_marks(), over="atm", grid=(0.12, 0.16),
                     spot=S0, r=R, q=Q, T=0.9)
    assert ei.value.kind == "mismatch"


def test_cap_curve_other_errors_propagate(monkeypatch):
    """Only PlugExistenceError and MarksArbitrageError become NaN. A DeepLegError cannot occur
    for BS marks (exact reference, S5), so if it does it is a bug and must surface; a ClockError
    and a plain StructureError propagate too."""
    calls = []

    def fake(exc):
        def solve(terms, pricer, **kw):
            calls.append(pricer.name)
            if len(calls) == 2:
                raise exc
            return RL.solve_plug(terms, pricer, **kw)
        return solve

    check = {"strike": K_D, "price": 1.0, "reference": "bs_closed_form",
             "reference_price": 2.0, "residual": -1.0, "tol": 1e-6}
    for exc in (SC.DeepLegError(kind="vs_reference", check=check, pricer="x"),
                SC.ClockError(kind="mismatch", clock="term_years", values={"pricer_T": 2.0}),
                SC.StructureError("pricer returned NaN at K=900")):
        calls.clear()
        monkeypatch.setattr(SE, "solve_plug", fake(exc))
        with pytest.raises(type(exc)):
            curve("atm", (0.12, 0.16, 0.20))
        assert len(calls) == 2


def test_cap_curve_result_type():
    cc = curve("atm", (0.12, 0.16))
    assert isinstance(cc, SE.CapCurve)
    assert cc.over == "atm" and cc.measure == "Q" and cc.reanchor_forward is None
    for name in ("grid", "plug", "cap_vs_level", "cap_vs_reference"):
        a = getattr(cc, name)
        assert isinstance(a, np.ndarray) and a.shape == (2,) and a.dtype == np.float64
        assert not a.flags.writeable
        assert name in cc.units
    assert "atm" in cc.units["grid"]
    assert_close(cc.cap_vs_reference, cc.plug / S0 - 1.0, rtol=1e-14)
    assert_close(cc.cap_vs_level, cc.plug / S0 - 1.0, rtol=1e-14)
    assert cc.__dataclass_params__.frozen and not cc.__dataclass_params__.eq
    dg = cc.diagnostics
    assert dg["n_failures"] == 0 and dg["measure"] == "Q" and dg["vol_basis"] == "bs_iv"
    for key in ("required_credit", "fixed_cost", "budget", "iterations", "deep_leg_ok",
                "deep_put_value", "forwards", "rates", "multipliers", "marks_names"):
        assert len(dg[key]) == 2, key
    with pytest.raises(TypeError):
        dg["n_failures"] = 3                                    # type: ignore[index]
    # a cap curve on Ticket-B terms reports both bases (D6: L 739.17, ref 734.53)
    tb_terms = P4.ticket_b_terms()
    p = P4.ticket_b_d6_pricer(734.53)
    tb = SE.cap_curve(tb_terms, p.marks, over="atm", grid=(0.16,), spot=p.spot, r=p.r, q=p.q,
                      T=p.T)
    key = (734.53, "m*ref")
    assert_close(tb.cap_vs_level[0], O.D6[key]["cap_vs_level"], atol=1e-8)
    assert_close(tb.cap_vs_reference[0], O.D6[key]["cap_vs_reference"], atol=1e-8)


def test_docstring_cites_the_do27_sign_correction():
    """Review R4-02 (AGENTS: never silently correct a spec): the corrected direction formula is
    recorded as ERRATA DO-27 (refining DO-16) and cited by id in the module's Sources line and
    in the direction text the curves carry; the "proposed erratum" placeholder is gone."""
    import pathlib

    doc = SE.__doc__
    sources = doc[doc.index("Sources:"):doc.index("Limitations")]
    assert "DO-16" in sources and "DO-27" in sources
    assert "proposed erratum" not in doc
    assert "DO-27" in SE._DIRECTION
    errata = pathlib.Path(SE.__file__).resolve().parents[3] / "specs" / "ERRATA.md"
    if errata.is_file():                               # source checkout (not an installed copy)
        text = errata.read_text(encoding="utf-8")
        assert "**DO-27** · ADDITIONAL (M)" in text and "refines DO-16" in text
