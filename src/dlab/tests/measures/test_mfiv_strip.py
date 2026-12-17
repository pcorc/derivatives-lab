"""MFIV strip core (contract §3.2, §3.4; gate G2).

Goldens: ``dlab.tests._p5_oracle`` (own BSM on ndtr, own CBOE strip) and exact arithmetic; the one
Measured value is the pre-Phase-5 legacy float pinned from the unmodified code (regression pin).
The regression test for the K0 fallback (ERRATA HP-09 clarification, contract G19) comes first.
"""
import inspect
import math

import numpy as np
import pytest

from dlab import measures
from dlab.models import black_scholes as bs
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

S, T, R, Q, SIG = (O.G11[k] for k in ("S", "T", "r", "q", "sigma"))
F_G11 = O.GOLDENS["G11"].values["F"]
DF_G11 = math.exp(-R * T)
G12 = O.GOLDENS["G12"].values

#: Measured regression pin (contract §3.4): the pre-P5 ``model_free_implied_variance`` on
#: arange(20, 400, .5) with ``dlab.models.black_scholes`` calls, captured by B2 from the unmodified
#: code before the Phase 5 edit (git diff of measures.py empty at capture time).
LEGACY_PIN_20_400_05 = 0.04000809058926204


def _bs_prices(K, *, S_=S, T_=T, r=R, q=Q, sig=SIG):
    K = np.asarray(K, float)
    return O.bs(S_, K, T_, r, sig, q, "call"), O.bs(S_, K, T_, r, sig, q, "put")


def _legacy_calls(K):
    """The legacy test's call array (tests/test_measures.py::_call_strip)."""
    return np.asarray(bs.price(S, K, T, R, SIG, Q, right="call").price)


# --------------------------------------------------------------------------- regression first
def test_regression_k0_fallback_non_bracketing_grid_raises():
    """Regression (ERRATA HP-09 clarification; contract V5, G19 Measured defect): on
    K = arange(110, 300, 1) no strike is <= F = 101.51, and the pre-Phase-5
    ``model_free_implied_variance`` silently used K0 = K[0] = 110 and returned -0.003215 labelled
    "Q". Phase 5 raises ValueError naming the forward F."""
    K = np.arange(110.0, 300.0, 1.0)
    C = O.bs(S, K, T, R, SIG, Q, "call")
    assert O.legacy_k0_fallback_strip(K, C, O.bs(S, K, T, R, SIG, Q, "put"), F_G11, T, R) < 0.0
    with pytest.raises(ValueError, match=r"forward F"):
        measures.model_free_implied_variance(K, C, S, T, R, Q)


def test_non_bracketing_grids_raise_in_both_entry_points():
    """K[0] <= F <= K[-1] is required (contract §3.2); a grid entirely below F raises too."""
    for K in (np.arange(110.0, 300.0, 1.0), np.arange(20.0, 100.0, 1.0)):
        C, P = _bs_prices(K)
        with pytest.raises(ValueError, match=r"forward F=.*not bracketed"):
            measures.mfiv_from_prices(K, C, P, T=T, F=F_G11, DF=DF_G11)
        with pytest.raises(ValueError, match=r"forward F"):
            measures.model_free_implied_variance(K, C, S, T, R, Q, P)


def test_forward_on_a_grid_edge_is_bracketed():
    """F equal to K[0] or K[-1] is bracketed (inclusive); K0 = F then."""
    K = np.arange(90.0, 131.0, 5.0)
    C, P = _bs_prices(K)
    for F in (90.0, 130.0):
        res = measures.mfiv_from_prices(K, C, P, T=T, F=F, DF=DF_G11)
        assert_close(res.K0, F, rtol=1e-15)
        assert_close(res.strip_variance, O.strip(K, C, P, F, T, R)[0], rtol=1e-13)


# --------------------------------------------------------------------------- legacy behaviour
def test_legacy_default_unchanged_against_pin():
    """Legacy default numerics unchanged (contract §3.4, V5): rtol 1e-14 vs the pinned pre-P5
    float (contract row 1e-15; reported deviation, the pin depends on the CPU); the oracle strip
    fed the same call array (the legacy parity puts and forward, same numpy exponentials) rtol
    1e-15, which is the arithmetic-unchanged check on any CPU; the oracle strip on its own BS
    prices rtol 1e-13; the legacy test's 5e-5 bound."""
    K = np.arange(20.0, 400.0, 0.5)
    C = _legacy_calls(K)
    out = measures.model_free_implied_variance(K, C, S, T, R, Q)
    assert type(out["implied_variance"]) is float
    # parity puts cancel terms ~ S (1 ulp 1.4e-14 each), so the pin moves with the CPU's exp / log loops (1.6e-15 seen)
    assert_close(out["implied_variance"], LEGACY_PIN_20_400_05, rtol=1e-14, label="pin")
    # np.exp as in the legacy code: math.exp can differ by 1 ulp, which the put weights turn into 7.8e-14 relative
    df_q, df_r = np.exp(-Q * T), np.exp(-R * T)
    F = S * df_q / df_r
    P = C - S * df_q + K * df_r
    assert_close(O.strip(K, C, P, F, T, DF=df_r)[0], out["implied_variance"], rtol=1e-15, label="oracle same array")
    assert_close(O.bs_strip(K, S, T, R, Q, SIG)[0], out["implied_variance"], rtol=1e-13, label="oracle own BS")
    assert abs(out["implied_variance"] - SIG**2) < 5e-5


def test_legacy_keys_label_and_note():
    """The legacy dict keeps every key (plus ``result``); the label is now "Q-model-free"
    (conventions §4) and the note no longer claims the strip only biases low (ERRATA VS-14)."""
    K = np.arange(20.0, 400.0, 0.5)
    out = measures.model_free_implied_variance(K, _legacy_calls(K), S, T, R, Q)
    for key in ("implied_variance", "implied_vol", "measure", "forward", "K0", "coverage_lo",
                "coverage_hi", "n_strikes", "note", "result"):
        assert key in out
    assert out["measure"] == "Q-model-free"
    assert isinstance(out["result"], measures.MFIVResult)
    assert out["result"].forward_source == "S_exp_carry"
    assert_close(out["K0"], 101.5, rtol=1e-15)
    assert out["n_strikes"] == K.size
    for key in ("implied_variance", "implied_vol", "forward", "K0", "coverage_lo", "coverage_hi"):
        assert type(out[key]) is float, key
    assert type(out["n_strikes"]) is int
    assert_close(out["forward"], F_G11, rtol=1e-14)
    assert_close(out["coverage_lo"], 20.0 / F_G11, rtol=1e-14)
    assert_close(out["coverage_hi"], 399.5 / F_G11, rtol=1e-14)
    assert_close(out["implied_vol"], math.sqrt(out["implied_variance"]), rtol=1e-15)
    note = out["note"].lower()
    assert "high" in note and "low" in note and "vs-14" in note
    doc = measures.model_free_implied_variance.__doc__.lower()
    assert "biases it low" not in doc and "vs-14" in doc


def test_legacy_positional_signature_unchanged():
    """Positional head unchanged; new arguments are keyword-only (contract §3.1, §12.4)."""
    params = list(inspect.signature(measures.model_free_implied_variance).parameters.values())
    assert [p.name for p in params] == ["K", "call_prices", "S", "T", "r", "q", "put_prices", "F", "DF",
                                        "wing_extrapolation"]
    assert all(p.kind is p.POSITIONAL_OR_KEYWORD for p in params[:7])
    assert all(p.kind is p.KEYWORD_ONLY for p in params[7:])
    assert type(params[5].default) is float
    assert_close(params[5].default, 0.0, atol=1e-300)
    assert params[6].default is None
    assert params[9].default == "none"


def test_legacy_forward_passed_equals_default():
    """F passed = S e^{(r - q)T} gives the default result (contract §3.4).

    Tolerance rtol 5e-13, not the contract row's 1e-14 (reported deviation): the passed forward
    S e^{(r-q)T} = 101.51130646157189 is 1 ulp from the legacy S e^{-qT}/e^{-rT} =
    101.5113064615719, and with puts synthesized by parity (P = C - DF (F - K)) that 1.4e-14 shift
    moves every put by DF dF, weighted by (2/T) dK/K^2 over the whole put wing:
    (2/T) dF sum dK/K^2 ~ 4 * 1.4e-14 * 0.04 = 2.2e-15, i.e. 4.5e-14 relative (measured on numpy
    2.5.5 and 1.26.4; the oracle strip on the same arrays gives the same 4.527e-14). It is the
    1/K^2 conditioning of parity puts (ERRATA VS-10 in miniature), not an implementation error.
    Even with the legacy forward passed, the two put formulas (C - S e^{-qT} + K e^{-rT} vs
    C - DF (F - K)) differ by a constant ~1 ulp of S e^{-qT} through the same weights (1.2e-14
    measured). Each further ulp between np.exp and math.exp (CPU dependent) adds ~5e-14: up to
    1.5e-13 measured under 1-ulp noise on the numpy functions."""
    K = np.arange(20.0, 400.0, 0.5)
    C = _legacy_calls(K)
    base = measures.model_free_implied_variance(K, C, S, T, R, Q)
    out = measures.model_free_implied_variance(K, C, S, T, R, Q, F=S * math.exp((R - Q) * T))
    assert_close(out["implied_variance"], base["implied_variance"], rtol=5e-13)
    assert out["result"].forward_source == "supplied"
    out2 = measures.model_free_implied_variance(K, C, S, T, R, Q, F=F_G11, DF=math.exp(-R * T))
    assert_close(out2["implied_variance"], base["implied_variance"], rtol=5e-13)
    F_leg = S * math.exp(-Q * T) / math.exp(-R * T)
    out3 = measures.model_free_implied_variance(K, C, S, T, R, Q, F=F_leg)
    assert_close(out3["implied_variance"], base["implied_variance"], rtol=5e-13)
    # the default route is the legacy arithmetic itself: F computed and puts synthesized exactly as
    # before, so the same-array strip agrees at rtol 1e-15 (test_legacy_default_unchanged_against_pin)


def test_wiring_legacy_delegates_to_mfiv_from_prices():
    """Wiring: the legacy function's ``result`` equals ``mfiv_from_prices`` on the same F, DF and
    parity puts (one implementation, V5)."""
    K = np.arange(50.0, 200.0, 2.5)
    C = _legacy_calls(K)
    out = measures.model_free_implied_variance(K, C, S, T, R, Q, F=F_G11, DF=DF_G11)
    ref = measures.mfiv_from_prices(K, C, T=T, F=F_G11, DF=DF_G11)
    for name in ("implied_variance", "strip_variance", "truncation_estimate", "discretization_estimate",
                 "atm_correction"):
        assert_close(getattr(out["result"], name), getattr(ref, name), rtol=1e-15, label=name)
    assert_close(out["result"].contributions, ref.contributions, rtol=1e-15)
    assert "puts_from_parity" in ref.diagnostics["flags"]


# --------------------------------------------------------------------------- strip goldens
@pytest.mark.replication
@pytest.mark.parametrize("grid", [(20.0, 400.0, 0.5), (50.0, 200.0, 5.0), (85.0, 116.0, 1.0),
                                  (85.0, 116.0, 0.5), (1.0, 1000.0, 0.1)])
def test_strip_goldens_g12(grid):
    """Replication (exact; ERRATA VS-03): CBOE strip on G11 BS prices vs the oracle (G12)."""
    K = np.arange(*grid)
    C, P = _bs_prices(K)
    res = measures.mfiv_from_prices(K, C, P, T=T, F=F_G11, DF=DF_G11)
    assert_close(res.strip_variance, G12[grid], rtol=1e-10, label=str(grid))
    assert_close(res.implied_variance, res.strip_variance, rtol=1e-15)
    v, K0, contrib, atm = O.strip(K, C, P, F_G11, T, R)
    assert_close(res.strip_variance, v, rtol=1e-12)
    assert_close(res.K0, K0, rtol=1e-15)
    assert_close(res.contributions, contrib, rtol=1e-12)
    assert_close(res.atm_correction, atm, rtol=1e-12)


@pytest.mark.replication
def test_strip_golden_g12_zero_rates():
    """Replication (exact): arange(85, 116, 1) with r = q = 0 gives 0.03525065 (G12)."""
    K = np.arange(85.0, 116.0, 1.0)
    C, P = _bs_prices(K, r=0.0, q=0.0)
    res = measures.mfiv_from_prices(K, C, P, T=T, F=S, DF=1.0)
    assert_close(res.strip_variance, G12["85_116_1_r0q0"], rtol=1e-10)


def test_label_and_types():
    """implied_variance is a Python float labelled "Q-model-free"; MFIVResult mixes labels
    (truncation_estimate is "Q-model:bs_flat_edge") so it has ``measures`` and no ``measure``."""
    K = np.arange(50.0, 200.0, 5.0)
    C, P = _bs_prices(K)
    res = measures.mfiv_from_prices(K, C, P, T=T, F=F_G11, DF=DF_G11)
    for name in ("implied_variance", "implied_vol", "strip_variance", "T", "F", "DF", "K0",
                 "atm_correction", "put_wing_total", "call_wing_total", "k0_contribution",
                 "edge_share_lo", "edge_share_hi", "truncation_estimate", "discretization_estimate",
                 "coverage_lo", "coverage_hi"):
        assert type(getattr(res, name)) is float, name
    assert type(res.n_strikes) is int
    assert res.measures["implied_variance"] == ("Q-model-free",)
    assert res.measures["implied_vol"] == ("Q-model-free",)
    assert res.measures["strip_variance"] == ("Q-model-free",)
    assert res.measures["truncation_estimate"] == ("Q-model:bs_flat_edge",)
    assert res.measures["discretization_estimate"] == ("Q-model-free",)
    assert not hasattr(res, "measure")
    assert res.forward_source == "supplied" and res.wing_extrapolation == "none"


def test_units_and_measures_keys_name_fields():
    """Every numeric field has a units entry; ``measures`` keys name fields (§0.5)."""
    import dataclasses

    K = np.arange(50.0, 200.0, 5.0)
    C, P = _bs_prices(K)
    res = measures.mfiv_from_prices(K, C, P, T=T, F=F_G11, DF=DF_G11)
    names = {f.name for f in dataclasses.fields(res)}
    for f in dataclasses.fields(res):
        if f.name in ("measures", "units", "diagnostics"):
            continue
        assert f.name in res.units, f.name
    assert set(res.measures) <= names
    assert "otm_price" not in res.measures and "strikes" not in res.measures


def test_result_is_read_only():
    K = np.arange(50.0, 200.0, 5.0)
    C, P = _bs_prices(K)
    res = measures.mfiv_from_prices(K, C, P, T=T, F=F_G11, DF=DF_G11)
    for name in ("strikes", "otm_price", "otm_right", "dK", "contributions"):
        assert not getattr(res, name).flags.writeable, name
    with pytest.raises(TypeError):
        res.units["T"] = "x"
    with pytest.raises(TypeError):
        res.measures["T"] = ("Q",)
    with pytest.raises(TypeError):
        res.diagnostics["x"] = 1
    with pytest.raises(dataclasses_frozen_error()):
        res.implied_variance = 0.0


def dataclasses_frozen_error():
    import dataclasses

    return dataclasses.FrozenInstanceError


def test_contributions_identity_and_wing_totals():
    """Sum c - atm_correction = strip_variance (rtol 1e-14); wing totals partition sum c; OTM
    selection and spacing as the CBOE rule (ERRATA VS-03, VS-16)."""
    K = np.arange(50.0, 200.0, 2.5)
    C, P = _bs_prices(K)
    res = measures.mfiv_from_prices(K, C, P, T=T, F=F_G11, DF=DF_G11)
    c = res.contributions
    assert_close(c.sum() - res.atm_correction, res.strip_variance, rtol=1e-14)
    assert_close(res.put_wing_total + res.call_wing_total + res.k0_contribution, c.sum(), rtol=1e-14)
    below, above = res.strikes < res.K0, res.strikes > res.K0
    assert_close(res.put_wing_total, c[below].sum(), rtol=1e-14)
    assert_close(res.call_wing_total, c[above].sum(), rtol=1e-14)
    assert_close(res.edge_share_lo, c[0] / c.sum(), rtol=1e-14)
    assert_close(res.edge_share_hi, c[-1] / c.sum(), rtol=1e-14)
    assert_close(res.K0, 100.0, rtol=1e-15)
    assert list(res.otm_right[below]) == ["put"] * int(below.sum())
    assert list(res.otm_right[above]) == ["call"] * int(above.sum())
    i0 = int(np.flatnonzero(K == 100.0)[0])
    assert res.otm_right[i0] == "avg"
    assert_close(res.otm_price[i0], 0.5 * (C[i0] + P[i0]), rtol=1e-15)
    assert_close(res.dK[0], 2.5, rtol=1e-15)
    assert_close(res.dK[-1], 2.5, rtol=1e-15)
    assert_close(res.atm_correction, (F_G11 / 100.0 - 1.0) ** 2 / T, rtol=1e-14)
    assert_close(res.coverage_lo, 50.0 / F_G11, rtol=1e-15)
    parts = O.strip_parts(K, C, P, F_G11, T, DF=DF_G11)
    assert_close(c, parts["contributions"], rtol=1e-13)
    assert_close(res.dK, parts["dK"], rtol=1e-15)


@pytest.mark.replication
def test_monotonicity_at_fixed_forward_g18():
    """Replication (exact; ERRATA VS-18): raising one OTM put by 0.01 at fixed F raises sigma^2 by
    (2/T) e^{rT} dK/K^2 * 0.01 = 1.602055e-5 (G18)."""
    K = np.arange(50.0, 200.0, 2.5)
    C, P = _bs_prices(K)
    base = measures.mfiv_from_prices(K, C, P, T=T, F=F_G11, DF=DF_G11)
    P2 = P.copy()
    P2[np.flatnonzero(K == 80.0)[0]] += 0.01
    bumped = measures.mfiv_from_prices(K, C, P2, T=T, F=F_G11, DF=DF_G11)
    exact = (2.0 / T) * math.exp(R * T) * 2.5 / 80.0**2 * 0.01
    assert_close(bumped.implied_variance - base.implied_variance,
                 O.GOLDENS["G18"].values["delta_sigma2"], rtol=1e-9)
    assert_close(bumped.implied_variance - base.implied_variance, exact, rtol=1e-9)


def test_puts_from_parity_flag_and_values():
    """put_prices None -> P = C - DF (F - K) with flag puts_from_parity (contract §3.1; the VS-10
    hazard is documented in the docstring)."""
    K = np.arange(50.0, 200.0, 5.0)
    C, _ = _bs_prices(K)
    res = measures.mfiv_from_prices(K, C, T=T, F=F_G11, DF=DF_G11)
    assert "puts_from_parity" in res.diagnostics["flags"]
    ref = measures.mfiv_from_prices(K, C, C - DF_G11 * (F_G11 - K), T=T, F=F_G11, DF=DF_G11)
    assert_close(res.strip_variance, ref.strip_variance, rtol=1e-15)
    assert "puts_from_parity" not in ref.diagnostics["flags"]
    assert "vs-10" in measures.mfiv_from_prices.__doc__.lower()


def test_nan_price_gives_nan_with_status():
    """A NaN selected price gives NaN with status nan_in_strip, no raise (contract §3.2)."""
    K = np.arange(50.0, 200.0, 5.0)
    C, P = _bs_prices(K)
    P[3] = np.nan
    res = measures.mfiv_from_prices(K, C, P, T=T, F=F_G11, DF=DF_G11)
    assert math.isnan(res.strip_variance) and math.isnan(res.implied_variance)
    assert math.isnan(res.implied_vol)
    assert res.diagnostics["status"] == "nan_in_strip"
    assert "nan" in res.diagnostics["nan_reason"].lower()
    # an unselected NaN (the ITM call below K0) does not touch the strip
    C2, P2 = _bs_prices(K)
    C2[3] = np.nan
    ok = measures.mfiv_from_prices(K, C2, P2, T=T, F=F_G11, DF=DF_G11)
    assert math.isfinite(ok.strip_variance) and ok.diagnostics["status"] == "ok"


def test_negative_round_off_price_is_used_and_flagged():
    """A finite negative price (round-off of a numerical engine: heston.price gives -3.2e-13 for
    a deep OTM call) is used as given, never refused or silently zeroed: flag
    negative_otm_price with its count when the strip selects it; an unselected negative ITM leg
    is not flagged. The strip equals the oracle strip on the same arrays."""
    K = np.arange(50.0, 200.0, 5.0)
    C, P = _bs_prices(K)
    C[-3] = -3.2e-13
    res = measures.mfiv_from_prices(K, C, P, T=T, F=F_G11, DF=DF_G11)
    assert "negative_otm_price" in res.diagnostics["flags"]
    assert res.diagnostics["n_negative_otm_price"] == 1
    assert_close(res.diagnostics["min_negative_otm_price"], -3.2e-13, rtol=1e-15)
    assert_close(res.strip_variance, O.strip(K, C, P, F_G11, T, R)[0], rtol=1e-13)
    C2, P2 = _bs_prices(K)
    C2[0] = -1e-13                               # ITM call below K0: not selected
    ok = measures.mfiv_from_prices(K, C2, P2, T=T, F=F_G11, DF=DF_G11)
    assert "negative_otm_price" not in ok.diagnostics["flags"]
    assert ok.diagnostics["n_negative_otm_price"] == 0


@pytest.mark.parametrize("kwargs, match", [
    (dict(K=[100.0, 101.0, 102.0, 103.0]), "strike K"),
    (dict(K=[90.0, 95.0, 100.0, 100.0, 105.0, 110.0]), "strike K"),
    (dict(K=[90.0, 95.0, 100.0, 110.0, 105.0, 120.0]), "strike K"),
    (dict(K=[90.0, 95.0, np.nan, 105.0, 110.0, 120.0]), "strike K"),
    (dict(K=[90.0, 95.0, np.inf, 105.0, 110.0, 120.0]), "strike K"),
    (dict(K=[-5.0, 95.0, 100.0, 105.0, 110.0, 120.0]), "strike K"),
    (dict(T=0.0), "T"), (dict(T=-1.0), "T"), (dict(T=np.inf), "T"), (dict(T=np.nan), "T"),
    (dict(F=0.0), "forward F"), (dict(F=np.inf), "forward F"), (dict(F=np.nan), "forward F"),
    (dict(DF=0.0), "discount factor DF"), (dict(DF=-0.5), "discount factor DF"),
    (dict(DF=np.inf), "discount factor DF"), (dict(DF=True), "discount factor DF"),
    (dict(wing_extrapolation="linear"), "wing_extrapolation"),
])
def test_input_policy(kwargs, match):
    K = np.asarray(kwargs.pop("K", [90.0, 95.0, 100.0, 105.0, 110.0, 120.0]), float)
    C = np.full(K.shape, 1.0)
    args = dict(T=T, F=100.0, DF=DF_G11)
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        measures.mfiv_from_prices(K, C, C, **args)


def test_price_input_policy():
    K = np.arange(90.0, 125.0, 5.0)
    C, P = _bs_prices(K)
    bad = C.copy()
    bad[2] = np.inf
    with pytest.raises(ValueError, match="call_prices"):
        measures.mfiv_from_prices(K, bad, P, T=T, F=F_G11, DF=DF_G11)
    with pytest.raises(ValueError, match="put_prices"):
        measures.mfiv_from_prices(K, C, bad, T=T, F=F_G11, DF=DF_G11)
    with pytest.raises(ValueError, match="call_prices"):
        measures.mfiv_from_prices(K, C[:-1], P, T=T, F=F_G11, DF=DF_G11)
    with pytest.raises(ValueError, match="put_prices"):
        measures.mfiv_from_prices(K, C, P[:-1], T=T, F=F_G11, DF=DF_G11)


def test_legacy_input_policy():
    K = np.arange(90.0, 125.0, 5.0)
    C, _ = _bs_prices(K)
    with pytest.raises(ValueError):
        measures.model_free_implied_variance(K[:4], C[:4], S, T, R, Q)
    with pytest.raises(ValueError):
        measures.model_free_implied_variance(K, C[:-1], S, T, R, Q)
    with pytest.raises(ValueError, match="T"):
        measures.model_free_implied_variance(K, C, S, 0.0, R, Q)
    with pytest.raises(ValueError, match="spot S"):
        measures.model_free_implied_variance(K, C, -1.0, T, R, Q)
    with pytest.raises(ValueError, match="rate r"):
        measures.model_free_implied_variance(K, C, S, T, np.inf, Q)
    with pytest.raises(ValueError, match="strike K"):
        measures.model_free_implied_variance(K[::-1], C, S, T, R, Q)
