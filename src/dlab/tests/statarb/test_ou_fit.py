"""``statarb.cointegration.ou_from_ar1`` and ``kendall_adjust`` (Phase 8 contract §6.1, §6.2 SA-G7, SA-G8, SA-G9;
ERRATA MC15, MS-39).

Goldens:
* SA-G7 (closed form, rtol 1e-13): the exact OU → AR(1) map ``_p8_oracle.statarb.ou_exact_ar1`` gives
  (a, b, Var ζ) for (κ, m, σ); the library's OU map (``_ou_map``, the one ``ou_from_ar1`` and
  ``rolling_s_score`` use) applied to them returns (κ, m, σ), σ_eq = σ/√(2κ) and the half-life.
* SA-G8 (``linregress`` oracle, rtol 1e-12): X2 = [0, .8, 1.3, 1.5, 1.2, 1.0, 1.1, .7, .9, 1.25, 1.4, 1.1]: a, b,
  κ (/yr), m, half-life; ddof 2 and 0: Var ζ, σ_eq, s_last.
* SA-G9: b ∉ (0, 1) (X1, b −0.6619): NaN OU fields + code, a, b, Var ζ kept, no warning under ``-W error``.

Sources: Phase 8 interface contract §0.3 SA5, §6.1, §6.2 SA-G7 … SA-G9; ERRATA MC15, MS-39; Kendall (1954).
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.statarb.cointegration import OU_CODES, OUFit, kendall_adjust, ou_from_ar1
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import statarb as O

G8 = O.GOLDENS["SA-G8"].values
OU_FIELDS = ("kappa_per_bar", "kappa", "m", "sigma_eq", "sigma", "half_life_bars", "half_life_years")


@pytest.mark.parametrize("ddof", [2, 0])
def test_sa_g8_hand_golden(ddof):
    X = np.array(O._X2)
    f = ou_from_ar1(X, ddof=ddof)
    ref = O.ou_from_ar1(X, ddof=ddof)
    assert isinstance(f, OUFit) and f.code == "ok" and f.n == 11 and f.ddof == ddof
    for k in ("a", "b", "var_zeta", "s_last") + OU_FIELDS:
        assert_close(getattr(f, k), ref[k], rtol=1e-12, label=f"{k} vs linregress oracle")
    for k in ("a", "b", "kappa", "m", "half_life_bars"):
        assert_close(getattr(f, k), G8[k], rtol=1e-12, label=f"stored {k}")
    for k in ("var_zeta", "sigma_eq", "s_last"):
        assert_close(getattr(f, k), G8[f"ddof{ddof}"][k], rtol=1e-12, label=f"stored {k} ddof {ddof}")
    assert_close(f.kappa, f.kappa_per_bar * 252, rtol=1e-15)
    assert_close(f.half_life_years, f.half_life_bars / 252, rtol=1e-15)
    assert_close(f.sigma, f.sigma_eq * math.sqrt(2 * f.kappa), rtol=1e-14)
    assert_close(f.dt, 1 / 252, rtol=1e-15)
    assert type(f.kappa) is float and f.measure == "P"


@pytest.mark.parametrize("case", O.GOLDENS["SA-G7"].setup["cases"])
def test_sa_g7_map_round_trip_on_exact_ar1_moments(case):
    """MC15: the OU map of the exact AR(1) coefficients of an OU process (oracle) returns (κ, m, σ)."""
    kappa, m, sigma = case
    e = O.ou_exact_ar1(kappa, m, sigma)
    v = O.GOLDENS["SA-G7"].values[case]
    assert_close((e["b"], e["sigma_eq"]), (v["b"], v["sigma_eq"]), rtol=1e-13, label="oracle stored")
    from dlab.statarb.cointegration import _ou_map
    ou = _ou_map(np.array([e["a"]]), np.array([e["b"]]), np.array([e["var_zeta"]]), 1 / 252)
    assert_close(ou["kappa"][0], kappa, rtol=1e-13, label="κ round trip")
    assert_close(ou["m"][0], m, rtol=1e-13, atol=1e-15, label="m round trip")
    assert_close(ou["sigma"][0], sigma, rtol=1e-13, label="σ round trip")
    assert_close(ou["sigma_eq"][0], v["sigma_eq"], rtol=1e-13, label="σ_eq = σ/√(2κ)")
    assert_close(ou["half_life_bars"][0], math.log(2) / (kappa / 252), rtol=1e-13)


def test_sa_g9_b_outside_unit_interval_gives_nan_without_warning():
    X1 = np.array(O._X1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        f = ou_from_ar1(X1)
    assert_close(f.b, O.GOLDENS["SA-G9"].values["b"], rtol=1e-12)
    assert f.code == "b_not_in_unit_interval" == O.GOLDENS["SA-G9"].values["code"]
    for k in OU_FIELDS + ("s_last",):
        assert math.isnan(getattr(f, k)), k
    assert math.isfinite(f.a) and math.isfinite(f.var_zeta)
    ref = O.ou_from_ar1(X1)
    assert_close((f.a, f.var_zeta), (ref["a"], ref["var_zeta"]), rtol=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        g = ou_from_ar1(O.explosive_ar1_fixture())             # b > 1
        h = ou_from_ar1(np.full(10, 2.0))                     # constant: slope undefined
    assert g.code == "b_not_in_unit_interval" and g.b > 1.0 and math.isnan(g.kappa)
    assert h.code == "b_not_in_unit_interval" and math.isnan(h.b)
    assert set(OU_CODES) == {"ok", "b_not_in_unit_interval"}


def test_dt_scales_kappa_only():
    X = np.array(O._X2)
    f1 = ou_from_ar1(X)
    f2 = ou_from_ar1(X, dt=1 / 52)
    assert_close(f2.kappa, f1.kappa_per_bar * 52, rtol=1e-15)
    assert_close(f2.half_life_bars, f1.half_life_bars, rtol=1e-15)
    assert_close(f2.sigma_eq, f1.sigma_eq, rtol=1e-15)
    assert_close(f2.half_life_years, f1.half_life_bars / 52, rtol=1e-15)


def test_kendall_adjust_is_opt_in_and_first_order():
    X = O.simulate_ou_exact(61, 25.2, 0.0, 0.3, 5)
    f = ou_from_ar1(X)
    k = kendall_adjust(f)
    n = f.n
    assert k.adjusted == "kendall" and f.adjusted is None
    assert_close(k.b, (n * f.b + 1.0) / (n - 3.0), rtol=1e-15)
    assert_close(k.b - f.b, (1 + 3 * k.b) / n, rtol=1e-12, label="b̂ = b̃ − (1 + 3b̃)/n")
    assert_close(k.m, f.m, rtol=1e-12, atol=1e-15, label="fitted mean kept")
    assert k.kappa < f.kappa
    with pytest.raises(ValueError, match="already adjusted"):
        kendall_adjust(k)
    with pytest.raises(ValueError, match="OUFit"):
        kendall_adjust({"b": 0.9})


def test_input_policy():
    X = np.array(O._X2)
    with pytest.raises(ValueError, match="X"):
        ou_from_ar1(np.where(X > 1.4, np.inf, X))
    with pytest.raises(ValueError, match="X"):
        ou_from_ar1(np.where(X > 1.4, np.nan, X))
    with pytest.raises(ValueError, match="bool"):
        ou_from_ar1(X > 1.0)
    with pytest.raises(ValueError, match="1-D"):
        ou_from_ar1(np.ones((4, 3)))
    with pytest.raises(ValueError, match="at least"):
        ou_from_ar1(X[:2])
    with pytest.raises(ValueError, match="at least"):
        ou_from_ar1(X[:5], ddof=4)
    for bad in (0.0, -1.0, math.inf, True, "x"):
        with pytest.raises(ValueError, match="dt"):
            ou_from_ar1(X, dt=bad)
    for bad in (-1, 1.5, True):
        with pytest.raises(ValueError, match="ddof"):
            ou_from_ar1(X, ddof=bad)
