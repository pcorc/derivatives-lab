"""Heston (1993) figure data: ``dlab.viz.heston93`` (Phase 8 contract §5.1, §5.2 H93-G7 … H93-G11; FG1).

Every builder returns a frozen, read-only, labelled ("Q-model:heston") data object with units and a caption; the
numbers are compared with the independent oracle ``_p8_oracle.heston93`` computed in the tests:

* ``h93_anchor_data``: sd, matched vol, matched-BS and Heston ATM, the 7.10%-as-annual negative control, caption
  strings (H93-G7);
* ``h93_fig1_data``: ρ ∈ {−.5, 0, .5} densities raw and standardized (z ∈ [−4.5, 4.5], HP-07), tail masses
  beyond ±2.5 sd against the exact Gil-Pelaez tails (H93-G8; never the printed reader digits);
* ``h93_fig2_data`` / ``h93_fig4_data``: Heston − matched BS on S ∈ [70, 140] step .5, features (H93-G9,
  H93-G11; qualitative HP-08 rules, no antisymmetry assertion);
* ``h93_fig3_data``: ξ ∈ {0, .2, .4} standardized densities, ξ = 0 exactly N(0, 1), the value at z = 0 (the
  contract's "peak"), IV symmetry in k at ξ .4 (H93-G10; HP-03, HP-25: no density-symmetry assertion).

Sources: Phase 8 contract §0.3 H93-3, H93-4, FG1, §5.1, §5.2; ERRATA HP-03, HP-05 … HP-08, HP-25, HP-34.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import heston93 as O
from dlab.viz import heston93 as VH

T = O.MARKET["T"]


@pytest.fixture(scope="module")
def anchors():
    return VH.h93_anchor_data()


@pytest.fixture(scope="module")
def fig1():
    return VH.h93_fig1_data()


@pytest.fixture(scope="module")
def fig2():
    return VH.h93_fig2_data()


@pytest.fixture(scope="module")
def fig3():
    return VH.h93_fig3_data()


@pytest.fixture(scope="module")
def fig4():
    return VH.h93_fig4_data()


def _common(d):
    assert d.measure == "Q-model:heston"
    assert isinstance(d.caption, str) and len(d.caption) > 80
    assert "S = 100" in d.caption and "assumed" in d.caption
    with pytest.raises(Exception):
        d.caption = "x"  # type: ignore[misc]


def test_cases_match_the_oracle_case_table():
    assert set(VH.H93_CASES) == set(O.CASES)
    for name, over in O.CASES.items():
        assert dict(VH.H93_CASES[name]) == dict(over)


# ------------------------------------------------------------------ anchors (H93-G7)
def test_anchor_data(anchors):
    d = anchors
    _common(d)
    assert d.cases == O.ANCHOR_CASES
    for j, case in enumerate(d.cases):
        ref = O.anchors(case)
        assert abs(d.sd_percent[j] - ref["sd_percent"]) <= 5e-5
        assert_close(d.sd[j], ref["sd"], rtol=1e-8)
        assert_close(d.matched_vol[j], ref["matched_vol"], rtol=1e-8)
        assert_close(d.bs_matched_atm[j], ref["bs_matched_atm"], rtol=1e-8)
        assert_close(d.heston_atm[j], ref["heston_atm"], rtol=1e-8)
    assert_close(d.negative_control, O.negative_control(), rtol=1e-10)
    assert d.negative_control_vol == O.NEGATIVE_CONTROL_VOL
    caps = O.GOLDENS["H93-G7"].values["captions"]
    for j, case in enumerate(d.cases):
        if case in caps:
            assert (d.percent_strings[j], d.dollar_strings[j]) == tuple(caps[case]), case
    assert "12.82" in d.caption and "2.82" in d.caption
    for name in ("sd", "sd_percent", "matched_vol", "bs_matched_atm", "heston_atm", "negative_control"):
        assert name in d.units, name
    assert not d.sd.flags.writeable


# ------------------------------------------------------------------ Fig 1 (H93-G8)
def test_fig1_densities_raw_and_standardized(fig1):
    d = fig1
    _common(d)
    assert d.cases == O.FIG1_CASES
    assert_close(d.z[[0, -1]], [-4.5, 4.5], rtol=1e-15)
    for j, case in enumerate(d.cases):
        p = O.case_params(case)
        k = O.cumulants(T, p)
        assert_close(d.mean[j], k[0], rtol=1e-11)
        assert_close(d.sd[j], math.sqrt(k[1]), rtol=1e-11)
        assert_close(d.x[j], k[0] + math.sqrt(k[1]) * d.z, rtol=1e-11, atol=1e-15)
        assert_close(d.pdf[j], O.density_gl(d.x[j], T, p), atol=1e-9, label=case)
        assert_close(d.standardized[j], O.standardized_density(d.z, T, p), atol=1e-9, label=case)
        assert_close(d.standardized[j], d.sd[j] * d.pdf[j], rtol=1e-15, atol=1e-300)


def test_fig1_tail_masses_against_the_exact_gil_pelaez_tails(fig1):
    """H93-G8: exact tails (the contract's printed digits are reader Riemann sums, up to 5e-3 off)."""
    d = fig1
    assert d.tail_c == 2.5
    for j, case in enumerate(d.cases):
        left, right = O.tail_masses(T, O.case_params(case))
        assert_close([d.tail_left[j], d.tail_right[j]], [left, right], rtol=1e-4, label=case)
        assert_close([d.tail_left[j], d.tail_right[j]], O.GOLDENS["H93-G8"].values[case]["tail_left_right"],
                     rtol=1e-4)
    # negative rho fattens the left tail, positive rho the right tail
    assert d.tail_left[0] > d.tail_right[0] and d.tail_right[2] > d.tail_left[2]


def test_fig1_pointwise_standardized_values(fig1):
    d = fig1
    for z in (0.0, -4.0):
        i = int(np.argmin(np.abs(d.z - z)))
        assert abs(d.z[i] - z) < 1e-12
        for j, case in enumerate(d.cases):
            want = float(O.standardized_density(np.array([z]), T, O.case_params(case))[0])
            assert_close(d.standardized[j, i], want, atol=1e-9, label=f"{case} z {z}")
    i = int(np.argmin(np.abs(d.z + 4.0)))
    assert d.standardized[0, i] > 50 * d.standardized[2, i]           # rho -.5 left tail >> rho +.5


# ------------------------------------------------------------------ Figs 2 and 4 (H93-G9, H93-G11)
def _features_match(d, j, ref):
    assert_close(d.diff[j], O.diff_curve(d.cases[j], d.S), atol=1e-9, label=d.cases[j])
    assert_close([d.min[j], d.max[j], d.atm[j]], [ref["min"], ref["max"], ref["atm"]], atol=1e-6)
    assert d.argmin_S[j] == ref["argmin_S"] and d.argmax_S[j] == ref["argmax_S"]
    assert d.sign_changes[j] == ref["sign_changes"]


def test_fig2_difference_curves(fig2):
    d = fig2
    _common(d)
    assert d.cases == ("rho-0.5", "rho+0.5") and d.figure == "Fig 2"
    assert_close(d.S, O.FIG_S_GRID, rtol=1e-15)
    for j, case in enumerate(d.cases):
        ref = O.curve_features(O.diff_curve(case))
        _features_match(d, j, ref)
        assert 0.08 <= max(abs(d.min[j]), abs(d.max[j])) <= 0.15             # HP-08 |peak| band
        lo, hi = d.sign_changes[j][0]
        assert 97.0 <= lo and hi <= 103.0                                    # crossing within ±3 of ATM
        assert_close(d.heston[j] - d.bs[j], d.diff[j], rtol=1e-15, atol=1e-15)
        assert_close(d.matched_vol[j], O.matched_vol(T, O.case_params(case)), rtol=1e-10)
    # sign pattern (HP-08): rho -.5 negative then positive; rho +.5 positive then negative
    assert d.argmin_S[0] < 100.0 < d.argmax_S[0] and d.argmax_S[1] < 100.0 < d.argmin_S[1]


def test_fig4_difference_curves(fig4):
    d = fig4
    _common(d)
    assert d.cases == ("rho0", "xi0.2") and d.figure == "Fig 4"
    g = O.GOLDENS["H93-G11"].values
    for j, case in enumerate(d.cases):
        _features_match(d, j, g[case])
        assert d.argmin_S[j] == 100.0                                       # minimum at the money
        assert_close(d.right_wing_max[j], g[case]["right_wing_max"], atol=1e-6)
        assert d.right_wing_argmax_S[j] == 113.0
        assert f"{d.sd_percent[j]:.2f}" == "7.07"


# ------------------------------------------------------------------ Fig 3 (H93-G10)
def test_fig3_standardized_densities(fig3):
    d = fig3
    _common(d)
    assert d.cases == O.FIG3_CASES
    normal = np.exp(-0.5 * d.z**2) / math.sqrt(2.0 * math.pi)
    assert_close(d.standardized[0], normal, atol=1e-9)                     # xi 0: N(0, 1) exactly
    assert_close(d.mean[0], -0.0025, rtol=1e-12)
    assert_close(d.sd[0] ** 2, 0.005, rtol=1e-12)
    for j, case in enumerate(d.cases):
        assert_close(d.standardized[j], O.standardized_density(d.z, T, O.case_params(case)), atol=1e-9)
        want = O.GOLDENS["H93-G10"].values["standardized_at_z0"][case]
        assert_close(d.at_z0[j], want, atol=1e-9, label=case)
    assert d.at_z0[0] < d.at_z0[1] < d.at_z0[2]                            # vol-of-vol sharpens the peak


def test_fig3_iv_symmetry_in_k(fig3):
    d = fig3
    assert d.iv_case == "xi0.4"
    assert_close(d.iv_k, O.IV_SYMMETRY_K, rtol=1e-15)
    ref = O.iv_symmetry("xi0.4")
    for i, k in enumerate(d.iv_k):
        assert abs(d.iv_plus[i] - d.iv_minus[i]) <= 1e-10, k
        assert_close([d.iv_plus[i], d.iv_minus[i]], ref[float(k)], rtol=1e-9)


# ------------------------------------------------------------------ input policy
def test_builders_validate_their_settings():
    with pytest.raises(ValueError, match="z"):
        VH.h93_fig1_data(z=np.array([0.0, np.inf]))
    with pytest.raises(ValueError, match="z"):
        VH.h93_fig3_data(z=[True, False])
    with pytest.raises(ValueError, match="S_grid"):
        VH.h93_fig2_data(S_grid=np.array([[90.0, 100.0]]))
    with pytest.raises(ValueError, match="S_grid"):
        VH.h93_fig4_data(S_grid=[90.0, -1.0])
    d = VH.h93_fig2_data(S_grid=[95.0, 100.0, 105.0])
    assert d.diff.shape == (2, 3)
