"""Per-slice Heston fits (contract §5.2 row "per-slice scope (FT1)"; ERRATA HP-30).

FT1: ``scope="per_slice"`` frees only (ξ, ρ, v0) per expiry with κ*, θ* frozen from ``fixed=`` or from a
joint fit (``from_joint=``); without either it raises naming fixed. With iid IV noise .002 (seed 30100),
unit weights and classical SEs, each slice's (ξ, ρ, v0) lies within z_B(3·n_slices, .01) SEs of the truth
and the slice cond_n is < 10 (HP-30: 1.86–2.74); ``allow_unidentified=True`` frees all five per slice and
emits ``IdentifiabilityWarning`` on every slice (cond_n > 1e2). Quotes: the independent
``_p7_oracle.calib`` Lewis pricer + bisection IVs."""
from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pytest

from dlab.calibration.heston import HestonFit, fit_heston
from dlab.calibration.least_squares import IdentifiabilityWarning, SliceFits
from dlab.models.heston import FellerWarning, HestonParams
from dlab.tests._helpers import assert_close, bonferroni_z
from dlab.tests._p7_oracle import calib as oc
from dlab.tests.calibration.test_heston_fit_joint import NAMES, TRUTH, fit_quiet, heston_quotes, start_from

SLICE_FREE = ("xi", "rho", "v0")
T = dict(zip(NAMES, TRUTH.tolist()))
NOISE_SEED = 30100


def _noisy_quotes(taus, **kw):
    d = oc.design_heston(taus)
    return heston_quotes(d, weights="unit", noise=oc.iid_iv_noise(NOISE_SEED, d.n, 0.002), **kw)


def _per_slice_study(taus):
    q = _noisy_quotes(taus)
    joint = fit_quiet(q, x0=start_from(TRUTH), n_starts=0, se="classical")
    x0 = {n: T[n] for n in SLICE_FREE}
    fit = fit_quiet(q, scope="per_slice", from_joint=joint, x0=x0, n_starts=0, se="classical")
    assert isinstance(fit, HestonFit) and isinstance(fit.result, SliceFits)
    assert fit.scope == "per_slice" and fit.free == SLICE_FREE and fit.params is None
    zb = bonferroni_z(3 * len(taus), 0.01)
    for r, t in zip(fit.result.results, fit.result.taus):
        assert r.free == SLICE_FREE
        assert r.params["kappa"] == joint.params.kappa and r.params["theta"] == joint.params.theta
        assert r.se_kind == "classical"
        assert r.cond_n < 1e1, (t, r.cond_n)
        for n in SLICE_FREE:
            z = (r.params[n] - T[n]) / r.se[n]
            assert abs(z) <= zb, (float(t), n, z)
    return q, joint, fit


def test_per_slice_needs_fixed_or_from_joint():
    q = heston_quotes(oc.design_heston((0.25, 1.0)))
    with pytest.raises(ValueError, match="fixed"):
        fit_heston(q, scope="per_slice")
    with pytest.raises(ValueError, match="fixed"):
        fit_heston(q, scope="per_slice", fixed={"kappa": 1.5})


def test_from_joint_validation():
    q = heston_quotes(oc.design_heston((0.25, 1.0)))
    joint = fit_quiet(q, x0=start_from(TRUTH), n_starts=0)
    with pytest.raises(ValueError, match="from_joint"):
        fit_heston(q, scope="per_slice", from_joint=joint.result)               # not a HestonFit
    with pytest.raises(ValueError, match="from_joint"):
        fit_heston(q, scope="per_slice", from_joint=joint, fixed={"kappa": 1.0})  # two sources
    other = heston_quotes(oc.design_heston((0.25, 1.0)), asof="2026-01-05T21:00:00Z")
    with pytest.raises(ValueError, match="from_joint"):
        fit_heston(other, scope="per_slice", from_joint=joint)                  # different asof
    sl = fit_quiet(q, scope="per_slice", fixed={"kappa": 1.5, "theta": 0.04}, x0=start_from(TRUTH),
                   n_starts=0)
    with pytest.raises(ValueError, match="from_joint"):
        fit_heston(q, scope="per_slice", from_joint=sl)                         # a per-slice fit
    with pytest.raises(ValueError, match="from_joint"):
        fit_heston(q, scope="per_slice", from_joint=joint, allow_unidentified=True)


def test_per_slice_two_slices_noisy_within_se():
    """Non-slow reduced version: slices (.25, 1)."""
    _per_slice_study((0.25, 1.0))


@pytest.mark.slow
def test_per_slice_five_slices_noisy_within_se():
    """FT1 / HP-30 on the FT-G1 design (5 slices; about 2–4 s)."""
    _per_slice_study((0.1, 0.25, 0.5, 1.0, 2.0))


def test_per_slice_fit_fields_noise_free():
    """Noise-free with κ, θ fixed at the truth: every slice recovers (ξ, ρ, v0) (rtol 1e-6); the per-slice
    fields are read-only arrays; model_smile picks each slice's own fit; to_record is JSON."""
    q = heston_quotes(oc.design_heston((0.25, 1.0)))
    fit = fit_quiet(q, scope="per_slice", fixed={"kappa": 1.5, "theta": 0.04}, x0=start_from(TRUTH),
                    n_starts=0)
    assert len(fit.slice_params) == 2
    for sp in fit.slice_params:
        assert isinstance(sp, HestonParams) and sp.measure == "Q-model:heston"
        assert_close([sp.xi, sp.rho, sp.v0], [T[n] for n in SLICE_FREE], rtol=1e-6)
    for arr in (fit.feller_ok, fit.feller_margin, fit.identified):
        assert isinstance(arr, np.ndarray) and arr.shape == (2,) and not arr.flags.writeable
    assert not fit.feller_ok.any() and np.all(fit.identified)
    assert_close(fit.feller_margin, [2 * 1.5 * 0.04 - sp.xi**2 for sp in fit.slice_params], rtol=1e-12)
    sel = np.asarray(q.slice_id) == 0
    assert_close(fit.model_smile(np.asarray(q.K)[sel], 0.25), np.asarray(q.iv)[sel], atol=1e-9)
    rec = json.loads(json.dumps(fit.to_record()))
    assert rec["scope"] == "per_slice" and rec["result"]["record_type"] == "SliceFits"
    assert rec["params"] is None and len(rec["slice_params"]) == 2


def test_allow_unidentified_warns_on_every_slice():
    """FT1: all five free per slice -> one IdentifiabilityWarning per slice (cond_n > 1e2), and the
    result says so. Non-slow: noise-free quotes (cond_n is a property of the Jacobian at the solution;
    the noisy five-parameter fits take about 5 s and run in the slow test)."""
    q = heston_quotes(oc.design_heston((0.25, 1.0)), weights="unit")
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        fit = fit_heston(q, scope="per_slice", allow_unidentified=True, x0=start_from(TRUTH), n_starts=0)
    idw = [w for w in rec if isinstance(w.message, IdentifiabilityWarning)]
    assert len(idw) >= 2
    for t in (0.25, 1.0):
        assert any(f"tau {t!r}" in str(w.message) for w in idw), t
    assert fit.free == NAMES
    assert all(r.cond_n > 1e2 for r in fit.result.results)
    assert not fit.identified.any()
    assert fit.diagnostics["allow_unidentified"] is True


@pytest.mark.slow
def test_allow_unidentified_five_slices():
    """FT1 slow: the noisy FT-G1 design (seed 30100), five free parameters per slice."""
    q = _noisy_quotes((0.1, 0.25, 0.5, 1.0, 2.0))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        fit = fit_heston(q, scope="per_slice", allow_unidentified=True, x0=start_from(TRUTH), n_starts=0)
    idw = [w for w in rec if isinstance(w.message, IdentifiabilityWarning)]
    for t in fit.result.taus:
        assert any(f"tau {float(t)!r}" in str(w.message) for w in idw), t
    assert all(r.cond_n > 1e2 for r in fit.result.results)
    assert any(isinstance(w.message, FellerWarning) for w in rec) or bool(np.all(fit.feller_ok))


def test_per_slice_warm_start_from_slice_fit():
    """CH10 through the adapter: a per-slice HestonFit warm-starts a per-slice refit (one "warm" start
    per slice with n_starts=0) and reproduces it."""
    q = heston_quotes(oc.design_heston((0.25, 1.0)))
    fx = {"kappa": 1.5, "theta": 0.04}
    a = fit_quiet(q, scope="per_slice", fixed=fx, x0=start_from(TRUTH, [1, 1, 1.1, 0.9, 1.1]), n_starts=0)
    b = fit_quiet(q, scope="per_slice", fixed=fx, warm_start=a, n_starts=0)
    for ra, rb in zip(a.result.results, b.result.results):
        assert [s.kind for s in rb.starts] == ["warm"]
        assert_close(rb.x, ra.x, rtol=1e-8)
    assert all(math.isfinite(v) for v in b.feller_margin)
