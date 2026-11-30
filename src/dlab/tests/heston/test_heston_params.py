"""HE2 / HE3 / HE-G12: ``models.heston.HestonParams`` and ``FellerWarning`` (Phase 7 contract §4).

Goldens: the Eq. 27 maps come from ``dlab.tests._p7_oracle.heston`` (``p_to_q`` / ``q_to_p``), Feller margins
from in-test arithmetic. The ``heston.price(**p.as_kwargs())`` comparison is a wiring test (the same engine
called two ways).
"""
from __future__ import annotations

import dataclasses
import math
import warnings

import numpy as np
import pytest

from dlab.models import heston
from dlab.models.heston import FellerWarning, HESTON_PARAM_NAMES, HestonParams
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import heston as orc

BASE = dict(kappa=2.0, theta=0.04, xi=0.4, rho=-0.7, v0=0.04)
VIOL = dict(kappa=1.5, theta=0.06, xi=0.8, rho=-0.5, v0=0.03)


def test_param_names_and_fields():
    assert HESTON_PARAM_NAMES == ("kappa", "theta", "xi", "rho", "v0")
    assert HESTON_PARAM_NAMES == orc.PARAM_NAMES
    names = [f.name for f in dataclasses.fields(HestonParams)]
    assert names == ["kappa", "theta", "xi", "rho", "v0", "measure", "lam", "provenance"]
    p = HestonParams(**BASE)
    assert p.measure == "Q-model:heston" and p.lam is None and p.provenance is None


def test_keyword_only_and_frozen():
    with pytest.raises(TypeError):
        HestonParams(2.0, 0.04, 0.4, -0.7, 0.04)            # kw_only
    p = HestonParams(**BASE)
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.kappa = 3.0


def test_fields_are_python_floats():
    p = HestonParams(kappa=np.float64(2), theta=np.float32(0.04), xi=0, rho=np.int64(0), v0=0.04)
    for name in HESTON_PARAM_NAMES:
        assert type(getattr(p, name)) is float, name
    assert p.xi == 0.0                                       # xi = 0 is allowed (deterministic variance)


@pytest.mark.parametrize("field, bad", [
    ("kappa", 0.0), ("kappa", -1.0), ("theta", 0.0), ("theta", -0.01), ("v0", 0.0), ("v0", -1e-3),
    ("xi", -1e-9), ("rho", -1.0), ("rho", 1.0), ("rho", 1.5),
    ("kappa", math.inf), ("theta", -math.inf), ("xi", math.inf), ("rho", math.nan), ("v0", math.nan),
    ("kappa", math.nan), ("kappa", True), ("xi", False), ("theta", "0.04"), ("v0", None),
    ("rho", np.array([0.1, 0.2])), ("kappa", np.array([2.0])), ("theta", 1 + 0j),
])
def test_invalid_field_raises_naming_the_field(field, bad):
    kw = dict(BASE, **{field: bad})
    with pytest.raises(ValueError, match=field):
        HestonParams(**kw)


@pytest.mark.parametrize("measure", ["Q", "P-forecast:garch", "Q-model:merton", "traded", "", None, 1])
def test_measure_must_be_q_heston_or_p(measure):
    with pytest.raises(ValueError, match="measure"):
        HestonParams(**BASE, measure=measure, lam=0.0)


def test_lam_required_iff_p():
    with pytest.raises(ValueError, match="lam"):
        HestonParams(**BASE, measure="P")
    with pytest.raises(ValueError, match="lam"):
        HestonParams(**BASE, lam=-0.5)                       # a Q label never carries lam
    for bad in (math.nan, math.inf, True, "x"):
        with pytest.raises(ValueError, match="lam"):
            HestonParams(**BASE, measure="P", lam=bad)
    p = HestonParams(**BASE, measure="P", lam=0.0)           # lam = 0 is allowed but explicit
    assert p.lam == 0.0 and type(p.lam) is float


def test_provenance_must_be_text_or_none():
    assert HestonParams(**BASE, provenance="fit 2026-01-02").provenance == "fit 2026-01-02"
    with pytest.raises(ValueError, match="provenance"):
        HestonParams(**BASE, provenance=3)


def test_feller_properties():
    p = HestonParams(**BASE)
    margin = 2.0 * 2.0 * 0.04 - 0.4 ** 2                      # -2.8e-17 in float64
    assert margin < 0.0
    assert_close(p.feller_margin, margin, atol=1e-18)
    assert p.feller_ok is True
    v = HestonParams(**VIOL)
    assert_close(v.feller_margin, -0.46, rtol=1e-14)
    assert v.feller_ok is False
    assert_close(p.kappa_minus_rho_xi, 2.0 + 0.7 * 0.4, rtol=1e-15)
    assert_close(v.kappa_minus_rho_xi, 1.5 + 0.5 * 0.8, rtol=1e-15)


def test_no_warning_or_exception_at_construction_when_feller_fails():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        v = HestonParams(**VIOL)
        v.replace(kappa=1.0)
        assert v.feller_ok is False


def test_feller_warning_type():
    assert issubclass(FellerWarning, UserWarning)


def test_as_kwargs_feeds_heston_price_identically():
    """Wiring: price(**p.as_kwargs()) equals the explicit-keyword call (deterministic, rtol 1e-15)."""
    p = HestonParams(**BASE)
    kw = p.as_kwargs()
    assert list(kw) == list(HESTON_PARAM_NAMES)
    assert all(type(v) is float for v in kw.values())
    K = np.array([80.0, 100.0, 120.0])
    a = heston.price(100.0, K, 0.75, 0.04, 0.015, "call", **kw).price
    b = heston.price(100.0, K, 0.75, 0.04, 0.015, "call", kappa=2.0, theta=0.04, xi=0.4, rho=-0.7,
                     v0=0.04).price
    assert_close(a, b, rtol=1e-15, atol=1e-15, label="as_kwargs wiring")


def test_equal_values_hash_equal():
    a, b = HestonParams(**BASE), HestonParams(**{k: float(v) for k, v in BASE.items()})
    assert a == b and hash(a) == hash(b)
    assert len({a, b}) == 1
    assert a != a.replace(v0=0.05)
    assert a != HestonParams(**BASE, provenance="x")


def test_replace_validates_and_keeps_other_fields():
    p = HestonParams(**BASE, provenance="src")
    q = p.replace(v0=0.05)
    assert q.v0 == 0.05 and q.kappa == p.kappa and q.provenance == "src"
    with pytest.raises(ValueError, match="rho"):
        p.replace(rho=1.0)
    with pytest.raises(ValueError, match="lam"):
        p.replace(measure="P")
    with pytest.raises((TypeError, ValueError)):
        p.replace(sigma=0.2)


def test_replace_refuses_measure_and_lam():
    """R3-HMC-02: relabelling a Q set as P (or changing lam) through replace would skip the Eq. 27
    conversion; simulate_paths(measure='Q') would then convert back with from_p and simulate
    kappa* = kappa + lam, theta* = kappa theta / (kappa + lam) instead of the original Q set."""
    p = HestonParams(**BASE)
    for changes in ({"measure": "P", "lam": 0.5}, {"lam": 0.5}, {"measure": "P"},
                    {"measure": "Q-model:heston"}, {"lam": None}):
        with pytest.raises(ValueError, match=r"(?s)(measure|lam).*to_p.*from_p"):
            p.replace(**changes)
    pp = p.to_p(0.5, provenance="x")
    kp, tp = orc.q_to_p(2.0, 0.04, 0.5)                   # Eq. 27 by the oracle: kappa 1.5, theta 0.0533
    assert_close([pp.kappa, pp.theta], [kp, tp], rtol=1e-14)
    for changes in ({"lam": 0.25}, {"measure": "Q-model:heston", "lam": None}):
        with pytest.raises(ValueError, match=r"(?s)(measure|lam).*to_p.*from_p"):
            pp.replace(**changes)
    q2 = pp.replace(v0=0.05)                               # other fields still change freely
    assert q2.measure == "P" and q2.lam == 0.5 and q2.v0 == 0.05 and q2.kappa == pp.kappa


def test_he_g12_from_p():
    """HE-G12: kappa_P 3, theta_P .03, lambda -1 -> kappa* 2, theta* .045 (oracle p_to_q)."""
    kq, tq = orc.p_to_q(3.0, 0.03, -1.0)
    q = HestonParams.from_p(kappa=3.0, theta=0.03, lam=-1.0, xi=0.4, rho=-0.7, v0=0.04, provenance="est")
    assert q.measure == "Q-model:heston" and q.lam is None and q.provenance == "est"
    assert_close([q.kappa, q.theta], [kq, tq], rtol=1e-14)
    assert_close([q.kappa, q.theta], [2.0, 0.045], rtol=1e-14)
    assert (q.xi, q.rho, q.v0) == (0.4, -0.7, 0.04)


def test_to_p_matches_oracle_and_invariants():
    q = HestonParams(**BASE)
    lam = -0.6
    p = q.to_p(lam, provenance="garch")
    kp, tp = orc.q_to_p(2.0, 0.04, lam)
    assert p.measure == "P" and p.lam == lam and p.provenance == "garch"
    assert_close([p.kappa, p.theta], [kp, tp], rtol=1e-14)
    assert (p.xi, p.rho, p.v0) == (q.xi, q.rho, q.v0)
    assert_close(p.kappa * p.theta, q.kappa * q.theta, rtol=1e-14)        # kappa theta invariant
    assert_close(p.feller_margin, q.feller_margin, rtol=1e-14, atol=1e-15)  # identical under P and Q
    back = HestonParams.from_p(kappa=p.kappa, theta=p.theta, lam=p.lam, xi=p.xi, rho=p.rho, v0=p.v0,
                               provenance=None)
    for name in HESTON_PARAM_NAMES:
        assert_close(getattr(back, name), getattr(q, name), rtol=1e-14, label=name)
    assert back.measure == q.measure


def test_round_trip_from_p_then_to_p():
    q = HestonParams.from_p(kappa=3.0, theta=0.03, lam=-1.0, xi=0.5, rho=-0.6, v0=0.03, provenance=None)
    p = q.to_p(-1.0, provenance=None)
    assert_close([p.kappa, p.theta], [3.0, 0.03], rtol=1e-14)
    assert_close(p.feller_margin, 2 * 3.0 * 0.03 - 0.25, rtol=1e-14)


def test_eq27_domain_errors_name_lam():
    q = HestonParams(**BASE)
    with pytest.raises(ValueError, match="lam"):
        q.to_p(2.0, provenance=None)                         # kappa_P = 0
    for bad in (math.nan, math.inf, True):
        with pytest.raises(ValueError, match="lam"):
            q.to_p(bad, provenance=None)
    with pytest.raises(ValueError, match="lam"):
        HestonParams.from_p(kappa=1.0, theta=0.03, lam=-1.0, xi=0.4, rho=0.0, v0=0.04, provenance=None)


def test_to_p_requires_q_and_from_p_requires_keywords():
    p = HestonParams(**BASE).to_p(-0.5, provenance=None)
    with pytest.raises(ValueError, match="measure"):
        p.to_p(-0.5, provenance=None)
    with pytest.raises(TypeError):
        HestonParams(**BASE).to_p(-0.5)                      # provenance is a required keyword
    with pytest.raises(TypeError):
        HestonParams.from_p(3.0, 0.03, -1.0, 0.4, -0.7, 0.04, None)   # keyword-only
