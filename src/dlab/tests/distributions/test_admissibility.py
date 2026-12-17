"""Admissibility (contract DL5, §4.4 "admissibility" row).

G3a part: the typed error ``InadmissibleLawError(ValueError)`` with attributes ``.law`` (name), ``.s_max``
(float) and ``.n_cells`` (int), and the law-side facts the pricer relies on (the raw ``StudentT`` has
M_Z(s) = +∞ for every s ≠ 0, so ``law_price`` must refuse it before integrating).

G3 part (the pricer): ``law_price`` raises ``InadmissibleLawError`` (and therefore ``ValueError``) for
``StudentT(nu=4)``, ``Cauchy()``, ``Laplace`` at σ 1.5, T 1 and on a T grid crossing s = √2, with the
attributes naming the law, the largest offending s and the number of offending cells, **before any
integration** (the quadrature and the closed form are monkeypatched to fail if called); ``Laplace`` at s 1.4
prices; the smile and comparison entry points propagate the refusal. The raw std-t divergence demo (∫ e^{sz}f
over ±L, oracle values 1.009699 … 8.408972e12) lives in ``test_laws_protocol.py``.

Sources: Phase 6 interface contract §0.3 DL5, §0.5 (typed errors subclass ValueError), §4.1, §4.4, §13.4
(assert exception classes and attributes); SPEC_GREEKS §3.8 admissibility table.
"""
from __future__ import annotations

import math
import pickle

import numpy as np
import pytest

from dlab.distributions import pricing as P
from dlab.distributions.laws import Cauchy, InadmissibleLawError, Laplace, Normal, StudentT
from dlab.distributions.pricing import law_price
from dlab.distributions.smile import compare_laws, law_smile
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import distributions as OD

S0, T0, R0, Q0, SIG0 = 100.0, 0.5, 0.03, 0.01, 0.2


def test_inadmissible_law_error_is_a_value_error_with_attributes():
    err = InadmissibleLawError(law="student_t", s_max=0.1414, n_cells=3)
    assert isinstance(err, ValueError)
    assert err.law == "student_t" and type(err.s_max) is float and type(err.n_cells) is int
    assert_close(err.s_max, 0.1414, rtol=1e-15)
    assert err.n_cells == 3
    text = str(err)
    assert "student_t" in text and "3" in text
    with pytest.raises(ValueError):
        raise err


def test_inadmissible_law_error_custom_message_and_pickle():
    err = InadmissibleLawError("custom text", law="cauchy", s_max=math.nan, n_cells=1)
    assert str(err) == "custom text"
    back = pickle.loads(pickle.dumps(err))
    assert type(back) is InadmissibleLawError and str(back) == "custom text"
    assert back.law == "cauchy" and math.isnan(back.s_max) and back.n_cells == 1


def test_inadmissible_law_error_validates_its_fields():
    with pytest.raises(ValueError, match="law"):
        InadmissibleLawError(law="", s_max=1.0, n_cells=1)
    with pytest.raises(ValueError, match="n_cells"):
        InadmissibleLawError(law="laplace", s_max=1.5, n_cells=-1)
    with pytest.raises(ValueError, match="n_cells"):
        InadmissibleLawError(law="laplace", s_max=1.5, n_cells=True)
    with pytest.raises(TypeError):
        InadmissibleLawError(law="laplace")


def test_raw_student_t_mgf_is_infinite_at_every_pricing_scale():
    """The fact DL5 acts on: M_Z(s) = +∞ for every s = σ√T > 0 (and finite only at s = 0)."""
    law = StudentT(nu=4.0)
    s = np.array([1e-8, 0.01, 0.1414, 1.0, 5.0])
    assert np.isposinf(law.mgf(s)).all() and np.isposinf(law.log_mgf(s)).all()


# --------------------------------------------------------------------------------------------------- #
# the pricer (G3)
# --------------------------------------------------------------------------------------------------- #
@pytest.fixture
def no_integration(monkeypatch):
    """Any integration (quadrature or the Laplace closed form) fails the test: DL5 refuses before it."""
    def boom(*args, **kwargs):
        raise AssertionError("an integrator was called before the admissibility check")
    monkeypatch.setattr(P, "_integrate", boom)
    monkeypatch.setattr(P, "_laplace_closed", boom)


def test_raw_student_t_is_refused_before_integration(no_integration):
    with pytest.raises(InadmissibleLawError) as exc:
        law_price(S0, [90.0, 110.0], T0, R0, SIG0, Q0, law=StudentT(nu=4.0))
    err = exc.value
    assert isinstance(err, ValueError) and err.law == "student_t" and err.n_cells == 2
    assert_close(err.s_max, SIG0 * math.sqrt(T0), rtol=1e-15)
    assert "student_t" in str(err)


def test_cauchy_is_refused_as_not_standardizable(no_integration):
    with pytest.raises(InadmissibleLawError) as exc:
        law_price(S0, [90.0, 100.0, 110.0], [0.25, 0.5, 1.0], R0, SIG0, Q0, law=Cauchy())
    err = exc.value
    assert err.law == "cauchy" and err.n_cells == 3
    assert_close(err.s_max, SIG0, rtol=1e-15)
    assert "standardizable" in str(err)


def test_laplace_beyond_sqrt2_is_refused(no_integration):
    with pytest.raises(InadmissibleLawError) as exc:
        law_price(S0, 100.0, 1.0, R0, 1.5, Q0, law=Laplace())
    assert exc.value.law == "laplace" and exc.value.n_cells == 1
    assert_close(exc.value.s_max, 1.5, rtol=1e-15)
    with pytest.raises(InadmissibleLawError):
        law_price(S0, 100.0, 1.0, R0, math.sqrt(2.0), Q0, law=Laplace(), method="quad")


def test_t_grid_crossing_sqrt2_names_every_offending_cell(no_integration):
    T = np.array([0.5, 1.0, 1.5, 2.0, np.nan])
    with pytest.raises(InadmissibleLawError) as exc:
        law_price(S0, 100.0, T, R0, 1.2, Q0, law=Laplace())
    s = 1.2 * np.sqrt(T[:4])
    assert exc.value.n_cells == int(np.count_nonzero(s >= math.sqrt(2.0))) == 2
    assert_close(exc.value.s_max, s.max(), rtol=1e-15)


def test_laplace_just_below_sqrt2_prices():
    """s = 1.4 < √2: admissible (ln M_Z(1.4) = ln 50); the closed form equals the oracle's."""
    got = law_price(S0, [60.0, 100.0, 140.0], 1.0, R0, 1.4, Q0, law=Laplace())
    ref = [OD.laplace_price(S0, k, 1.0, R0, 1.4, Q0) for k in (60.0, 100.0, 140.0)]
    assert_close(got.price, ref, atol=1e-11 * S0)
    assert_close(got.diagnostics["log_mgf"], math.log(50.0), rtol=1e-13)


def test_deterministic_cells_need_no_mgf():
    """DL5 is cell-wise on M_Z(s): a σ = 0 (s = 0) cell is deterministic, M_Z(0) = 1, and prices at the forward
    intrinsic even for the raw t (the law shape plays no role)."""
    res = law_price(S0, 90.0, T0, R0, 0.0, Q0, law=StudentT(nu=4.0))
    # the intrinsic cancels two terms ~S0 (np.exp vs math.exp): 4 eps S0 = 8.9e-14, measured 1.4e-14
    assert_close(res.price, S0 * math.exp(-Q0 * T0) - 90.0 * math.exp(-R0 * T0),
                 atol=4.0 * np.finfo(float).eps * S0)
    assert res.diagnostics["code"] == "degenerate"


def test_smile_and_comparison_propagate_the_refusal():
    with pytest.raises(InadmissibleLawError):
        law_smile(StudentT(nu=5.0), S0, [90.0, 110.0], T0, R0, SIG0, Q0)
    with pytest.raises(InadmissibleLawError):
        compare_laws([Normal(), Cauchy()], S0, [90.0, 110.0], T0, R0, SIG0, Q0)
