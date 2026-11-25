"""Admissibility (contract DL5, §4.4 "admissibility" row).

G3a part: the typed error ``InadmissibleLawError(ValueError)`` with attributes ``.law`` (name), ``.s_max``
(float) and ``.n_cells`` (int), and the law-side facts the pricer relies on (the raw ``StudentT`` has
M_Z(s) = +∞ for every s ≠ 0, so ``law_price`` must refuse it before integrating). The pricer-side checks
(raised before any integration, Laplace at s ≥ √2, Cauchy, a T grid crossing s = √2, the monkeypatched
integrator) arrive with ``law_price`` at G3.

Sources: Phase 6 interface contract §0.3 DL5, §0.5 (typed errors subclass ValueError), §4.1, §4.4, §13.4
(assert exception classes and attributes); SPEC_GREEKS §3.8 admissibility table.
"""
from __future__ import annotations

import math
import pickle

import numpy as np
import pytest

from dlab.distributions.laws import InadmissibleLawError, StudentT
from dlab.tests._helpers import assert_close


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
