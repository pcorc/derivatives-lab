"""Input policy of the laws and the log-density kernels (contract §0.2 D-inf and its named exemptions, §4.1
"Input policy"; gate G3a part: ``Normal``, ``StudentT``, ``std_normal_logpdf``, ``std_t_logpdf``).

* Law parameters: ±inf, NaN, non-numeric, bool, None and arrays raise ValueError naming the argument; ν > 2.
* Law methods: pdf / logpdf / cdf / sf accept x = ±inf (exact limits; the named D-inf exemption), ppf
  accepts u ∈ {0, 1} (support ends) and raises for u outside [0, 1] naming ``u``; mgf / log_mgf raise for
  u = ±inf naming ``u``; NaN propagates cell by cell; bools and non-numeric input raise naming the argument.
* Kernels (not exempt): ±inf raises naming ``z`` / ``nu``; ν ≤ 2 raises naming ``nu``; NaN propagates.
* ``rvs``: ``size`` must be a non-negative int or a tuple of them (bool, float, None, negatives refused);
  ``seed`` follows R3 (``dlab._util.rng.make_rng``).

Error messages are matched only on the argument name (contract §13.4 "typed errors").

Sources: Phase 6 interface contract §0.1 R3, §0.2, §4.1, §11 (the exit test uses the exemption list);
AGENTS.md "no silent failure".
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.distributions.laws import Normal, StudentT, std_normal_logpdf, std_t_logpdf
from dlab.tests._helpers import assert_close

LAWS = [Normal(), StudentT(nu=5.0)]


def _id(law):
    return law.name


@pytest.mark.parametrize("bad", [2.0, 1.5, 0.0, -3.0, math.inf, -math.inf, math.nan, np.float64(np.nan)])
def test_student_t_refuses_nu_outside_the_domain(bad):
    with pytest.raises(ValueError, match="nu"):
        StudentT(nu=bad)


@pytest.mark.parametrize("bad", [True, False, np.bool_(True), None, "5", [5.0], np.array([5.0]), 3 + 0j])
def test_student_t_refuses_non_real_scalars(bad):
    with pytest.raises(ValueError, match="nu"):
        StudentT(nu=bad)


def test_student_t_accepts_numpy_and_integer_nu():
    for given, value in ((np.float32(5.0), 5.0), (np.int64(7), 7.0), (np.array(4.5), 4.5), (6, 6.0)):
        law = StudentT(nu=given)
        assert type(law.nu) is float
        assert_close(law.nu, value, rtol=1e-15)
    assert StudentT(nu=2.0000001).nu > 2.0


@pytest.mark.parametrize("law", LAWS, ids=_id)
@pytest.mark.parametrize("method", ["pdf", "logpdf", "cdf", "sf", "mgf", "log_mgf", "ppf"])
def test_methods_refuse_bool_none_and_text(law, method):
    f = getattr(law, method)
    arg = "u" if method in ("ppf", "mgf", "log_mgf") else "x"
    for bad in (True, np.array([True, False]), None, "0.3", [0.1, None], 1 + 2j):
        with pytest.raises(ValueError, match=arg):
            f(bad)


@pytest.mark.parametrize("law", LAWS, ids=_id)
def test_ppf_refuses_probabilities_outside_the_unit_interval(law):
    for bad in (-1e-300, -0.1, 1.0 + 1e-15, 2.0, math.inf, -math.inf, [0.2, 1.5]):
        with pytest.raises(ValueError, match="u"):
            law.ppf(bad)
    assert math.isnan(law.ppf(math.nan))


@pytest.mark.parametrize("law", LAWS, ids=_id)
def test_mgf_refuses_infinite_arguments(law):
    for method in (law.mgf, law.log_mgf):
        for bad in (math.inf, -math.inf, [0.1, math.inf]):
            with pytest.raises(ValueError, match="u"):
                method(bad)


def test_kernels_refuse_infinite_z_and_bad_nu():
    for bad in (math.inf, -math.inf, [0.0, math.inf]):
        with pytest.raises(ValueError, match="z"):
            std_normal_logpdf(bad)
        with pytest.raises(ValueError, match="z"):
            std_t_logpdf(bad, 5.0)
    for bad_nu in (2.0, 1.0, -1.0, math.inf, [5.0, 2.0], [5.0, -math.inf]):
        with pytest.raises(ValueError, match="nu"):
            std_t_logpdf(0.3, bad_nu)
    for bad in (True, None, "x", np.array([True])):
        with pytest.raises(ValueError, match="z"):
            std_normal_logpdf(bad)
        with pytest.raises(ValueError, match="z"):
            std_t_logpdf(bad, 5.0)
        with pytest.raises(ValueError, match="nu"):
            std_t_logpdf(0.3, bad)


def test_kernels_propagate_nan_cell_by_cell():
    out = std_normal_logpdf([np.nan, 0.0])
    assert np.isnan(out[0]) and np.isfinite(out[1])
    out = std_t_logpdf([np.nan, 0.0, 0.5], [5.0, np.nan, 5.0])
    assert np.isnan(out[:2]).all() and np.isfinite(out[2])
    assert math.isnan(std_t_logpdf(0.1, math.nan)) and math.isnan(std_normal_logpdf(math.nan))


@pytest.mark.parametrize("law", LAWS, ids=_id)
def test_rvs_refuses_bad_size_and_seed(law):
    for bad in (True, -1, 2.5, None, "10", (2, -1), (2, 2.0), [3], np.array(3.0)):
        with pytest.raises(ValueError, match="size"):
            law.rvs(bad)
    for bad_seed in (-1, 1.5, "0", True, np.random.RandomState(0)):
        with pytest.raises(ValueError, match="seed"):
            law.rvs(3, seed=bad_seed)
    with pytest.raises(TypeError):
        law.rvs(3, 0)                                   # seed is keyword-only
