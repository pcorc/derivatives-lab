"""``compare_laws``: the variance-matched law comparison behind figures D1–D3 (contract §4.3, §4.4
"compare_laws (D2)" row; ERRATA GV-29).

* Every law is priced at the COMMON σ (shape-only comparison; a ``from_merton`` mixture too, not at its
  σ_total), BS at the same σ; ``diagnostics["sigma_by_law"]`` states it and the caption says "common sigma
  (variance-matched)".
* The Normal row ≡ the BS row (≤ 1e-12·S).
* D2 Laplace − BS at K 70 / 85 / 100 / 115 / 130: +0.071075 / +0.055729 / −0.620037 / +0.097137 / +0.279329
  (stored goldens at 1e-6; the oracle's compact Laplace form minus its BS computed in the test at 1e-12·S);
  the largest absolute difference is at the money (GV-29).
* D1 densities: each row f_Z((x − μ)/s)/s against the oracle law, integrating to 1 on the grid; D3 = IV − σ.
* Labels: mixed ``measures`` (row labels, "Q" for BS; the differences carry the law labels and "Q").

Sources: Phase 6 interface contract §0.5 (LawComparison labels), §4.3, §4.4, §4.5; SPEC_GREEKS §4.5 D1–D3,
§9.6; ERRATA GV-29.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab._util.compat import trapezoid
from dlab.core.result import validate_measure
from dlab.distributions.laws import Laplace, Normal, PoissonNormalMixture, TruncatedStudentT
from dlab.distributions.pricing import law_price
from dlab.distributions.smile import LawComparison, compare_laws
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import distributions as OD

M0 = OD.M0
S0, T0, R0, Q0, SIG0 = M0["S"], M0["T"], M0["r"], M0["q"], M0["sigma"]
D2_K = np.array([70.0, 85.0, 100.0, 115.0, 130.0])
D2 = OD.GOLDENS["smiles, D2"].values["d2_laplace_minus_bs"]
MIX = PoissonNormalMixture.from_merton(1.0, -0.05, 0.1, 0.2, 0.5)
LAWS = [Normal(), Laplace(), TruncatedStudentT(nu=4.0), MIX]


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


@pytest.fixture(scope="module")
def cmp():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        return compare_laws(LAWS, S0, D2_K, T0, R0, SIG0, Q0)


def test_rows_names_and_shapes(cmp):
    assert isinstance(cmp, LawComparison)
    assert cmp.law_names == ("normal", "laplace", "t_trunc", "poisson_normal_mixture", "black_scholes")
    for f in ("otm_price", "call", "put", "iv", "codes", "price_diff_vs_bs", "iv_diff_vs_bs"):
        assert getattr(cmp, f).shape == (5, 5), f
    assert cmp.density.shape == (5, 401) and cmp.density_x.shape == (401,)
    for f in ("strikes", "k", "otm_price", "density"):
        assert not getattr(cmp, f).flags.writeable, f


def test_normal_row_is_the_black_scholes_row(cmp):
    for f in ("otm_price", "call", "put"):
        assert_close(getattr(cmp, f)[0] / S0, getattr(cmp, f)[-1] / S0, atol=1e-12, label=f)
    assert_close(cmp.iv[0], SIG0, atol=1e-10)
    assert_close(cmp.iv_diff_vs_bs[0], 0.0, atol=1e-10)
    assert_close(cmp.price_diff_vs_bs[-1], 0.0, atol=1e-300)


@pytest.mark.replication
def test_d2_laplace_minus_bs(cmp):
    """Stored goldens (1e-6, printed to 6 dp) and the oracle compact form minus its BS (1e-12·S)."""
    d2 = cmp.price_diff_vs_bs[1]
    assert_close(d2, [D2[k] for k in D2_K], atol=1e-6, label="stored D2")
    ref = [OD.laplace_price(S0, k, T0, R0, SIG0, Q0) - OD.bs(S0, k, T0, R0, SIG0, Q0) for k in D2_K]
    assert_close(d2 / S0, np.array(ref) / S0, atol=1e-12, label="oracle D2")
    assert int(np.argmax(np.abs(d2))) == 2                      # ATM: GV-29
    assert_close(cmp.call[1] - cmp.put[1], S0 * math.exp(-Q0 * T0) - D2_K * math.exp(-R0 * T0), rtol=1e-12)


def test_every_law_at_the_common_sigma(cmp):
    d = cmp.diagnostics
    assert dict(d["sigma_by_law"]) == {nm: SIG0 for nm in cmp.law_names}
    assert "common sigma (variance-matched)" in d["caption"] and f"{SIG0:g}" in d["caption"]
    mix_row = law_price(S0, D2_K, T0, R0, SIG0, Q0, np.where(D2_K >= S0 * math.exp((R0 - Q0) * T0), "call", "put"),
                        law=MIX).price
    assert_close(cmp.otm_price[3], mix_row, rtol=1e-15, label="mixture at the common sigma")
    not_total = law_price(S0, D2_K, T0, R0, MIX.sigma_total, Q0, "call", law=MIX).price
    assert np.all(np.abs(cmp.call[3] - not_total) > 1e-3)
    assert_close(cmp.iv_diff_vs_bs, cmp.iv - SIG0, rtol=1e-15, atol=1e-300)


def test_d1_densities_against_the_oracle(cmp):
    s = SIG0 * math.sqrt(T0)
    x = cmp.density_x
    assert_close(x[[0, -1]], [-8.0 * s, 8.0 * s], rtol=1e-15)
    orcs = [OD.NormalZ(), OD.LaplaceZ(), OD.TruncTZ(4.0), OD.MixtureZ(1.0, -0.05, 0.1, 0.2, 0.5)]
    for row, orc in enumerate(orcs):
        mu = -orc.log_mgf(s)
        ref = np.array([math.exp(orc.logpdf((xi - mu) / s)) / s if abs((xi - mu) / s) <= orc.support[1] else 0.0
                        for xi in x])
        assert_close(cmp.density[row], ref, rtol=1e-12, atol=1e-300, label=cmp.law_names[row])
        assert_close(trapezoid(cmp.density[row], x), 1.0, atol=1e-3, label="mass on the grid")
    assert_close(cmp.density[-1], cmp.density[0], rtol=1e-12, atol=1e-300, label="BS row = Normal row")


def test_labels_are_mixed(cmp):
    m = cmp.measures
    rows = ("Q-model:law:normal", "Q-model:law:laplace", "Q-model:law:t_trunc",
            "Q-model:law:poisson_normal_mixture", "Q")
    for f in ("otm_price", "call", "put", "iv", "codes", "density"):
        assert m[f] == rows, f
    assert m["price_diff_vs_bs"] == rows and m["iv_diff_vs_bs"] == rows
    for labels in m.values():
        for label in labels:
            validate_measure(label)
    assert set(m) <= set(cmp.units)
    assert not hasattr(cmp, "measure")


def test_include_bs_false_and_duplicate_laws():
    c = compare_laws([TruncatedStudentT(nu=3.0), TruncatedStudentT(nu=4.0)], S0, D2_K, T0, R0, SIG0, Q0,
                     include_bs=False, density_points=11)
    assert c.law_names == ("t_trunc(nu=3,truncation_sd=10)", "t_trunc(nu=4,truncation_sd=10)")
    assert c.otm_price.shape == (2, 5) and c.density.shape == (2, 11)
    assert c.measures["otm_price"] == ("Q-model:law:t_trunc",) * 2
    assert c.measures["price_diff_vs_bs"] == ("Q-model:law:t_trunc", "Q")
    with pytest.raises(ValueError, match="distinct"):
        compare_laws([Laplace(), Laplace()], S0, D2_K, T0, R0, SIG0, Q0)


def test_input_policy():
    for bad in ([], (), "normal", Normal()):
        with pytest.raises(ValueError, match="laws"):
            compare_laws(bad, S0, D2_K, T0, R0, SIG0, Q0)
    with pytest.raises(ValueError, match="S"):
        compare_laws([Normal()], [S0, S0], D2_K, T0, R0, SIG0, Q0)
    with pytest.raises(ValueError, match="K"):
        compare_laws([Normal()], S0, np.ones((2, 2)) * 100.0, T0, R0, SIG0, Q0)
    with pytest.raises(ValueError, match="density_points"):
        compare_laws([Normal()], S0, D2_K, T0, R0, SIG0, Q0, density_points=2)
    with pytest.raises(ValueError, match="include_bs"):
        compare_laws([Normal()], S0, D2_K, T0, R0, SIG0, Q0, include_bs="yes")
    with pytest.raises(ValueError):
        compare_laws([Normal()], S0, D2_K, T0, R0, 0.0, Q0)
    one = compare_laws([Normal()], S0, 110.0, T0, R0, SIG0, Q0)
    assert one.otm_price.shape == (2, 1)
