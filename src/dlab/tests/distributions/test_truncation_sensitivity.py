"""Truncation sensitivity of the truncated-t prices (spec §7.3 U9; contract DL3 [H] c = 10, §4.4 rows
"truncation sensitivity (U9)" and "labels and diagnostics").

* U9 table, T 2, σ .4, r = q = 0 (s = 0.5657), calls K 100 / 200 / 400: ν 3 at c 5 / 10 / 20 and ν 4 at c 10,
  against the oracle's adaptive quadrature computed in the test (1e-9) and the stored goldens (1e-7 absolute);
  BS 22.270258921 / 4.1461279076 / 0.2553374053. Far OTM prices move by orders of magnitude with c (the
  price depends on the truncation: the [H] choice c = 10 is a modelling decision, not a numerical one).
* Diagnostics: ``edge_share_mass`` = P^share(Z ∈ [c − 1, c]) is 1.49e-4 at (ν 4, c 10, s .1414) without a
  warning and 6.94e-3 at s .5657 with ``truncation_sensitive``; ``log_mgf_excess`` = ln M_Z(s) − s²/2 is
  9.285e-5 / 3.314e-2 (oracle ``edge_share_mass`` / ``log_mgf_excess`` computed in the test; rel 1e-6);
  "Q-model:law:t_trunc" validates; a_pre, rescale, tail_mass_cut are reported.

Sources: Phase 6 interface contract §0.3 DL3, DL6, §4.2 (truncated-t diagnostics), §4.4, Appendix A
"truncated-t prices, U9 table"; SPEC_GREEKS §7.3 U9.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.core.result import validate_measure
from dlab.distributions.laws import TruncatedStudentT
from dlab.distributions.pricing import law_price
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import distributions as OD

U9 = OD.GOLDENS["truncated-t prices, U9 table"].values
DIAG = OD.GOLDENS["labels and diagnostics"].values
K = np.array([100.0, 200.0, 400.0])


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


@pytest.mark.replication
@pytest.mark.parametrize("nu_c", ((3.0, 5.0), (3.0, 10.0), (3.0, 20.0), (4.0, 10.0)), ids=str)
def test_u9_table(nu_c):
    nu, c = nu_c
    got = law_price(100.0, K, 2.0, 0.0, 0.4, 0.0, "call", law=TruncatedStudentT(nu=nu, truncation_sd=c)).price
    orc = OD.TruncTZ(nu, c)
    ref = [OD.law_price_quad(orc, 100.0, k, 2.0, 0.0, 0.4, 0.0, "call") for k in K]
    assert_close(got, ref, atol=1e-9, label="vs oracle quadrature")
    assert_close(got, U9["u9_calls"][nu_c], atol=1e-7, label="stored U9 golden")


@pytest.mark.replication
def test_u9_bs_row_and_the_sensitivity():
    bs = [OD.bs(100.0, k, 2.0, 0.0, 0.4, 0.0) for k in K]
    assert_close(bs, U9["u9_bs"], atol=1e-7)
    p = {c: law_price(100.0, 400.0, 2.0, 0.0, 0.4, 0.0, law=TruncatedStudentT(nu=3.0, truncation_sd=c)).price
         for c in (5.0, 10.0, 20.0)}
    assert p[5.0] < p[10.0] < p[20.0]
    assert p[20.0] > 100.0 * bs[2]                        # the far wing is set by c, not by the data


def test_edge_share_mass_and_the_truncation_sensitive_flag():
    law = TruncatedStudentT(nu=4.0)
    orc = OD.TruncTZ(4.0)
    quiet = law_price(100.0, 110.0, 0.5, 0.03, 0.2, 0.01, law=law)
    s = 0.2 * math.sqrt(0.5)
    assert_close(quiet.diagnostics["edge_share_mass"], OD.edge_share_mass(orc, s), rtol=1e-6)
    assert_close(quiet.diagnostics["edge_share_mass"], DIAG["edge_share_mass"]["s0.1414"], rtol=1e-6)
    assert quiet.diagnostics["truncation_sensitive"] is False and "warnings" not in quiet.diagnostics
    loud = law_price(100.0, 200.0, 2.0, 0.0, 0.4, 0.0, law=law)
    s2 = 0.4 * math.sqrt(2.0)
    assert_close(loud.diagnostics["edge_share_mass"], OD.edge_share_mass(orc, s2), rtol=1e-6)
    assert_close(loud.diagnostics["edge_share_mass"], DIAG["edge_share_mass"]["s0.5657"], rtol=1e-6)
    assert loud.diagnostics["truncation_sensitive"] is True
    assert any(w.startswith("truncation_sensitive") for w in loud.diagnostics["warnings"])


def test_log_mgf_excess_and_truncated_t_diagnostics():
    law = TruncatedStudentT(nu=4.0)
    orc = OD.TruncTZ(4.0)
    for (T, sig), key in (((0.5, 0.2), "s0.1414"), ((2.0, 0.4), "s0.5657")):
        res = law_price(100.0, 110.0, T, 0.0, sig, 0.0, law=law)
        s = sig * math.sqrt(T)
        assert_close(res.diagnostics["log_mgf_excess"], OD.log_mgf_excess(orc, s), rtol=1e-6)
        assert_close(res.diagnostics["log_mgf_excess"], DIAG["log_mgf_excess"][key], rtol=1e-6)
    d = res.diagnostics
    assert validate_measure(res.measure) == "Q-model:law:t_trunc"
    assert_close([d["a_pre"], d["rescale"], d["tail_mass_cut"]], [law.a_pre, law.rescale, law.tail_mass_cut],
                 rtol=1e-15)
