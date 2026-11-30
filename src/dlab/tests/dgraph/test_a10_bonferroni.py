"""The A10 KS pass rule is p > α/m with m = 28 (contract §0.3 DG2, §9.2 DG-G2; review R5-DG-01).

At the test seeds every KS p-value is far above α = 1e-3, so ``passed == (p > α/28)`` cannot tell the
Bonferroni rule from the uncorrected ``p > α``. These tests put p strictly between α/28 and α, where the two rules
disagree:

* stream: edge 14 at n 2e4, seed ``KS_SEED`` and α = 0.5; the oracle (own numpy draws, scipy target CDF) gives
  p ≈ 0.30, inside (0.5/28, 0.5), so the Bonferroni rule passes and ``p > α`` would fail;
* controlled p: ``sampling._ks_test`` patched to return a fixed p on both sides of α/28 (and of α), for a
  one-statement edge, for both statements of edge 26, and for the edge-39 printed-form control.

Golden source: the contract threshold α/28 and ``dlab.tests._p8_oracle.dgraph`` (never the code under test).

Sources: Phase 8 interface contract §0.3 DG2, §9.2 DG-G2; ERRATA GV-31, GV-32.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.distributions import sampling as S
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import dgraph as O

M = 28


def _patch_p(monkeypatch, p: float) -> None:
    monkeypatch.setattr(S, "_ks_test", lambda sample, cdf: (0.01, p))


def test_stream_p_between_alpha_over_m_and_alpha_passes():
    alpha = 0.5
    _, p_ref = O.ks_statement("14", 20_000, np.random.default_rng(O.KS_SEED))
    assert alpha / M < p_ref < alpha                 # the test discriminates the two rules at this seed
    v = S.verify_edge(14, n=20_000, seed=O.KS_SEED, alpha=alpha)
    assert_close(v.p_value, p_ref, rtol=1e-9)
    assert_close(v.threshold, alpha / M, rtol=1e-15)
    assert v.m_bonferroni == M
    assert v.passed is True


@pytest.mark.parametrize("p, expected", [
    (5e-4, True),          # α/28 = 3.571e-5 < p < α = 1e-3: Bonferroni passes, uncorrected rule would fail
    (3.6e-5, True),        # just above α/28
    (3.5e-5, False),       # just below α/28
    (1e-6, False),
])
def test_controlled_p_against_the_bonferroni_threshold(monkeypatch, p, expected):
    _patch_p(monkeypatch, p)
    v = S.verify_edge(14, n=1000, seed=1, alpha=1e-3)
    assert v.p_value == pytest.approx(p, rel=1e-15)
    assert v.passed is expected


@pytest.mark.parametrize("p, expected", [(5e-4, True), (1e-5, False)])
def test_edge26_both_statements_use_the_bonferroni_threshold(monkeypatch, p, expected):
    _patch_p(monkeypatch, p)
    v = S.verify_edge(26, n=1000, seed=1, alpha=1e-3)
    assert [s.passed for s in v.sub_verdicts] == [expected, expected]
    assert v.passed is expected


@pytest.mark.parametrize("p, expected", [(5e-4, True), (1e-5, False)])
def test_edge39_printed_form_flag_uses_the_bonferroni_threshold(monkeypatch, p, expected):
    _patch_p(monkeypatch, p)
    v = S.verify_edge(39, n=1000, seed=1, alpha=1e-3)
    assert v.diagnostics["printed_form"]["passed"] is expected
    assert v.passed is expected
