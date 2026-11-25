"""Numbers quoted in ``docs/variance-swaps-reference.md`` state their market and match the goldens
(review R5-03, R5-04).

A quoted number is reproducible only with the parameters it was computed at. Two sentences are
checked against the ``_p5_oracle`` constants at the printed precision (S15: printed strings are
documentation, compared at half a unit in the last printed digit):

- §1 (VS-06, VS-15): the drift dependence quotes E[accumulator] (G28 cases 1, 3, 4 at σ_real 0.25,
  σ_I 0.2, S = K = 100, T 0.25, n 252, r = q = 0), not E[ΓS²], and names σ_real and n.
- §3 (HP-20, VS-14): the strip-spacing error +8.5e-4 at ΔK 5 and +2.0e-6 at ΔK 0.25 on [50, 200)
  is G13, the G11 market S 100, σ 20%, T 0.5, r 5%, q 2%; at r = q = 0 the first is +8.3e-4, so
  the sentence must name r and q.

The repository docs are not part of an installed dlab: the tests skip when the file is absent.

Sources: Phase 5 interface contract §5.2 (G28), §3.4 (G11, G13), §11 (VS.C17 reference doc), S15.
"""
from __future__ import annotations

import pathlib
import re

import numpy as np
import pytest

from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

DOC = pathlib.Path(__file__).resolve().parents[4] / "docs" / "variance-swaps-reference.md"
G28 = O.GOLDENS["G28"].values
G13 = O.GOLDENS["G13"].values

pytestmark = pytest.mark.skipif(not DOC.is_file(),
                                reason="docs/ is not part of an installed dlab")


def _flat(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def _printed_close(value: float, printed: str) -> None:
    mant = printed.lstrip("+").split("e")[0]
    decimals = len(mant.split(".")[1]) if "." in mant else 0
    exp = int(printed.split("e")[1]) if "e" in printed else 0
    assert_close(value, float(printed), atol=0.5 * 10.0 ** (exp - decimals) * (1 + 1e-9),
                 label=printed)


def _drift_sentence(doc: str) -> str:
    m = re.search(r"\*What has to be stated \(VS-06, VS-15\):\*(.*?)\n\n", doc, re.S)
    assert m, "the §1 drift paragraph is missing"
    return _flat(m.group(1))


def test_drift_dependence_quotes_e_accumulator_with_its_market():
    s = _drift_sentence(DOC.read_text(encoding="utf-8"))
    m = re.search(r"`E\[accumulator\]` is (\d\.\d+) at μ = 0 vs (\d\.\d+) / (\d\.\d+) at "
                  r"μ = \+0\.3 / −0\.3", s)
    assert m, s
    for printed, k in zip(m.groups(), (0, 2, 3)):
        _printed_close(G28["discrete"][k], printed)
    assert_close([O.HEDGE_CASES[k][:2] for k in (0, 2, 3)],
                 [(0.25, 0.0), (0.25, 0.3), (0.25, -0.3)], rtol=1e-15,
                 label="G28 cases 1, 3, 4: (σ_real, μ)")
    for must in ("σ_real 0.25", "σ_I 0.2", "S = K = 100", "T 0.25", "n 252", "r = q = 0"):
        assert must in s, (must, s)


def test_strip_spacing_error_quotes_g13_with_its_market():
    doc = _flat(DOC.read_text(encoding="utf-8"))
    m = re.search(r"coarse spacing biases it high at O\(ΔK²\)\*\* \((.*?): Figure 4, right\)", doc)
    assert m, "the §3 strip-error sentence is missing"
    s = m.group(1)
    nums = re.search(r"(\+\d\.\de-\d) at ΔK 5 down to (\+\d\.\de-\d) at ΔK 0\.25 on \[50, 200\)", s)
    assert nums, s
    dk = list(G13["dK"])
    _printed_close(G13["strip_minus_sigma2"][dk.index(5.0)], nums.group(1))
    _printed_close(G13["strip_minus_sigma2"][dk.index(0.25)], nums.group(2))
    g11 = O.G11
    assert_close([g11[k] for k in ("S", "sigma", "T", "r", "q")], [100.0, 0.2, 0.5, 0.05, 0.02],
                 rtol=1e-15, label="G11 market")
    for must in ("S 100", "σ 20%", "T 0.5", "r 5%", "q 2%"):
        assert must in s, (must, s)
    # at r = q = 0 the ΔK 5 error is +8.3e-4: the market is not optional
    r0 = O.bs_strip(np.arange(50.0, 200.0, 5.0), 100.0, 0.5, 0.0, 0.0, 0.2)[0] - 0.04
    assert abs(r0 - float(nums.group(1))) > 1.5e-5
