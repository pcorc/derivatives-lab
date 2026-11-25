"""CBOE VIX white-paper worked example (data-gated; contract §3.4 last row, §1.5, §13; runbook
docs/runbooks/phase5_data_gated.md §1; catalog HP.C10, VS.C04; ERRATA HP-09, VS-02, VS-03, VS-14).

``test_cboe_vix_white_paper_worked_example`` skips until a transcribed fixture
``fixtures/cboe_vix_white_paper_<edition-date>.json`` (layout: runbook §1) exists. The harness feeds
the paper's own T (minutes / 525,600), R (as DF = e^{-R T}), F and strike list to
``mfiv_from_prices`` and compares, per term, the per-strike contributions and sigma^2 within half
a unit in the last printed digit, then the 30-day VIX (``interpolate_total_variance`` at 30/365,
VIX = 100 sqrt(.)) within 0.005 index points (owner to confirm these tolerances, runbook §1).
Note: the paper's contribution column is dK/K^2 e^{RT} Q(K) (without the 2/T factor), so the
harness compares ``contributions * T / 2``.

``test_harness_on_synthetic_fixture`` runs the same harness on a fixture written from the
``_p5_oracle`` strip (printed to 5 significant digits), so the data-gated path is exercised.
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from dlab import measures
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

FIXTURES = Path(__file__).with_name("fixtures")
MINUTES_PER_YEAR = 525_600.0            # CBOE: minutes / 525,600 = ACT/365F year fraction
THIRTY_DAYS = 30.0 / 365.0


def _half_unit(printed) -> float:
    """Half a unit in the last printed digit of a transcribed number (string or float)."""
    text = str(printed).strip().lower()
    mantissa, _, exponent = text.partition("e")
    decimals = len(mantissa.partition(".")[2])
    return 0.5 * 10.0 ** (-decimals + (int(exponent) if exponent else 0))


def _term(term):
    T = float(term["minutes_to_settlement"]) / MINUTES_PER_YEAR
    DF = math.exp(-float(term["R"]) * T)
    K = np.asarray([float(k) for k in term["strikes"]])
    kind = np.asarray(term["option_type"])
    mid = np.asarray([float(m) for m in term["mid"]])
    C = np.where((kind == "call") | (kind == "avg"), mid, np.nan)
    P = np.where((kind == "put") | (kind == "avg"), mid, np.nan)
    return measures.mfiv_from_prices(K, C, P, T=T, F=float(term["F"]), DF=DF), T


def _term_structure(results, taus):
    iv = np.array([r.implied_variance for r in results])
    units = {k: "see MFIVResult.units" for k in ("tau", "implied_variance", "total_variance",
                                                 "status", "results")}
    return measures.MFIVTermStructure(
        tau=np.asarray(taus), implied_variance=iv, total_variance=iv * np.asarray(taus),
        status=np.array(["ok"] * len(results)), results=tuple(results),
        measures={"implied_variance": ("Q-model-free",), "total_variance": ("Q-model-free",)},
        units=units, diagnostics={"source": "CBOE worked example fixture"})


def check_worked_example(fx) -> None:
    results, taus = [], []
    for term in fx["terms"]:
        res, T = _term(term)
        assert_close(res.K0, float(term["K0"]), rtol=1e-15, label=f"{term['label']} K0")
        printed = term["contribution"]
        # half a unit in the last printed digit; the 1e-9 relative slack only absorbs the binary
        # representation of the printed decimal
        tol = np.array([_half_unit(p) for p in printed]) * (1.0 + 1e-9)
        got = res.contributions * T / 2.0
        assert np.all(np.abs(got - np.array([float(p) for p in printed])) <= tol), term["label"]
        assert (abs(res.strip_variance - float(term["sigma2"]))
                <= _half_unit(term["sigma2"]) * (1.0 + 1e-9)), term["label"]
        results.append(res)
        taus.append(T)
    ts = _term_structure(results, taus)
    vix = 100.0 * math.sqrt(measures.interpolate_total_variance(ts, THIRTY_DAYS))
    assert abs(vix - float(fx["vix"])) <= 0.005


def _synthetic_fixture():
    """Two terms (25 and 32 days) priced by the oracle's BSM and stripped by the oracle; numbers
    printed to 5 significant digits (the paper prints about 7)."""
    S, r, q, sig = 100.0, 0.02, 0.0, 0.2
    terms, exact = [], []
    for label, minutes in (("near", 25 * 1440.0), ("next", 32 * 1440.0)):
        T = minutes / MINUTES_PER_YEAR
        F = S * math.exp((r - q) * T)
        K = np.arange(60.0, 141.0, 2.5)
        C, P = O.bs(S, K, T, r, sig, q, "call"), O.bs(S, K, T, r, sig, q, "put")
        parts = O.strip_parts(K, C, P, F, T, DF=math.exp(-r * T))
        kind = np.where(K < parts["K0"], "put", np.where(K > parts["K0"], "call", "avg"))
        terms.append({
            "label": label, "minutes_to_settlement": minutes, "R": r, "F": repr(F), "K0": parts["K0"],
            "strikes": K.tolist(), "option_type": kind.tolist(),
            "mid": [repr(float(x)) for x in parts["Q"]],
            "contribution": [f"{c * T / 2.0:.4e}" for c in parts["contributions"]],
            "sigma2": f"{parts['var']:.4e}"})
        exact.append(parts["var"])
    t1, t2 = (t["minutes_to_settlement"] / MINUTES_PER_YEAR for t in terms)
    v1, v2 = exact                       # the print is rounded from the unrounded oracle values
    w1 = (t2 - THIRTY_DAYS) / (t2 - t1)
    vix = 100.0 * math.sqrt((w1 * v1 * t1 + (1.0 - w1) * v2 * t2) / THIRTY_DAYS)
    return {"provenance": {"title": "synthetic (oracle BSM)", "edition": "none"}, "terms": terms,
            "vix": f"{vix:.2f}"}


def test_harness_on_synthetic_fixture():
    check_worked_example(json.loads(json.dumps(_synthetic_fixture())))


def test_cboe_vix_white_paper_worked_example():
    """Data-gated: the CBOE VIX white paper's worked example (near/next term sigma^2 and the 30-day
    VIX print). See docs/runbooks/phase5_data_gated.md §1 for fetching and transcribing the paper."""
    files = sorted(FIXTURES.glob("cboe_vix_white_paper_*.json")) if FIXTURES.is_dir() else []
    if not files:
        pytest.skip("data-gated: no CBOE VIX white-paper fixture "
                    "(src/dlab/tests/measures/fixtures/cboe_vix_white_paper_<edition>.json); see "
                    "docs/runbooks/phase5_data_gated.md §1 (contract §1.5, §13)")
    for path in files:
        check_worked_example(json.loads(path.read_text()))
