"""QuoteSet construction (contract §3.1, §3.2 "QuoteSet" row; CH2 drops; SF5 weights). Gate G2a covers
``from_arrays`` and ``select``; ``from_surface`` lands with the surface (G1a) and is tested in G2."""
from __future__ import annotations

import numpy as np
import pytest

from dlab.calibration.least_squares import QuoteSet, WEIGHT_KINDS
from dlab.core.result import validate_measure
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import calib as oc
from dlab.tests.calibration._oracle_b2 import toy_quotes


def _qs(weights="vega", **over):
    d, iv = toy_quotes()
    kw = dict(tau=d.tau, K=d.K, F=d.F, DF=d.DF, right=np.where(d.call, "call", "put"), iv=iv, S=d.S,
              weights=weights)
    kw.update(over)
    return QuoteSet.from_arrays(**kw), d, iv


def test_from_arrays_fields_and_vega_weights_match_the_oracle():
    q, d, iv = _qs()
    assert q.n == d.n and q.n_slices == 3
    assert_close(q.taus, [0.25, 0.5, 1.0], rtol=1e-15)
    assert np.array_equal(q.slice_id, np.searchsorted(q.taus, d.tau))
    vega = oc.black_vega(d.F, d.K, d.tau, iv, d.DF)
    assert_close(q.vega, vega, rtol=1e-13)
    assert_close(q.weight, vega / vega.sum(), rtol=1e-13)
    assert_close(q.weight.sum(), 1.0, rtol=1e-14)
    assert q.weights_kind == "vega" and isinstance(q.S, float)
    assert q.asof is None and q.snapshot_id is None and q.underlying is None


def test_unit_and_spread_weights():
    q, d, _ = _qs("unit")
    assert_close(q.weight, np.full(d.n, 1.0 / d.n), rtol=1e-15)
    h = np.linspace(0.001, 0.004, d.n)
    q, _, _ = _qs("spread", iv_half_spread=h)
    assert_close(q.weight, (1 / h**2) / np.sum(1 / h**2), rtol=1e-13)
    with pytest.raises(ValueError, match="weights"):
        _qs("spread")                      # no half spreads
    with pytest.raises(ValueError, match="weights"):
        _qs("equal")
    assert WEIGHT_KINDS == ("vega", "unit", "spread")


def test_arrays_are_read_only_and_labels_validate():
    q, _, _ = _qs()
    for name in ("tau", "K", "F", "DF", "right", "iv", "vega", "weight", "iv_half_spread", "slice_id", "taus"):
        arr = getattr(q, name)
        assert not arr.flags.writeable, name
    with pytest.raises((AttributeError, TypeError)):
        q.S = 1.0
    with pytest.raises(TypeError):
        q.measures["iv"] = ("Q",)
    assert q.measures["iv"] == ("traded",) and q.measures["vega"] == ("traded",)
    for labels in q.measures.values():
        for lab in labels:
            validate_measure(lab)


def test_two_forwards_or_discount_factors_for_one_tau_are_refused():
    _, d, _ = _qs()
    F = np.array(d.F, copy=True)
    F[1] *= 1.01
    with pytest.raises(ValueError, match="F"):
        _qs(F=F)
    DF = np.array(d.DF, copy=True)
    DF[2] *= 0.999
    with pytest.raises(ValueError, match="DF"):
        _qs(DF=DF)


def test_nan_iv_is_dropped_and_counted():
    _, d, iv = _qs()
    iv = np.array(iv, copy=True)
    iv[[0, 5]] = np.nan
    q, _, _ = _qs(iv=iv)
    assert q.n == d.n - 2
    assert q.diagnostics["dropped_quote_counts"]["nan_iv"] == 2
    assert q.diagnostics["n_input"] == d.n
    assert np.isfinite(q.iv).all()


@pytest.mark.parametrize("name", ["tau", "K", "F", "DF", "iv"])
def test_inf_raises_naming_the_argument(name):
    _, d, iv = _qs()
    arr = {"tau": d.tau, "K": d.K, "F": d.F, "DF": d.DF, "iv": iv}[name]
    bad = np.array(arr, copy=True)
    bad[3] = np.inf
    with pytest.raises(ValueError, match=name):
        _qs(**{name: bad})


@pytest.mark.parametrize("name", ["tau", "K", "F", "DF"])
def test_nan_or_nonpositive_contract_inputs_raise(name):
    _, d, _ = _qs()
    arr = {"tau": d.tau, "K": d.K, "F": d.F, "DF": d.DF}[name]
    for v in (np.nan, 0.0, -1.0):
        bad = np.array(arr, copy=True)
        bad[0] = v
        with pytest.raises(ValueError, match=name):
            _qs(**{name: bad})


def test_other_validation():
    with pytest.raises(ValueError, match="right"):
        _qs(right="straddle")
    with pytest.raises(ValueError, match="S"):
        _qs(S=-1.0)
    with pytest.raises(ValueError, match="S"):
        _qs(S=True)
    _, _, iv = _qs()
    with pytest.raises(ValueError, match="iv"):
        _qs(iv=np.full(iv.shape, np.nan))
    with pytest.raises(ValueError, match="iv"):
        _qs(iv=-iv)
    with pytest.raises(ValueError, match="asof"):
        _qs(asof="2026-01-02")             # date only


def test_asof_and_ids_are_carried():
    q, _, _ = _qs(asof="2026-01-02T21:00:00Z", underlying="SYN", snapshot_id="sha256:0123456789abcdef")
    assert q.asof == np.datetime64("2026-01-02T21:00:00", "us")
    assert q.underlying == "SYN" and q.snapshot_id == "sha256:0123456789abcdef"


def test_select_keeps_slice_order_and_renormalizes():
    q, d, iv = _qs()
    s = q.select([2, 0])
    assert_close(s.taus, [0.25, 1.0], rtol=1e-15)
    assert s.n_slices == 2 and s.n == 26
    m = np.isin(d.tau, [0.25, 1.0])
    vega = oc.black_vega(d.F[m], d.K[m], d.tau[m], iv[m], d.DF[m])
    assert_close(s.weight, vega / vega.sum(), rtol=1e-13)
    assert_close(s.K, d.K[m], rtol=1e-15)
    one = q.select([1])
    assert one.n_slices == 1 and one.n == 13
    assert_close(one.weight.sum(), 1.0, rtol=1e-14)
    for bad in ([3], [0, 0], [], [-1], [0.5]):
        with pytest.raises(ValueError, match="slice_ids"):
            q.select(bad)


# --------------------------------------------------------------------------------------------- #
# from_surface (G2; needs the surface, G1a)
# --------------------------------------------------------------------------------------------- #
def _surface():
    """A two-expiry BS chain (data.synthetic.bs_chain, a Phase 2 API) whose deep wings solve as low-vega
    nodes (vega <= 1e-6 S): τ .05 has six such nodes, τ .5 one."""
    from dlab.data.synthetic import bs_chain
    from dlab.vol.surface import build_surface
    K = np.array([40.0, 60.0, 80.0, 90.0, 100.0, 110.0, 120.0, 150.0, 190.0])
    snap = bs_chain(100.0, 0.03, 0.01, 0.2, [0.05, 0.5], K)
    return build_surface(snap), snap


def test_from_surface_drops_low_vega_nodes_unless_asked_and_carries_provenance():
    surf, snap = _surface()
    use = np.concatenate([np.asarray(s.use_in_fit, bool) for s in surf.slices])
    n_low = int((~use).sum())
    assert n_low > 0                                       # the design does exercise the rule
    q = QuoteSet.from_surface(surf)
    assert q.n == int(use.sum()) and q.n_slices == 2
    assert q.diagnostics["dropped_quote_counts"]["low_vega"] == n_low
    assert q.weights_kind == surf.weights == "vega"
    assert q.asof == surf.asof and q.underlying == surf.underlying == "SYN"
    assert q.snapshot_id == surf.snapshot_id and q.snapshot_id.startswith("sha256:")
    # F, DF and the quotes come from the "ok" slices' nodes
    for j, s in enumerate(surf.slices):
        sel = q.slice_id == j
        u = np.asarray(s.use_in_fit, bool)
        assert_close(q.K[sel], np.asarray(s.K)[u], rtol=1e-15)
        assert_close(q.iv[sel], np.asarray(s.iv)[u], rtol=1e-15)
        assert_close(q.F[sel], s.F, rtol=1e-15)
        assert_close(q.DF[sel], s.DF, rtol=1e-15)
        assert np.all(q.right[sel] == np.asarray(s.right)[u])
    # the slice labels are carried (parity F "Q-model-free", snapshot DF "Q")
    assert q.measures["F"] == surf.slices[0].measures["F"] == ("Q-model-free",)
    assert q.measures["DF"] == surf.slices[0].measures["DF"] == ("Q",)
    for labs in q.measures.values():
        for lab in labs:
            validate_measure(lab)
    every = QuoteSet.from_surface(surf, include_low_vega=True)
    assert every.n == use.size
    assert every.diagnostics["dropped_quote_counts"]["low_vega"] == 0
    # vega weights recomputed over the kept nodes (oracle Black vega at the node IV, SF5)
    vega = oc.black_vega(q.F, q.K, q.tau, q.iv, q.DF)
    assert_close(q.weight, vega / vega.sum(), rtol=1e-12)


def test_from_surface_taus_selection_and_validation():
    surf, _ = _surface()
    q = QuoteSet.from_surface(surf, taus=[0.5])
    assert q.n_slices == 1
    assert_close(q.taus, [0.5], rtol=1e-15)
    assert q.n == int(np.asarray(surf.slices[1].use_in_fit).sum())
    with pytest.raises(ValueError, match="taus"):
        QuoteSet.from_surface(surf, taus=[0.3])
    with pytest.raises(ValueError, match="include_low_vega"):
        QuoteSet.from_surface(surf, include_low_vega=1)



def test_from_arrays_scalar_rule_matches_the_docstring():
    """R2-CAL-5: tau sets the quote count and must be 1-D (a scalar tau raises naming tau); K, F, DF, iv,
    iv_half_spread and right broadcast from scalars. The docstring says exactly that."""
    K = np.linspace(80.0, 120.0, 11)
    with pytest.raises(ValueError, match="tau"):
        QuoteSet.from_arrays(tau=0.5, K=K, F=100.0, DF=0.99, right="call", iv=np.full(11, 0.2), S=100.0,
                             weights="unit")
    q = QuoteSet.from_arrays(tau=np.full(11, 0.5), K=K, F=100.0, DF=0.99, right="call", iv=0.2, S=100.0,
                             weights="unit", iv_half_spread=0.01)
    assert q.n == 11 and q.F.shape == (11,) and q.iv.shape == (11,) and q.right.shape == (11,)
    doc = " ".join(QuoteSet.from_arrays.__doc__.split())
    assert "scalars broadcast)" not in doc
    assert "tau must be a 1-D array" in doc
