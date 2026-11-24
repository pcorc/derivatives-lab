"""OptionChainSnapshot.matched_pairs (Phase 3 contract §1.5; used by exposure.quality, §5).

The public pairing is the one parity code path: call/put rows at the same (tau, K), restricted by
an optional boolean mask, sorted by (tau, K). ``finite_only=True`` (default) keeps pairs whose two
mids are finite (the legacy ``_matched_pairs``, which is kept); ``finite_only=False`` also returns
pairs with a NaN mid. The reference below is an independent brute-force double loop.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.data import OptionChainSnapshot

ASOF = "2026-11-20T21:00:00Z"
NAN = np.nan
#            0      1      2      3      4      5      6      7      8      9
TAU = [1.0, 0.5, 0.5, 1.0, 0.5, 0.5, 1.0, 0.5, 1.0, 1.0]
K = [100.0, 100.0, 100.0, 100.0, 110.0, 90.0, 90.0, 110.0, 110.0, 120.0]
RIGHT = ["call", "put", "call", "put", "call", "call", "call", "put", "put", "put"]
BID = [5.0, 2.0, 3.0, 4.0, 1.0, 11.0, 13.0, NAN, 12.0, 20.0]
ASK = [5.4, 2.2, 3.3, 4.4, 1.2, 11.5, 13.5, 9.9, 12.4, 20.5]


def _chain(**over):
    kw = dict(r=0.01, q=0.0)
    kw.update(over)
    return OptionChainSnapshot(ASOF, "U", 100.0, TAU, K, RIGHT, BID, ASK, **kw)


def _brute(chain, mask=None, finite_only=True):
    n = chain.n
    m = np.ones(n, bool) if mask is None else np.asarray(mask)
    pairs = []
    for i in range(n):
        for j in range(n):
            if not (m[i] and m[j] and chain.right[i] == "call" and chain.right[j] == "put"):
                continue
            if chain.tau[i] != chain.tau[j] or chain.K[i] != chain.K[j]:
                continue
            if finite_only and not (np.isfinite(chain.mid[i]) and np.isfinite(chain.mid[j])):
                continue
            pairs.append((float(chain.tau[i]), float(chain.K[i]), i, j))
    pairs.sort()
    return [p[2] for p in pairs], [p[3] for p in pairs]


def test_matched_pairs_finite_only_matches_brute_force_and_the_private_helper():
    c = _chain()
    ci, pi = c.matched_pairs()
    assert (ci.tolist(), pi.tolist()) == _brute(c)
    assert (ci.tolist(), pi.tolist()) == ([2, 0], [1, 3])          # (0.5,100), (1.0,100)
    old_c, old_p = c._matched_pairs(None)                          # kept for parity_forward
    assert (old_c.tolist(), old_p.tolist()) == (ci.tolist(), pi.tolist())


def test_matched_pairs_can_include_pairs_with_a_nan_mid():
    c = _chain()
    ci, pi = c.matched_pairs(finite_only=False)
    assert (ci.tolist(), pi.tolist()) == _brute(c, finite_only=False)
    assert (ci.tolist(), pi.tolist()) == ([2, 4, 0], [1, 7, 3])
    assert np.isnan(c.mid[pi[1]])


def test_matched_pairs_mask_restricts_both_legs():
    c = _chain()
    mask = np.ones(c.n, bool)
    mask[3] = False                                     # drop the (1.0, 100) put
    for fo in (True, False):
        ci, pi = c.matched_pairs(mask, finite_only=fo)
        assert (ci.tolist(), pi.tolist()) == _brute(c, mask, finite_only=fo)
    assert c.matched_pairs(mask)[0].tolist() == [2]


def test_matched_pairs_returns_integer_index_arrays():
    c = _chain()
    for arr in c.matched_pairs():
        assert isinstance(arr, np.ndarray) and arr.dtype.kind == "i" and arr.ndim == 1
    empty = OptionChainSnapshot(ASOF, "U", 100.0, [], [], [], [], [], r=0.01, q=0.0)
    ci, pi = empty.matched_pairs(finite_only=False)
    assert ci.shape == pi.shape == (0,) and ci.dtype.kind == "i"


def test_matched_pairs_with_explicit_nan_mid_and_finite_quotes():
    mid = [5.2, 2.1, NAN, 4.2, 1.1, 11.2, 13.2, 9.0, 12.2, 20.2]
    c = _chain(mid=mid)            # the (0.5,100) call mid is NaN; the (0.5,110) put mid is 9.0
    ci, pi = c.matched_pairs()
    assert (ci.tolist(), pi.tolist()) == _brute(c) == ([4, 0], [7, 3])
    assert c.matched_pairs(finite_only=False)[0].tolist() == [2, 4, 0]


@pytest.mark.parametrize("mask", [np.ones(3, bool), np.ones(10), np.ones((2, 5), bool)])
def test_matched_pairs_rejects_a_bad_mask(mask):
    with pytest.raises(ValueError, match="mask"):
        _chain().matched_pairs(mask)
