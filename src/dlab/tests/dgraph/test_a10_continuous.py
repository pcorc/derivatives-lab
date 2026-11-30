"""A10 continuous edges by one-sample KS (contract §9.2 DG-G2; ERRATA GV-32).

27 continuous transform / special / closure edges, 28 statements (26a mean of 5 Cauchys, 26b 1/X). Each
statement passes at p > α/m, α = 1e-3, m = 28 (Bonferroni over the statements); D and the raw p are recorded,
never pinned (they depend on the numpy stream). Golden source: ``dlab.tests._p8_oracle.dgraph`` (own numpy
Generator samplers and scipy target CDFs): on the same child stream the oracle's statement gives the same D (the
library draws the same numpy methods in the same order), which pins the stream contract of DG2
(``make_rng(seed)[0].spawn(44)``, child i for edge i + 1; edge 26 split by ``.spawn(2)``).

Non-slow: 5 edges at n 2e4 and the stream check of every statement at n 2000; slow: the full graph at n 1e5,
seed 20261129, on both venvs.

Sources: SPEC_GREEKS §4.1, §6 A10; Phase 8 interface contract §0.1 R3, §0.3 DG2, §9.2 DG-G2; ERRATA GV-31,
GV-32.
"""
from __future__ import annotations

import time

import numpy as np
import pytest

from dlab.distributions import sampling as S
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import dgraph as O

ALPHA = 1e-3
THRESHOLD = ALPHA / O.BONFERRONI_M
FIVE = (14, 22, 26, 36, 43)


def _oracle_edge(eid: int, n: int, gen: np.random.Generator) -> list[tuple[str, float, float]]:
    stmts = [s for s in O.KS_STATEMENTS if int(s.rstrip("ab")) == eid]
    gens = gen.spawn(len(stmts)) if len(stmts) > 1 else [gen]
    return [(s, *O.ks_statement(s, n, g)) for s, g in zip(stmts, gens)]


@pytest.mark.parametrize("eid", FIVE)
def test_five_edges_pass_at_n_2e4_and_match_the_oracle_stream(eid):
    v = S.verify_edge(eid, n=20_000, seed=O.KS_SEED, alpha=ALPHA)
    ref = _oracle_edge(eid, 20_000, np.random.default_rng(O.KS_SEED))
    subs = v.sub_verdicts or (v,)
    assert [s.statement for s in subs] == [r[0] for r in ref]
    for s, (_, D, p) in zip(subs, ref):
        assert_close(s.statistic, D, rtol=1e-12)
        assert_close(s.p_value, p, rtol=1e-9, atol=1e-300)
        assert s.passed == (s.p_value > THRESHOLD)
        assert s.p_value > THRESHOLD                        # a correct edge passes at this seed
    assert v.passed and v.method == "ks" and v.m_bonferroni == 28
    assert_close(v.threshold, THRESHOLD, rtol=1e-15)
    assert v.n == 20_000 and v.seed == O.KS_SEED


def test_edge26_has_two_sub_verdicts_and_reports_the_lowest_p():
    v = S.verify_edge(26, n=20_000, seed=3)
    assert [s.statement for s in v.sub_verdicts] == ["26a", "26b"]
    worst = min(v.sub_verdicts, key=lambda s: s.p_value)
    assert_close(v.p_value, worst.p_value, rtol=1e-15)
    assert v.passed == all(s.passed for s in v.sub_verdicts)


def test_verify_graph_streams_are_the_documented_children():
    seed, n = 11, 2000
    t = time.perf_counter()
    verdicts = S.verify_graph(n=n, seed=seed)
    elapsed = time.perf_counter() - t
    assert [v.edge_id for v in verdicts] == list(range(1, 45))
    children = np.random.default_rng(seed).spawn(44)
    for v in verdicts:
        if v.method != "ks":
            assert v.seed is None
            continue
        ref = _oracle_edge(v.edge_id, n, children[v.edge_id - 1])
        subs = v.sub_verdicts or (v,)
        for s, (_, D, _p) in zip(subs, ref):
            assert_close(s.statistic, D, rtol=1e-12)
        assert v.seed == seed and v.diagnostics["root_seed"] == seed
        assert v.diagnostics["child_index"] == v.edge_id - 1
    assert elapsed < 60.0


def test_seed_policy_r3():
    a = S.verify_edge(22, n=1000, seed=5)
    b = S.verify_edge(22, n=1000, seed=5)
    assert_close(a.statistic, b.statistic, rtol=1e-15)
    c = S.verify_edge(22, n=1000, seed=None)
    assert isinstance(c.seed, int)
    d = S.verify_edge(22, n=1000, seed=c.seed)
    assert_close(c.statistic, d.statistic, rtol=1e-15)                 # seed=diagnostics replays
    g = S.verify_edge(22, n=1000, seed=np.random.default_rng(5))
    assert g.seed == "generator"
    assert_close(g.statistic, a.statistic, rtol=1e-15)


@pytest.mark.slow
def test_dg_g2_full_graph_all_28_statements_pass():
    t = time.perf_counter()
    verdicts = S.verify_graph(n=100_000, seed=O.KS_SEED, alpha=ALPHA)
    elapsed = time.perf_counter() - t
    assert all(v.passed for v in verdicts), [(v.edge_id, v.statistic, v.p_value) for v in verdicts if not v.passed]
    stmts = [s for v in verdicts if v.method == "ks" for s in (v.sub_verdicts or (v,))]
    assert len(stmts) == 28
    for s in stmts:
        assert s.p_value > THRESHOLD and 0.0 < s.statistic < 0.01      # recorded, not pinned
    print("DG-G2 (n 1e5, seed 20261129): " + ", ".join(f"{s.statement} D {s.statistic:.5f} p {s.p_value:.4f}"
                                                       for s in stmts) + f"; {elapsed:.2f} s")
