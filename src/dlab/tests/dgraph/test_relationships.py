"""The 44-edge relationship table and graph object (contract §9.1, §9.2 DG-G1, DG-G13 part; ERRATA GV-13,
GV-31, GV-32).

Golden source: ``dlab.tests._p8_oracle.dgraph`` (the spec §4.1 edge table as (id, source, target, type), the
type counts, degrees with self-loops counted twice, the per-edge GV-32 method and the 28 KS statements with
their scipy target CDFs), compared element by element.

Sources: SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §4.1, §6 A10; Phase 8 interface contract §0.3 DG1, DG2, §9.1;
specs/COMPONENT_CATALOG.md GV.C16; ERRATA GV-13, GV-31, GV-32.
"""
from __future__ import annotations

import ast
import pathlib

import numpy as np
import pytest

from dlab.distributions import relationships as R
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import dgraph as O

SRC = pathlib.Path(R.__file__).resolve().parent


def test_edge_table_equals_the_spec_table():
    assert tuple((e.id, e.source, e.target, e.type) for e in R.EDGES) == O.EDGES
    assert [e.id for e in R.EDGES] == list(range(1, 45))


def test_dg_g1_counts_and_degrees():
    g = R.relationship_graph()
    assert len(g.nodes) == 21 and len(g.edges) == 44
    assert dict(g.type_counts) == O.type_counts() == {"transform": 17, "special": 10, "limit": 10, "closure": 7}
    assert dict(g.degree) == O.degree()
    assert (g.degree["Exponential"], g.degree["Normal"], g.degree["ChiSquared"]) == (12, 10, 8)
    assert tuple(e.id for e in g.edges if e.self_loop) == O.self_loops()
    assert sum(1 for e in g.edges if e.self_loop) == 7


def test_methods_follow_gv32():
    for e in R.EDGES:
        assert e.method == O.edge_method(e.id), e.id
    g = R.relationship_graph()
    assert dict(g.methods) == {"ks": 27, "exact_pmf": 7, "exact_limit": 10}


def test_ks_statements_28_over_27_edges():
    assert tuple(R.KS_STATEMENTS) == O.KS_STATEMENTS
    assert len(R.KS_STATEMENTS) == 28 == O.BONFERRONI_M
    assert tuple(s for e in R.EDGES for s in e.ks_statements) == O.KS_STATEMENTS
    assert R.EDGES[25].ks_statements == ("26a", "26b")
    assert all(R.KS_STATEMENTS[s].edge_id == int(s.rstrip("ab")) for s in R.KS_STATEMENTS)


@pytest.mark.parametrize("st", O.KS_STATEMENTS)
def test_ks_target_cdfs_equal_the_oracle(st):
    x = np.concatenate([np.linspace(-6.0, 6.0, 49), np.linspace(0.01, 40.0, 41)])
    assert_close(R.KS_STATEMENTS[st].target_cdf()(x), O.ks_target_cdf(st)(x), rtol=1e-12, atol=1e-15)


def test_scale_convention_and_edge39_correction():
    assert R.KS_SCALE == O.KS_LAM == 2.0 and R.KS_SCALE != 1.0        # λ ≠ 1 (GV-31)
    e39 = R.EDGES[38]
    assert (e39.source, e39.target) == ("Exponential", "Uniform")
    assert e39.statement == "e^{−X/λ}" and e39.printed_statement == "e^{−λX}"
    assert "GV-31" in e39.convention_note
    assert "shift" in R.EDGES[1].convention_note                       # edge 2: trials / failures


def test_ladder_is_built_as_powers_of_ten_and_edge7_uses_n_equal_10k():
    assert R.DEFAULT_LADDER == (10, 100, 1000)
    assert tuple(R.limit_parameter(7, k) for k in R.DEFAULT_LADDER) == O.LIMIT_LADDER[7]
    for e in O.LIMIT_EDGES:
        if e != 7:
            assert tuple(R.limit_parameter(e, k) for k in R.DEFAULT_LADDER) == O.LIMIT_LADDER[e]


def test_graph_object_queries_and_read_only_fields():
    g = R.relationship_graph()
    assert g.measure is None
    expo = g.edges_of("Exponential")
    assert [e.id for e in expo] == sorted(e.id for e in R.EDGES if "Exponential" in (e.source, e.target))
    assert g.edge(39) is R.EDGES[38]
    for name in ("nodes", "degree", "type_counts", "methods"):
        with pytest.raises(TypeError):
            getattr(g, name)["x"] = 1
    with pytest.raises(Exception):
        g.edges = ()                                                     # type: ignore[misc]


def test_edgespec_is_a_hashable_value_type():
    a = R.EDGES[0]
    assert a == R.relationship_graph().edge(1) and hash(a) == hash(R.EDGES[0])
    assert a.params == {"m": 3, "p": 0.3}


def test_module_imports_no_banned_package_at_any_level():
    banned = ("dlab.volforecast", "dlab.econometrics", "dlab.roughvol", "networkx")
    for mod in ("catalog.py", "relationships.py", "sampling.py"):
        tree = ast.parse((SRC / mod).read_text(encoding="utf-8"))
        names = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    base = "dlab.distributions." + base if base else "dlab.distributions"
                names.append(base)
        assert not [n for n in names if n.startswith(banned)], (mod, names)
