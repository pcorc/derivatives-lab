"""Input policy of the graph modules (contract §0.2 D-inf, bools refused, ValueError naming the argument;
§0.5 measure-free graph objects). Message patterns are anchored (``^<argument>\b``) so that an error naming
the wrong argument cannot match (a bare one-letter pattern such as "n" matches almost any message).

Sources: Phase 8 interface contract §0.2, §0.5, §9.1; AGENTS.md "no silent failure".
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.distributions import relationships as R
from dlab.distributions.sampling import EdgeVerdict, sample_node, verify_edge, verify_graph

NAN, INF = float("nan"), float("inf")


@pytest.mark.parametrize("name", ["Pareto", "", None, 3])
def test_unknown_node(name):
    with pytest.raises(ValueError, match=r"^name\b"):
        sample_node(name, None, 10)


@pytest.mark.parametrize("name, params", [
    ("Normal", {"mean": 0.0}), ("Normal", {"scale": -1.0}), ("Normal", {"scale": 0.0}),
    ("Normal", {"loc": NAN}), ("Normal", {"loc": INF}), ("Normal", {"loc": True}), ("Normal", {"loc": "0"}),
    ("Bernoulli", {"p": 1.5}), ("Bernoulli", {"p": 0.0}), ("Binomial", {"n": 2.0}), ("Binomial", {"n": 0}),
    ("Binomial", {"n": True}), ("Hypergeometric", {"M": 10, "n": 11, "N": 2}),
    ("DiscreteUniform", {"low": 3, "high": 3}), ("Gamma", {"a": -1.0}), ("t", {"df": 0.0}),
    ("Normal", [0.0, 1.0]),
])
def test_bad_params(name, params):
    with pytest.raises(ValueError, match=r"^params\b"):
        sample_node(name, params, 10)


@pytest.mark.parametrize("n", [0, -1, 2.0, True, None, "10"])
def test_bad_n(n):
    with pytest.raises(ValueError, match=r"^n\b"):
        sample_node("Normal", None, n)


@pytest.mark.parametrize("seed", [-1, 1.5, "a", True])
def test_bad_seed(seed):
    with pytest.raises(ValueError, match=r"^seed\b"):
        sample_node("Normal", None, 10, seed=seed)


@pytest.mark.parametrize("eid", [0, 45, -1, 2.0, True, "1", None])
def test_bad_edge_id(eid):
    with pytest.raises(ValueError, match=r"^edge_id\b"):
        verify_edge(eid)


@pytest.mark.parametrize("kw, name", [
    ({"n": 99}, "n"), ({"n": 1e5}, "n"), ({"n": True}, "n"), ({"alpha": 0.0}, "alpha"), ({"alpha": 1.0}, "alpha"),
    ({"alpha": NAN}, "alpha"), ({"alpha": True}, "alpha"), ({"ks": (10,)}, "ks"), ({"ks": (100, 10)}, "ks"),
    ({"ks": (10, 10)}, "ks"), ({"ks": (10, True)}, "ks"), ({"ks": "10,100"}, "ks"), ({"ks": (10.0, 100.0)}, "ks"),
])
def test_bad_verify_edge_keywords(kw, name):
    with pytest.raises(ValueError, match=rf"^{name}\b"):
        verify_edge(14, **kw)


def test_ladder_below_the_edge_minimum_names_k():
    with pytest.raises(ValueError, match=r"^k\b"):
        verify_edge(4, ks=(2, 10))                  # NB(k, 1 − 2/k) needs k > 2
    with pytest.raises(ValueError, match=r"^k\b"):
        R.limit_distance(8, 1)


def test_bad_verify_graph_keywords():
    with pytest.raises(ValueError, match=r"^n\b"):
        verify_graph(n=10)
    with pytest.raises(ValueError, match=r"^alpha\b"):
        verify_graph(alpha=2.0)
    with pytest.raises(ValueError, match=r"^seed\b"):
        verify_graph(seed=-3)


def test_wrong_edge_kind_for_the_exact_helpers():
    with pytest.raises(ValueError, match=r"^edge_id\b"):
        R.limit_distance(14, 10)
    with pytest.raises(ValueError, match=r"^edge_id\b"):
        R.limit_parameter(1, 10)
    with pytest.raises(ValueError, match=r"^edge_id\b"):
        R.discrete_identity_error(4)


@pytest.mark.parametrize("n, p, name", [(0, 0.5, "n"), (10, 0.0, "p"), (10, 1.0, "p"), (10, NAN, "p"),
                                        (10, True, "p"), (True, 0.5, "n")])
def test_binomial_normal_distance_inputs(n, p, name):
    with pytest.raises(ValueError, match=rf"^{name}\b"):
        R.binomial_normal_distance(n, p)


def test_graph_objects_are_measure_free():
    g = R.relationship_graph()
    assert g.measure is None
    with pytest.raises(ValueError, match="measure"):
        R.RelationshipGraph(nodes=g.nodes, edges=g.edges, degree=g.degree, type_counts=g.type_counts,
                            methods=g.methods, measure="P")
    v = verify_edge(1)
    assert v.measure is None
    with pytest.raises(ValueError, match="measure"):
        EdgeVerdict(edge_id=1, statement="1", method="exact_pmf", statistic=0.0, p_value=math.nan, distances=(),
                    ks=(10, 100), passed=True, alpha=1e-3, m_bonferroni=28, threshold=1e-3 / 28, n=100,
                    measure="Q")


def test_verdicts_are_read_only():
    v = verify_edge(14, n=1000)
    with pytest.raises(Exception):
        v.passed = False                                     # type: ignore[misc]
    with pytest.raises(TypeError):
        v.diagnostics["x"] = 1                               # type: ignore[index]


def test_edges_of_unknown_node():
    with pytest.raises(ValueError, match=r"^name\b"):
        R.relationship_graph().edges_of("Pareto")


def test_nan_in_draw_count_type_is_refused_not_coerced():
    with pytest.raises(ValueError, match=r"^n\b"):
        sample_node("Normal", None, np.float64(10.0))
