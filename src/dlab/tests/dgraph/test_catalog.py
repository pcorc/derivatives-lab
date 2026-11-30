"""The 21-node catalog of the Track D relationship graph (contract §9.1, §9.2 DG-G1; ERRATA GV-13).

Golden source: ``dlab.tests._p8_oracle.dgraph`` (node names and kinds read from the spec §4.1 edge table) and
``scipy.stats`` in the test (the SciPy parameter conventions). Node names are compared explicitly with the
oracle's (the catalog adopted the oracle's spelling: StdNormal kept separate from Normal, Student t as "t").

Sources: SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.8, §4.1; Phase 8 interface contract §0.3 DG1, §9.1;
specs/COMPONENT_CATALOG.md GV.C16; ERRATA GV-13, GV-31.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from dlab.distributions import catalog as C
from dlab.distributions.relationships import EDGES
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import dgraph as O

#: catalog name -> oracle name (identity: the catalog adopted the oracle spelling; kept explicit)
NAME_MAP = {n: n for n in O.NODES}


def test_exactly_the_21_nodes_of_gv13_in_sorted_order():
    assert tuple(C.NODES) == tuple(sorted(C.NODES)) == tuple(NAME_MAP)
    assert len(C.NODES) == 21 == len(O.NODES)


def test_kinds_match_the_oracle():
    for name, spec in C.NODES.items():
        assert spec.kind == O.NODE_KIND[NAME_MAP[name]], name
    assert sum(s.discrete for s in C.NODES.values()) == len(O.DISCRETE_NODES) == 8


def test_every_node_is_an_edge_endpoint_and_nothing_else_is():
    ends = {e.source for e in EDGES} | {e.target for e in EDGES}
    assert ends == set(C.NODES)        # GV-13: the catalog enumerates exactly the nodes of the edge table


def test_scipy_family_and_default_parameters_build_a_frozen_law():
    for name, spec in C.NODES.items():
        law = getattr(stats, spec.scipy_name)(**dict(spec.params()))
        assert np.isfinite(law.mean()) or name in ("Cauchy",), name
        assert spec.track_d_role in C.TRACK_D_ROLES


@pytest.mark.parametrize("name, role", [
    ("Normal", "log-return law"), ("DoubleExponential", "log-return law"), ("t", "log-return law"),
    ("Cauchy", "inadmissible"), ("Lognormal", "terminal price law"), ("StdNormal", "standardized shape"),
    ("Poisson", "jump count"), ("Bernoulli", "lattice"), ("Binomial", "lattice"), ("Gamma", "component"),
    ("Exponential", "component"), ("ChiSquared", "inference"), ("F", "inference"),
    ("Uniform", "sampling source"), ("Weibull", "catalog only"), ("Hypergeometric", "catalog only"),
])
def test_track_d_roles_follow_the_spec_table(name, role):
    assert C.node(name).track_d_role == role


def test_geometric_counts_trials_and_negbinomial_counts_failures():
    g, nb = C.node("Geometric"), C.node("NegBinomial")
    pg = getattr(stats, g.scipy_name)(**dict(g.params(p=0.3)))
    pn = getattr(stats, nb.scipy_name)(**dict(nb.params(n=3, p=0.3)))
    assert_close(pg.pmf(0), 0.0, atol=1e-300)
    assert_close(pg.pmf(1), 0.3, rtol=1e-15)
    assert_close(pn.pmf(0), 0.3 ** 3, rtol=1e-14)
    assert "trials" in g.convention and "failures" in nb.convention


def test_exponential_is_scale_parameterized():
    e = C.node("Exponential")
    law = getattr(stats, e.scipy_name)(**dict(e.params(scale=2.0)))
    assert_close(law.mean(), 2.0, rtol=1e-15)            # λ a scale (GV-31), not a rate
    assert "scale" in e.convention


def test_params_merge_defaults_and_overrides_read_only():
    p = C.node("Normal").params(scale=2.0)
    assert dict(p) == {"loc": 0.0, "scale": 2.0}
    with pytest.raises(TypeError):
        p["loc"] = 1.0                                   # type: ignore[index]
    assert dict(C.node("StdNormal").params()) == {}


def test_nodespec_is_a_value_type():
    a = C.node("Gamma")
    assert a == C.NODES["Gamma"] and hash(a) == hash(C.NODES["Gamma"])
    with pytest.raises(Exception):
        a.name = "x"                                     # type: ignore[misc]


def test_unknown_node_and_parameter_raise_naming_them():
    with pytest.raises(ValueError, match="name"):
        C.node("Pareto")
    with pytest.raises(ValueError, match="name"):
        C.node(3)
    with pytest.raises(ValueError, match="params"):
        C.node("Normal").params(mean=1.0)


def test_nodes_mapping_is_read_only():
    with pytest.raises(TypeError):
        C.NODES["X"] = C.node("Normal")                  # type: ignore[index]
