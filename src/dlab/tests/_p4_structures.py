"""Shared Phase 4 test inputs: ticket terms, structures, the F5 valuation and the fixture pricers.

Purpose
    One place for the INPUTS the structures tests share (Phase 4 interface contract §3.3). Every
    helper delegates to ``dlab.structures.fixtures`` (the single source of the tickets, the mock
    and the pricer builders), so tests and the notebook build the same objects. It constructs
    inputs only: golden values never come from here; they come from ``dlab.tests._p4_oracle``,
    ``dlab.tests._p3_oracle``, the repo Lewis oracle or in-test scipy.

API
    ticket_a_mock()          Ticket A with term_years 1.0 (the shared mock of T1 / T2)
    ticket_a_dates()         Ticket A by dates (T = 364/365)
    ticket_b()               Ticket B (observed dollars, L = 739.17)
    ticket_b_terms(**kw)     Ticket-B ratio terms (``observed_strikes`` keyword)
    F5_VALUATION             "2026-07-18"
    f5_pricer()              the F5 BS-skew pricer (T = 307/365; name "f5")
    t1_pricers()             fixtures.mock_pricers(): the seven T1 pricers (bs_flat, crr801,
                             lr801, fdm301, bs_skew, merton, heston; name = key), a fresh dict
    ticket_b_d6_pricer(spot) the Ticket-B D6 mock pricer (T = 367/365; name "ticket_b_d6")
    assert_same_fields(a, b) compare two value objects field by field (contract §0.5: tests
                             compare fields, never objects): floats and float arrays with
                             assert_close (rtol 1e-15; NaN matches NaN), everything else exactly,
                             recursing through dataclasses, mappings, tuples and lists
    oracle_inputs()          the plain numbers ``_p4_oracle`` needs (read-only mapping):
        "mock": spot, reference, level, r, q, T, multiplier, ratios, skew {atm, slope, floor},
                forward (S0 e^{(r - q) T}), flat_sigma, lattice_steps, fdm {n_space, n_time},
                merton {lam, mu_j, delta, sigma_atm}, heston {kappa, theta, xi, rho, v0}
        "ticket_a": reference, multiplier, contracts, ratios, T_dates
        "ticket_b": strikes, rights, sides, reference, level, multiplier, contracts, T_term
        "f5": spot, r, q, T, t_elapsed, skew {atm, slope, floor}, forward

Sources: Phase 4 interface contract §3.2, §3.3, §13.2 (G1b), §13.4 (goldens never from
    dlab.structures); ERRATA DO-11 (L = 739.17), DO-17 (frozen forward).

Limitations
    Complete and runnable at gates G1 + G2 (checked by
    ``structures/test_fixtures.py::test_g1b_p4_structures_pricer_helpers``). The pricer helpers
    import ``dlab.structures.pricing`` lazily through the fixture builders. The lead owns this
    module from here on; a builder needing another shared input writes it in its own test module.
"""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import numpy as np

from dlab.structures import fixtures as _fx
from dlab.structures._schema import LEG_ROLES, SIDES
from dlab.structures.definitions import BufferCapTerms, SetStructure
from dlab.tests._helpers import assert_close

__all__ = ["ticket_a_mock", "ticket_a_dates", "ticket_b", "ticket_b_terms", "F5_VALUATION",
           "f5_pricer", "t1_pricers", "ticket_b_d6_pricer", "oracle_inputs",
           "assert_same_fields"]

#: the F5 valuation date (SPEC §4 F5; INFERRED, contract §3.2)
F5_VALUATION: str = _fx.F5_MARK["valuation"]


def ticket_a_mock() -> BufferCapTerms:
    """Ticket A with term_years = 1.0: the shared mock (S0 = ref = L = 745.38)."""
    return _fx.ticket_a_terms(term_years=1.0)


def ticket_a_dates() -> BufferCapTerms:
    """Ticket A by dates (T_term = 364/365; informational, contract S3)."""
    return _fx.ticket_a_terms()


def ticket_b() -> SetStructure:
    """Ticket B: legs 7.39 C+ / 739.17 P+ / 665.25 P- / 865.49 C-, ref 734.53, L 739.17."""
    return _fx.ticket_b_structure()


def ticket_b_terms(**kw: Any) -> BufferCapTerms:
    """Ticket-B ratio terms (``fixtures.ticket_b_terms``; keyword ``observed_strikes``)."""
    return _fx.ticket_b_terms(**kw)


def f5_pricer() -> Any:
    """The F5 BS-skew pricer (``fixtures.f5_pricer``; gate G2)."""
    return _fx.f5_pricer()


def t1_pricers() -> dict[str, Any]:
    """The seven T1 pricers (``fixtures.mock_pricers``; gate G2)."""
    return _fx.mock_pricers()


def ticket_b_d6_pricer(spot: float) -> Any:
    """The Ticket-B D6 mock pricer at ``spot`` (``fixtures.ticket_b_d6_pricer``; gate G2)."""
    return _fx.ticket_b_d6_pricer(spot)


def _ro(d: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(dict(d))


def assert_same_fields(a: Any, b: Any, *, rtol: float = 1e-15, path: str = "obj") -> None:
    """Assert that ``a`` and ``b`` hold the same fields (module docstring): same type; dataclass
    fields, mapping items and sequence elements compared recursively; Python / numpy floats and
    float arrays with ``assert_close(rtol=rtol)`` (NaN matches NaN); bools, ints, strings, None,
    datetime64 and non-float arrays exactly. Never compares the objects themselves with ``==``
    (contract §0.5), so it works for eq=False types too."""
    assert type(a) is type(b), f"{path}: type {type(a).__name__} != {type(b).__name__}"
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        for f in dataclasses.fields(a):
            assert_same_fields(getattr(a, f.name), getattr(b, f.name), rtol=rtol,
                               path=f"{path}.{f.name}")
    elif isinstance(a, Mapping):
        assert list(a) == list(b), f"{path}: keys {list(a)} != {list(b)}"
        for k in a:
            assert_same_fields(a[k], b[k], rtol=rtol, path=f"{path}[{k!r}]")
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b), f"{path}: length {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            assert_same_fields(x, y, rtol=rtol, path=f"{path}[{i}]")
    elif isinstance(a, np.ndarray) and a.dtype.kind == "f":
        assert a.shape == b.shape, f"{path}: shape {a.shape} != {b.shape}"
        nan_a, nan_b = np.isnan(a), np.isnan(b)
        assert (nan_a == nan_b).all(), f"{path}: NaN cells differ"
        assert_close(a[~nan_a], b[~nan_b], rtol=rtol, label=path)
    elif isinstance(a, np.ndarray):
        assert a.shape == b.shape and a.dtype == b.dtype, f"{path}: shape or dtype differ"
        assert np.array_equal(a, b), f"{path}: {a!r} != {b!r}"
    elif isinstance(a, (float, np.floating)):
        if math.isnan(a) or math.isnan(b):
            assert math.isnan(a) and math.isnan(b), f"{path}: {a!r} != {b!r}"
        else:
            assert_close(a, b, rtol=rtol, label=path)
    else:                                       # bool, int, str, None, datetime64, date, ...
        assert a == b, f"{path}: {a!r} != {b!r}"


def oracle_inputs() -> Mapping[str, Any]:
    """The plain numbers (Python floats, ints, strings, tuples) ``_p4_oracle`` needs, read from
    the fixtures (module docstring). Inputs only, never goldens."""
    m, a, b, f5 = _fx.MOCK_MARKET, _fx.TICKET_A, _fx.TICKET_B, _fx.F5_MARK
    a_ratio = {leg["role"]: leg["strike_ratio"] for leg in a["legs"]}
    tb = ticket_b()
    T_b, _ = tb.term()
    t_f5 = tb.elapsed(F5_VALUATION)
    T_f5 = T_b - t_f5
    mock = {
        "spot": float(m["spot"]), "reference": float(a["reference"]),
        "level": float(a["reference"]), "r": float(m["r"]), "q": float(m["q"]),
        "T": float(m["term_years"]), "multiplier": float(a["multiplier"]),
        "ratios": tuple(float(a_ratio[r]) for r in LEG_ROLES[:3]),
        "skew": _ro({k: float(m["skew"][k]) for k in ("atm", "slope", "floor")}),
        "forward": float(m["spot"]) * math.exp((m["r"] - m["q"]) * m["term_years"]),
        "flat_sigma": float(m["flat_sigma"]), "lattice_steps": int(m["lattice"]["steps"]),
        "fdm": _ro({"n_space": int(m["fdm"]["n_space"]), "n_time": int(m["fdm"]["n_time"])}),
        "merton": _ro({k: float(m["merton"][k]) for k in ("lam", "mu_j", "delta", "sigma_atm")}),
        "heston": _ro({k: float(v) for k, v in m["heston"].items()}),
    }
    ticket_a = {
        "reference": float(a["reference"]), "multiplier": float(a["multiplier"]),
        "contracts": int(a["contracts"]),
        "ratios": tuple(float(a_ratio[r]) for r in LEG_ROLES[:3]),
        "T_dates": ticket_a_dates().term()[0],
    }
    ticket_b_ = {
        "strikes": tuple(float(leg["strike"]) for leg in b["legs"]),
        "rights": tuple(str(leg["right"]) for leg in b["legs"]),
        "sides": tuple(SIDES[leg["side"]] for leg in b["legs"]),
        "reference": float(b["reference"]), "level": float(tb.level),
        "multiplier": float(b["multiplier"]), "contracts": int(b["contracts"]), "T_term": T_b,
    }
    f5_ = {
        "spot": float(f5["spot"]), "r": float(f5["r"]), "q": float(f5["q"]), "T": T_f5,
        "t_elapsed": t_f5,
        "skew": _ro({k: float(f5["skew"][k]) for k in ("atm", "slope", "floor")}),
        "forward": float(f5["spot"]) * math.exp((f5["r"] - f5["q"]) * T_f5),
    }
    return MappingProxyType({"mock": _ro(mock), "ticket_a": _ro(ticket_a),
                             "ticket_b": _ro(ticket_b_), "f5": _ro(f5_)})
