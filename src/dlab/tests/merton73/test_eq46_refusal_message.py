"""Eq. 46 refusal (K <= d/r) must point to an engine that exists (review R3-F7; contract §6.2, §7.3, M9).

The pre-fix message told the user to "price this call with a numerical American engine (binomial /
finite_difference with discrete dividends)". Neither ``binomial.price`` nor ``finite_difference.price``
takes dividends (M9 deliberately added no dividends mode), and no dlab engine prices a perpetual call
on a continuous dollar dividend flow. The message must say that no closed form applies and name only
real entry points (the escrowed lattice, finite T and a discrete dividend schedule, as an
approximation). Checked against the engines' actual signatures (``inspect``), not message text alone.
"""
from __future__ import annotations

import inspect
import re

import pytest

from dlab.models import binomial, exercise, finite_difference
from dlab.models.perpetuals import perpetual_call_constant_dividend


def _message() -> str:
    with pytest.raises(ValueError, match="d/r") as exc:
        perpetual_call_constant_dividend(100.0, 50.0, 0.05, 0.3, 3.0)
    return " ".join(str(exc.value).split())


def test_refusal_names_no_engine_without_a_dividends_argument():
    msg = _message()
    for name, fn in (("binomial", binomial.price), ("finite_difference", finite_difference.price)):
        assert "dividends" not in inspect.signature(fn).parameters        # the premise (M9)
        # word match: "escrowed_binomial_price" is fine, "binomial" / "models.binomial" are not
        assert not re.search(r"(?<!\w)" + name + r"(?!\w)", msg), msg


def test_refusal_points_to_the_escrowed_lattice_as_an_approximation():
    msg = _message()
    assert "escrowed_binomial_price" in msg and "no dlab closed form" in msg, msg
    assert "dividends" in inspect.signature(exercise.escrowed_binomial_price).parameters
    assert "numerical" in msg and "approximat" in msg
