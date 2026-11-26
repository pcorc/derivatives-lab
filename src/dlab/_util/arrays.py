"""Scalar/array plumbing shared by every pricer: the single implementation of the R1 shape rule.

Owner decision R1 (Phase 1 review, 2026-11-23), numpy rule:

- if every numeric input of a call is 0-d (Python / numpy scalar or 0-d array), ``price``,
  ``stderr`` and every numeric ``GreekVector`` field are Python ``float``;
- if any numeric input has ndim >= 1, they are ``np.ndarray`` (float64) with the broadcast shape;
  a shape-(1,) input stays shape (1,) (no collapse of one-element arrays);
- per-cell arrays in ``GreekVector.extras`` follow the same rule; other diagnostics are unchanged
  unless the pricer names them (``finalize(..., diagnostics_keys=...)``).

Typical use in a pricer::

    scalar = all_scalar(S, K, T, r, sigma, q)              # decide from the RAW inputs
    S, K = as_float_array(S, "S"), as_float_array(K, "K")  # None -> ValueError naming the arg
    shape = np.broadcast_shapes(S.shape, K.shape, ...)
    ...                                                    # compute px, greeks with that shape
    return finalize(PricingResult(px, gv, ...), scalar, shape=shape)

Functions:

- ``all_scalar(*xs)``: True iff every non-None input has ``np.ndim == 0`` (strings such as
  ``right="call"`` count as 0-d; ``["call", "put"]`` does not).
- ``as_float_array(x, name)``: ``np.asarray(x, float)`` that raises ValueError naming ``name`` for
  None (or a list / object array holding None), strings / bytes, complex, datetime and other
  non-numeric input. NaN is a valid (missing) value. No copy when ``x`` is already float64.
- ``as_real_array(x, name)``: ``as_float_array`` that also refuses bools (Python / numpy bools, bool arrays,
  lists or tuples holding a bool) where a number is required (D-inf, Phase 6 contract §0.2; review R2-DIST-5).
  Used by ``greeks.bsm`` and the ``distributions`` pricers; ``as_float_array`` itself keeps accepting bools
  for internal callers (masks).
- ``to_output(x, scalar, *, shape=None)``: one value under R1 (None passes through).
- ``finalize(res, scalar, *, shape=None, diagnostics_keys=())``: R1 for a whole PricingResult,
  in place.

Sources: Phase 2 interface contract §0 (R1) and §3; IMPLEMENTATION_PLAN.md §2.2
(``_util/arrays.py``), §4 Phase 2; docs/conventions.md §5 (return shapes, None input policy).

Limitations: R1 is decided by the caller from the raw inputs (``all_scalar``) - this module cannot
see them. ``to_output`` only broadcasts (numpy rules) to ``shape``; it never reshapes, so a pricer
that computes on raveled cells must reshape itself. In scalar mode an ``extras`` entry is treated
as per-cell when it is a numpy array / numpy scalar of size 1 (converted to the Python scalar of
its kind: float for floating dtypes, else ``.item()``); larger arrays are left as they are (e.g. a
parameter vector). In array mode ``extras`` and ``diagnostics`` are left unchanged.
"""
from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["all_scalar", "as_float_array", "as_real_array", "to_output", "finalize"]

_NUMERIC_KINDS = "biufO"   # bool, int, uint, float; object arrays are tried element-wise


def all_scalar(*xs: Any) -> bool:
    """True iff every input that is not None has ``np.ndim(x) == 0`` (vacuously True)."""
    return all(np.ndim(x) == 0 for x in xs if x is not None)


def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def as_float_array(x: Any, name: str) -> np.ndarray:
    """``np.asarray(x, dtype=float)`` with input-policy errors that name the argument.

    Raises ValueError for None (or None inside a list / tuple / object array; pass NaN to mark a
    missing value), and for input that is not real-numeric (strings, bytes, complex, datetimes,
    ragged nested lists, arbitrary objects). Returns ``x`` itself when it is already a float64
    ndarray (callers must not mutate it in place). The error text (which shows ``repr(x)``) is
    built only when the input is refused, so a valid call never pays for the repr.
    """
    try:
        raw = np.asarray(x)
    except (TypeError, ValueError):
        raise ValueError(_bad_numeric(x, name)) from None
    if raw.dtype == object and any(e is None for e in raw.ravel()):
        raise ValueError(f"{name} must not be None (pass NaN to mark a missing value)")
    if raw.dtype.kind not in _NUMERIC_KINDS:
        raise ValueError(_bad_numeric(x, name))
    try:
        return raw.astype(np.float64, copy=False)
    except (TypeError, ValueError):
        raise ValueError(_bad_numeric(x, name)) from None


def as_real_array(x: Any, name: str) -> np.ndarray:
    """``as_float_array`` that also refuses bools (D-inf: a bool is not a number where one is required):
    Python / numpy bools, bool arrays and lists or tuples holding a bool raise ValueError naming ``name``.
    A float64 ndarray costs one dtype comparison (no scan)."""
    if isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be a real number, not a bool, got {x!r}")
    if isinstance(x, np.ndarray):
        bad = x.dtype == np.bool_ or (x.dtype == object and any(isinstance(e, (bool, np.bool_))
                                                                for e in x.ravel()))
    elif isinstance(x, (list, tuple)):
        try:
            flat = np.asarray(x, dtype=object).ravel()
        except (TypeError, ValueError):
            flat = np.asarray([], dtype=object)
        bad = any(isinstance(e, (bool, np.bool_)) for e in flat)
    else:
        bad = False
    if bad:
        raise ValueError(f"{name} must be real-numeric, not bool, got {_short(x)}")
    return as_float_array(x, name)


def _bad_numeric(x: Any, name: str) -> str:
    """The refusal text of ``as_float_array`` (error path only: it formats ``repr(x)``)."""
    return (f"{name} must be real-numeric (a float or a rectangular array of floats), "
            f"got {_short(x)}")


def to_output(x: Any, scalar: bool, *, shape: tuple[int, ...] | None = None) -> Any:
    """Apply R1 to one numeric output value.

    ``scalar=True``: the value must hold exactly one element and is returned as a Python float.
    ``scalar=False``: returned as a float64 ndarray; with ``shape`` it is broadcast (numpy rules,
    as an independent writable array) to that shape, otherwise a 0-d value raises (array mode
    always has ndim >= 1). ``None`` passes through. Shape mismatches raise ValueError.
    """
    if x is None:
        return None
    a = np.asarray(x, dtype=np.float64)
    if scalar:
        if a.size != 1:
            raise ValueError(f"R1: all inputs are scalars but the output has shape {a.shape} "
                             "(expected exactly one element)")
        return float(a.reshape(-1)[0])
    if shape is not None:
        shape = tuple(int(n) for n in shape)
        if a.shape != shape:
            try:
                a = np.array(np.broadcast_to(a, shape), dtype=np.float64)
            except ValueError:
                raise ValueError(f"R1: output of shape {a.shape} does not broadcast to the "
                                 f"result shape {shape}") from None
        return a
    if a.ndim == 0:
        raise ValueError("R1: array mode (an input has ndim >= 1) but the output is 0-d; "
                         "pass shape= to broadcast it")
    return a


def _scalar_leaf(v: Any) -> Any:
    """Scalar-mode conversion of a per-cell extras / named diagnostics value (recursive)."""
    from ..core.result import GreekVector

    if isinstance(v, GreekVector):
        _finalize_greeks(v, True, None)
        return v
    if isinstance(v, dict):
        for k in list(v):
            v[k] = _scalar_leaf(v[k])
        return v
    if isinstance(v, (np.ndarray, np.generic)) and v.size == 1:
        flat = np.asarray(v).reshape(-1)
        if flat.dtype.kind == "f":
            return float(flat[0])
        e = flat[0]   # object arrays hold plain Python objects (no .item())
        return e.item() if isinstance(e, np.generic) else e
    return v


def _finalize_greeks(g: Any, scalar: bool, shape: tuple[int, ...] | None) -> None:
    from ..core.result import GREEK_FIELDS

    for f in GREEK_FIELDS:
        v = getattr(g, f)
        if v is not None:
            setattr(g, f, to_output(v, scalar, shape=shape))
    if scalar:
        _scalar_leaf(g.extras)


def finalize(res: Any, scalar: bool, *, shape: tuple[int, ...] | None = None,
             diagnostics_keys: tuple[str, ...] = ()) -> Any:
    """Apply R1 to a ``PricingResult`` in place and return the same object.

    Converts ``price``, ``stderr`` and every numeric ``GreekVector`` field with ``to_output``. In
    scalar mode the per-cell entries of ``greeks.extras`` (size-1 numpy values, recursively
    through dicts and nested GreekVectors, e.g. Monte Carlo Greek standard errors) become Python
    scalars, and so do the ``diagnostics`` entries named in ``diagnostics_keys`` (missing keys are
    ignored). Everything else in ``diagnostics`` is unchanged.
    """
    res.price = to_output(res.price, scalar, shape=shape)
    if res.stderr is not None:
        res.stderr = to_output(res.stderr, scalar, shape=shape)
    if res.greeks is not None:
        _finalize_greeks(res.greeks, scalar, shape)
    if scalar:
        for key in diagnostics_keys:
            if key in res.diagnostics:
                res.diagnostics[key] = _scalar_leaf(res.diagnostics[key])
    return res
