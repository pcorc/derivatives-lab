"""Shared result machinery for ``dlab.analytics`` (M02 WP3).

Every analytics result is a ``@dataclass(frozen=True, kw_only=True, eq=False)`` subclass of ``AnalyticsResult``
that calls ``seal`` from ``__post_init__``: arrays become read-only float64 copies, scalars Python floats / ints,
mappings read-only, the ``measure`` (or the mixed ``measures``) is validated against the measure vocabulary
(docs/conventions.md section 4), and every numeric field must have a ``units`` entry. ``to_record()`` returns a
plain JSON-ready dict (NaN and None become JSON null). This mirrors the plot-data sealing of ``dlab.viz`` without
importing it (no library module imports ``dlab.viz``).

Input helpers apply the repository input policy (docs/conventions.md section 5): ``±inf`` and bools raise
``ValueError`` naming the argument; NaN observations are dropped and counted, or propagated on request.

Sources: docs/conventions.md sections 4, 5 and 14; docs/milestones/M02_visualization/PLAN.md WP3.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import fields
from types import MappingProxyType
from typing import Any

import numpy as np

from dlab._util.arrays import as_real_array
from dlab.core.result import validate_measure

EMPTY: Mapping[str, Any] = MappingProxyType({})
ON_NAN = ("exclude", "propagate")


def _ro(x: Any) -> np.ndarray:
    a = np.array(x, dtype=float, copy=True)
    a.setflags(write=False)
    return a


def _freeze(x: Any) -> Any:
    if isinstance(x, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in x.items()})
    if isinstance(x, (list, tuple)):
        return tuple(_freeze(v) for v in x)
    if isinstance(x, np.ndarray):
        a = x.copy()
        a.setflags(write=False)
        return a
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x


def _is_numeric(v: Any) -> bool:
    return isinstance(v, (int, float, np.ndarray, np.number)) and not isinstance(v, (bool, np.bool_))


def _jsonable(v: Any) -> Any:
    if isinstance(v, Mapping):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, np.ndarray):
        return _jsonable(v.tolist())
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return None if not math.isfinite(f) else f
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def seal(obj: Any, arrays: Sequence[str] = (), floats: Sequence[str] = (), ints: Sequence[str] = ()) -> None:
    """Freeze ``obj`` in place and check its labels and units (see the module docstring)."""
    put = object.__setattr__
    for name in arrays:
        put(obj, name, _ro(getattr(obj, name)))
    for name in floats:
        v = getattr(obj, name)
        put(obj, name, float("nan") if v is None else float(v))
    for name in ints:
        put(obj, name, int(getattr(obj, name)))
    names = {f.name for f in fields(obj)}
    if "measures" in names:
        if "measure" in names:
            raise ValueError(f"{type(obj).__name__} carries both measure and measures")
        labels = tuple(validate_measure(lab) for lab in obj.measures)
        if not labels:
            raise ValueError(f"{type(obj).__name__}.measures is empty")
        put(obj, "measures", labels)
    else:
        put(obj, "measure", validate_measure(obj.measure))
    put(obj, "units", MappingProxyType(dict(obj.units)))
    put(obj, "diagnostics", _freeze(dict(obj.diagnostics)))
    missing = [f.name for f in fields(obj)
               if f.name not in ("units", "diagnostics") and _is_numeric(getattr(obj, f.name))
               and f.name not in obj.units]
    if missing:
        raise ValueError(f"{type(obj).__name__}.units has no entry for the numeric field(s) {missing}")


class AnalyticsResult:
    """Mixin: ``to_record()`` gives a JSON-ready dict with every field (NaN as null)."""

    def to_record(self) -> dict[str, Any]:
        return {f.name: _jsonable(getattr(self, f.name)) for f in fields(self)}  # type: ignore[arg-type]


# ----------------------------------------------------------------------------- input policy

def check_on_nan(on_nan: Any) -> str:
    if on_nan not in ON_NAN:
        raise ValueError(f"on_nan must be one of {ON_NAN}, got {on_nan!r}")
    return on_nan


def series(x: Any, name: str, *, minimum: int = 2, on_nan: str = "exclude") -> tuple[np.ndarray, int, bool]:
    """A 1-D float series under the input policy: ``(finite values, n_nan, propagated)``.

    ±inf and bools raise; with ``on_nan="exclude"`` NaN entries are dropped and counted; with ``"propagate"``
    any NaN makes ``propagated`` True (the caller returns NaN statistics). Fewer than ``minimum`` finite values
    raise.
    """
    check_on_nan(on_nan)
    a = as_real_array(x, name)
    if a.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {a.shape}")
    if np.isinf(a).any():
        raise ValueError(f"{name} contains ±inf (input policy D-inf); mark missing values with NaN")
    nan = np.isnan(a)
    n_nan = int(nan.sum())
    kept = a[~nan]
    if kept.size < minimum:
        raise ValueError(f"{name} needs at least {minimum} finite observations, got {kept.size}")
    return kept, n_nan, bool(n_nan and on_nan == "propagate")


def positive_number(x: Any, name: str) -> float:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a positive number, got {x!r}")
    v = float(x)
    if not math.isfinite(v) or v <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {x!r}")
    return v


def finite_number(x: Any, name: str) -> float:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number, got {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be a finite number, got {x!r}")
    return v
