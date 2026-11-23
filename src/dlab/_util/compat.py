"""Version-compat numerics and optional-dependency imports.

Why this module exists (bug-catalog #14 lesson, re-learned in commit 70101d3):
numpy renamed ``trapz`` -> ``trapezoid`` in 2.0 and the old name is deprecated
there, while ``np.trapezoid`` does not exist on the declared floor (numpy 1.26).
Calling either name directly ties the library to one numpy major version.
``scipy.integrate.trapezoid`` exists on every supported scipy (>= 1.11), so all
integration goes through :func:`trapezoid` here. A hygiene test bans direct
``np.trapezoid`` / ``np.trapz`` / ``np.math`` use anywhere else in ``src/dlab``.

Optional extras (DESIGN amendment, principle 9): the core depends on numpy and
scipy only. Modules that need matplotlib, pandas, statsmodels, arch, cvxpy or
mpmath import them through :func:`require_extra`, which raises an actionable
ImportError naming the pip extra instead of failing at package import time.
"""
from __future__ import annotations

import importlib
from types import ModuleType

from scipy.integrate import trapezoid as _scipy_trapezoid

__all__ = ["trapezoid", "require_extra", "EXTRAS"]


def trapezoid(y, x=None, dx: float = 1.0, axis: int = -1):
    """Composite trapezoid rule, identical on numpy 1.26 and 2.x.

    Same signature and semantics as ``numpy.trapezoid`` / ``scipy.integrate.trapezoid``.
    """
    return _scipy_trapezoid(y, x=x, dx=dx, axis=axis)


#: top-level optional module -> pyproject extra that provides it
EXTRAS: dict[str, str] = {
    "matplotlib": "plot",
    "pandas": "data",
    "statsmodels": "stats",
    "arch": "stats",
    "cvxpy": "opt",
    "mpmath": "dev",
    "hypothesis": "test",
}


def require_extra(module: str) -> ModuleType:
    """Import an optional dependency or raise an ImportError that names the extra.

    >>> plt = require_extra("matplotlib.pyplot")   # doctest: +SKIP
    """
    try:
        return importlib.import_module(module)
    except ImportError as exc:  # pragma: no cover - depends on the environment
        root = module.split(".")[0]
        extra = EXTRAS.get(root)
        hint = f"pip install -e .[{extra}]" if extra else f"pip install {root}"
        raise ImportError(
            f"'{module}' is an optional dependency of dlab and is not installed; "
            f"install it with:  {hint}"
        ) from exc
