"""Hygiene of ``dlab/structures`` (Phase 4 interface contract §1.3, §0.5, §13.4; gate G0).

1. Display scaling lives only in ``dlab.greeks.units`` / ``dlab.exposure.aggregate``: code under
   ``dlab/structures/`` contains no ``/365``, ``/252``, ``*100``, ``/100``, ``*0.01`` (the Phase 3
   regex, ``tests/exposure/test_exposure_hygiene.py``) and no identifier ``gamma_usd`` (ERRATA
   DO-22), ``nansum`` / ``nanmean`` (L10: missing values propagate) or ``u_max`` / ``n_nodes``
   (the legacy Heston quadrature that reproduces the 23.6158% artifact, ERRATA DO-01). The scan
   is tokenize-based: strings (including f-string literal parts) and comments are exempt, while
   expressions inside f-string braces are code. A string literal that IS a ``gamma_usd`` key is
   refused too.
2. Dependencies (owner decision D2; S12, R3): every import resolves to the standard library,
   numpy, scipy or dlab; no matplotlib or pandas anywhere (not even lazily); no ``dlab.viz``,
   ``dlab.data.io`` or Monte Carlo engine; no random-number generation and no ``seed`` parameter.
3. ``import dlab.structures`` (and each of its modules present) in a fresh interpreter loads
   neither matplotlib nor pandas; the numpy-1.26 run, which has no matplotlib, proves the import
   works without it.

The scan must pass on the G0 package (``__init__`` and ``_schema`` only) and keep passing as the
builders add modules.

Sources: Phase 4 interface contract §0.1 (D2, R3), §0.3 (S12), §0.5 (display scaling), §1.3,
§13.4 (dependencies); Phase 3 contract §0.4 (scanner); ERRATA DO-01, DO-22.
"""
from __future__ import annotations

import ast
import io
import os
import pathlib
import re
import subprocess
import sys
import textwrap
import tokenize

import pytest

import dlab

ROOT = pathlib.Path(dlab.__file__).resolve().parent
PKG = ROOT / "structures"
SRC_ROOT = ROOT.parent

PATTERN = re.compile(r"[/*]\s*(365|252|100|0\.01)\b")
BANNED_NAMES = re.compile(r"\b(gamma_usd\w*|nansum|nanmean|u_max|n_nodes)\b")
GAMMA_USD_KEY = re.compile(r"^gamma_usd(_1pct)?$")
_SKIP = {tokenize.STRING, tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT,
         tokenize.DEDENT, tokenize.ENCODING, tokenize.ENDMARKER}
for _name in ("FSTRING_MIDDLE",):                    # Python >= 3.12 tokenizes f-strings
    if hasattr(tokenize, _name):
        _SKIP.add(getattr(tokenize, _name))


def _code_lines(source: str) -> dict[int, str]:
    """line number -> the code tokens of that line joined by spaces (strings/comments removed)."""
    out: dict[int, list[str]] = {}
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type in _SKIP:
            continue
        out.setdefault(tok.start[0], []).append(tok.string)
    return {k: " ".join(v) for k, v in out.items()}


def _string_keys(source: str) -> list[tuple[int, str]]:
    """String literals whose whole value is a gamma_usd key (a docstring that mentions the word
    is fine)."""
    bad = []
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.STRING:
            try:
                value = ast.literal_eval(tok.string)
            except (ValueError, SyntaxError):              # f-string start tokens etc.
                continue
            if isinstance(value, str) and GAMMA_USD_KEY.match(value):
                bad.append((tok.start[0], value))
    return bad


def violations(source: str) -> list[tuple[int, str]]:
    bad = [(line, code) for line, code in _code_lines(source).items()
           if PATTERN.search(code) or BANNED_NAMES.search(code)]
    return bad + _string_keys(source)


def _files() -> list[pathlib.Path]:
    return sorted(PKG.glob("*.py"))


def _rel(p: pathlib.Path) -> str:
    return f"structures/{p.name}"


# --------------------------------------------------------------------------------------------- #
# the scanner itself
# --------------------------------------------------------------------------------------------- #
def test_scanner_catches_and_exempts():
    for bad in ("x = y / 365\n", "x = y*0.01\n", "x = y / 365.0\n", "x = a * 100\n",
                "v = gamma_usd + 1\n", "v = r.gamma_usd_1pct\n",
                "s = np.nansum(a)\n", "s = numpy.nanmean(a)\n", "p = heston.price(u_max=200)\n",
                "n_nodes = 160\n", "d = {'gamma_usd': 1.0}\n", 'd = {"gamma_usd_1pct": 1.0}\n'):
        assert violations(bad), bad
    if sys.version_info >= (3, 12):  # PEP 701: only 3.12+ tokenizes inside f-strings (3.11 sees one STRING token)
        assert violations("x = f'{a / 252}'\n")
    for ok in ("x = 'per / 365 day'  # y / 365\n", "x = f'theta / 365: {a}'\n",
               "x = y / 3650\nz = 1.0 / DAYS_PER_YEAR\nw = 100.0\n",
               '"""docstring * 100, gamma_usd, nansum and u_max"""\n',
               "k = 'gamma_pnl_1pct'\n", "m = CONTRACT_MULTIPLIER * contracts\n",
               "bp = dcap / BP\n", "k = '# not gamma_usd'\n"):
        assert not violations(ok), ok


def test_files_exist_and_scan_is_not_vacuous():
    names = {p.name for p in _files()}
    assert {"__init__.py", "_schema.py"} <= names


# --------------------------------------------------------------------------------------------- #
# 1. display scaling and banned identifiers
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("path", _files(), ids=_rel)
def test_no_display_scaling_or_banned_identifiers_in_structures(path):
    bad = violations(path.read_text(encoding="utf-8"))
    assert not bad, (f"{_rel(path)}: display scaling outside dlab.greeks.units, gamma_usd, "
                     f"nansum/nanmean or legacy Heston quadrature arguments (lines "
                     f"{[b[0] for b in bad]}): {bad[:3]}")


# --------------------------------------------------------------------------------------------- #
# 2. dependencies, RNG and seed
# --------------------------------------------------------------------------------------------- #
ALLOWED_TOP = {"numpy", "scipy", "dlab", "__future__"}
BANNED_MODULES = ("matplotlib", "pandas", "dlab.viz", "dlab.data.io", "dlab.models.monte_carlo",
                  "random", "numpy.random")


def _imports(tree: ast.AST, path: pathlib.Path) -> list[str]:
    mods = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:                                 # relative: resolve inside dlab
                base = ["dlab", "structures"][: max(0, 2 - (node.level - 1))]
                mods.append(".".join(base + ([node.module] if node.module else [])))
                mods += [".".join(base + [node.module or "", a.name]).replace("..", ".")
                         for a in node.names]
            else:
                mods.append(node.module or "")
                mods += [f"{node.module}.{a.name}" for a in node.names]
    return mods


def dependency_problems(source: str, path: pathlib.Path) -> tuple[list[str], list[str]]:
    """(foreign imports, banned imports) of one module's source."""
    mods = _imports(ast.parse(source), path)
    foreign = sorted({m for m in mods if m and m.split(".")[0] not in ALLOWED_TOP
                      and m.split(".")[0] not in sys.stdlib_module_names})
    banned = sorted({m for m in mods for b in BANNED_MODULES if m == b or m.startswith(b + ".")})
    return foreign, banned


RNG = re.compile(r"\b(default_rng|RandomState|SeedSequence)\b|\brandom\s*\.")


def rng_problems(source: str) -> list[str]:
    """Code lines that generate random numbers, and functions that take ``seed``."""
    bad = [f"line {ln}: {code}" for ln, code in _code_lines(source).items() if RNG.search(code)]
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            a = node.args
            names = [x.arg for x in (*a.posonlyargs, *a.args, *a.kwonlyargs)]
            if "seed" in names:
                bad.append(f"{getattr(node, 'name', 'lambda')} takes seed")
    return bad


def test_dependency_and_rng_checks_catch_offenders():
    p = PKG / "example.py"
    for src in ("import matplotlib.pyplot as plt\n", "def f():\n    import pandas\n",
                "from ..viz import structures\n", "from dlab.models import monte_carlo\n",
                "import numpy.random\n", "import random\n", "from ..data.io import x\n"):
        foreign, banned = dependency_problems(src, p)
        assert foreign or banned, src
    assert dependency_problems("import yaml\n", p)[0] == ["yaml"]
    clean = ("from . import _schema\nfrom ._schema import EMPTY\nfrom ..exposure import book\n"
             "from dlab.core.daycount import year_fraction\nimport numpy as np\n"
             "from scipy import optimize\nimport math\nfrom collections.abc import Generator\n")
    assert dependency_problems(clean, p) == ([], [])
    for src in ("x = np.random.default_rng(0)\n", "rng = numpy.random.RandomState(1)\n",
                "def solve(a, *, seed=0):\n    return a\n", "f = lambda seed: seed\n"):
        assert rng_problems(src), src
    assert not rng_problems("def solve(a, *, xtol=1e-6):\n    return a\n"
                            "from collections.abc import Generator\n")


@pytest.mark.parametrize("path", _files(), ids=_rel)
def test_dependencies_are_numpy_scipy_stdlib_and_dlab_only(path):
    foreign, banned = dependency_problems(path.read_text(encoding="utf-8"), path)
    assert not foreign, f"{_rel(path)} imports {foreign} (D2: numpy + scipy core)"
    assert not banned, f"{_rel(path)} imports {banned} (D2, S12)"


@pytest.mark.parametrize("path", _files(), ids=_rel)
def test_no_rng_and_no_seed_parameter(path):
    """S12: the structures path is deterministic (no Monte Carlo adapters, no RNG); R3: hence no
    structures function takes ``seed``."""
    bad = rng_problems(path.read_text(encoding="utf-8"))
    assert not bad, f"{_rel(path)}: {bad[:3]}"


# --------------------------------------------------------------------------------------------- #
# 3. import without matplotlib / pandas (fresh interpreter)
# --------------------------------------------------------------------------------------------- #
def test_structures_import_loads_neither_matplotlib_nor_pandas():
    code = textwrap.dedent("""
        import importlib, json, pkgutil, sys
        import dlab.structures as pkg
        missing = []
        for m in sorted(pkgutil.iter_modules(pkg.__path__), key=lambda m: m.name):
            try:
                importlib.import_module("dlab.structures." + m.name)
            except ModuleNotFoundError as exc:   # a sibling not written yet (G0 design, §13.2)
                if not (exc.name or "").startswith("dlab.structures."):
                    raise
                missing.append(exc.name)
        heavy = sorted(k for k in sys.modules if k.split(".")[0] in ("matplotlib", "pandas"))
        print(json.dumps({"heavy": heavy, "missing": missing,
                          "all": list(getattr(pkg, "__all__", None) or [])}))
    """)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(SRC_ROOT), env.get("PYTHONPATH", "")) if p)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          timeout=180, env=env, cwd=str(SRC_ROOT))
    assert proc.returncode == 0, proc.stderr[-2000:]
    import json
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["heavy"] == [], f"importing dlab.structures loaded {out['heavy']}"
