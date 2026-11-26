"""The Phase 6 notebook ``notebooks/distributions_lab.py`` runs headless and regenerates D1-D4.

Contract §4.5: the ``# %%`` script runs top to bottom with ``matplotlib.use("Agg")`` on a cp1252
console (it switches stdout to UTF-8), writes ``D1_densities.png``, ``D1_densities_log.png``,
``D2_price_diff.png``, ``D3_smiles.png`` and ``D4_greek_profiles.png`` into ``$DLAB_FIGURE_DIR``
(``tmp_path``; never ``docs/``) and prints each figure's caption and key numbers. The printed
numbers are compared with ``dlab.tests._p6_oracle.distributions`` computed in this test (μ and the
oracle densities, the Laplace closed form and the oracle quadrature pricer against the accurate
BS, the oracle smile, the Laplace / BS closed-form Greeks), never with the code under test. Every
caption states "common σ (variance-matched)" and σ; the notebook never imports ``dlab.tests``.

One run of about 25 s, so the module is marked slow; the notebook is outside the package: skip
when absent; matplotlib is the [plot] extra: skip without it.

Sources: Phase 6 interface contract §4.5, §13.3; SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §4.5
(D1-D4), §8 Phase 1; specs/COMPONENT_CATALOG.md GV.C15; ERRATA GV-06, GV-11, GV-29.
"""
from __future__ import annotations

import ast
import math
import os
import pathlib
import re
import subprocess
import sys
import time

import pytest

from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import distributions as O

matplotlib = pytest.importorskip("matplotlib")

REPO = pathlib.Path(__file__).resolve().parents[4]
NOTEBOOK = REPO / "notebooks" / "distributions_lab.py"
FIGURES = ("D1_densities.png", "D1_densities_log.png", "D2_price_diff.png", "D3_smiles.png",
           "D4_greek_profiles.png")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
NUM = r"[-+]?[\d,]*\.?\d+(?:[eE][-+]?\d+)?"
S0, T0, R0, Q0, SIG0 = 100.0, 0.5, 0.03, 0.01, 0.2
F0 = S0 * math.exp((R0 - Q0) * T0)
NAMES = ("normal", "laplace", "t_trunc", "poisson_normal_mixture")

pytestmark = [pytest.mark.skipif(not NOTEBOOK.is_file(),
                                 reason="notebooks/ is not part of an installed dlab"),
              pytest.mark.slow]


def _oracle_laws():
    return {"normal": O.NormalZ(), "laplace": O.LaplaceZ(), "t_trunc": O.TruncTZ(4.0, 10.0),
            "poisson_normal_mixture": O.MixtureZ(1.0, -0.05, 0.1, 0.2, T0)}


def _f(s: str) -> float:
    return float(s.replace(",", ""))


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("distributions_figures")
    env = dict(os.environ)
    env.update({"DLAB_FIGURE_DIR": str(out), "PYTHONIOENCODING": "cp1252", "MPLBACKEND": "Agg"})
    src = str(REPO / "src")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (src, env.get("PYTHONPATH", "")) if p)
    t = time.perf_counter()
    res = subprocess.run([sys.executable, "-W", "error::RuntimeWarning", str(NOTEBOOK)],
                         cwd=str(out), capture_output=True, timeout=900, env=env)
    seconds = time.perf_counter() - t
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")[-3000:]
    return res.stdout.decode("utf-8").replace("\r\n", "\n"), out, seconds


def _search(pattern: str, text: str) -> re.Match:
    m = re.search(pattern, text, re.M)
    assert m, pattern
    return m


def test_notebook_writes_the_five_figures(run):
    stdout, out, _ = run
    assert sorted(p.name for p in out.iterdir()) == sorted(FIGURES)
    for name in FIGURES:
        p = out / name
        assert p.read_bytes()[:8] == PNG_MAGIC and p.stat().st_size > 10_000, name
        assert f"wrote {name}" in stdout
    heads = ["1. D1 densities", "2. D2 price difference", "3. D3 smiles", "4. D4 Greek profiles"]
    pos = [stdout.find(h) for h in heads]
    assert all(p >= 0 for p in pos) and pos == sorted(pos)


def test_every_caption_states_the_common_sigma(run):
    stdout = run[0]
    caps = [line for line in stdout.splitlines() if re.match(r"^D[1-4] \(Track D", line)]
    assert len(caps) == 4
    for cap in caps:
        assert "common σ (variance-matched)" in cap and "σ = 0.2" in cap
        assert "not its σ_total 0.229129" in cap


def test_d1_numbers_match_the_oracle_laws(run):
    stdout = run[0]
    s = SIG0 * math.sqrt(T0)
    for name, law in _oracle_laws().items():
        m = _search(rf"^D1 {name}: mu = ({NUM}); f_X\(0\) = ({NUM}); mass on grid = ({NUM}); "
                    rf"legend '.*: Q-model:law:{name}'$", stdout)
        mu = -law.log_mgf(s)
        assert_close(_f(m.group(1)), mu, rtol=1e-12, label=name)
        assert_close(_f(m.group(2)), math.exp(law.logpdf((0.0 - mu) / s)) / s, rtol=1e-10,
                     label=name)
        assert 0.999 < _f(m.group(3)) <= 1.0 + 1e-11


def test_d2_numbers_match_the_oracle(run):
    stdout = run[0]
    laws = _oracle_laws()
    for name in NAMES:
        m = _search(rf"^D2 {name}: (.*)$", stdout)
        vals = dict(re.findall(rf"K ({NUM}) ({NUM})", m.group(1)))
        assert len(vals) == 5
        for Ks, v in vals.items():
            K = _f(Ks)
            right = "call" if K >= F0 else "put"
            bs = O.bs_otm(S0, K, T0, R0, SIG0, Q0)
            if name == "normal":
                ref = 0.0
            elif name == "laplace":
                ref = O.laplace_price(S0, K, T0, R0, SIG0, Q0, right) - bs
            else:
                ref = O.law_otm_quad(laws[name], S0, K, T0, R0, SIG0, Q0, right) - bs
            assert_close(_f(v), ref, atol=1e-9, label=f"{name} K {K}")
    m = _search(rf"^D2 normal max \|law - BS\| = ({NUM})", stdout)
    assert _f(m.group(1)) <= 1e-12 * S0


def test_d3_numbers_match_the_oracle_smile(run):
    stdout = run[0]
    laws = _oracle_laws()
    for name in NAMES:
        m = _search(rf"^D3 {name}: (.*)$", stdout)
        got = [(_f(k), _f(v)) for k, v in re.findall(rf"k ({NUM}) ({NUM})", m.group(1))]
        ks = tuple(k for k, _ in got)
        assert_close(ks, O.SMILE_K, atol=1e-12)
        ref = O.law_smile(laws[name], S0, T0, R0, SIG0, Q0, O.SMILE_K)
        assert_close([v for _, v in got], ref, atol=1e-9, label=name)
    m = _search(rf"^D3 normal max \|IV - sigma\| = ({NUM})", stdout)
    assert _f(m.group(1)) <= 1e-10


def test_d4_numbers_match_the_closed_forms_and_the_oracle(run):
    stdout = run[0]
    laws = _oracle_laws()
    refs = {"normal": O.bs_greeks(S0, 100.0, T0, R0, SIG0, Q0, "call"),
            "laplace": O.laplace_greeks(S0, 100.0, T0, R0, SIG0, Q0)}
    for name in ("t_trunc", "poisson_normal_mixture"):
        refs[name] = O.law_greeks_quad(laws[name], S0, 100.0, T0, R0, SIG0, Q0)
    for name in NAMES:
        m = _search(rf"^D4 {name} at S = K = 100: delta ({NUM}); gamma ({NUM}); vega ({NUM}); "
                    rf"vanna ({NUM}); volga ({NUM}); charm ({NUM})$", stdout)
        ref = refs[name]
        delta = ref["delta"] if name == "normal" else ref["delta_call"]
        assert_close([_f(m.group(i)) for i in (1, 2, 3)], [delta, ref["gamma"], ref["vega"]],
                     rtol=1e-9, label=name)
        if name == "normal":
            # ATM-forward-ish cell: d2 = 0 exactly at S = K = 100 here, so BS vanna = volga = 0
            sT = SIG0 * math.sqrt(T0)
            d1 = (math.log(S0 / 100.0) + (R0 - Q0 + 0.5 * SIG0 ** 2) * T0) / sT
            assert_close(d1 - sT, 0.0, atol=1e-15)
            assert abs(_f(m.group(4))) <= 1e-6 and abs(_f(m.group(5))) <= 1e-4
            eq = math.exp(-Q0 * T0)
            pdf = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
            charm = (Q0 * eq * 0.5 * math.erfc(-d1 / math.sqrt(2.0))
                     - eq * pdf * (2.0 * (R0 - Q0) * T0 - (d1 - sT) * sT) / (2.0 * T0 * sT))
            assert_close(_f(m.group(6)), charm, rtol=1e-6)
    assert "warning:" not in stdout


def test_notebook_never_imports_dlab_tests():
    text = NOTEBOOK.read_text(encoding="utf-8")
    names = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names.append(node.module or "")
    assert names and not [n for n in names if n.startswith("dlab.tests")], names
    assert 'matplotlib.use("Agg")' in text


def test_notebook_runtime_is_reported(run):
    print(f"distributions_lab notebook runtime {run[2]:.1f} s")
    assert run[2] < 600.0
