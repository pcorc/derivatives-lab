"""Phase 8 test-suite hygiene: no silent skips left over from build-time gating (review R5-07, carried).

During the Phase 8 build tests were written before the modules they exercise (contract §13.2), and the package
hygiene scans guarded their "files exist" checks with G-gate vacuity skips until G10 (§1.3). Once the modules
exist such guards turn a rename or an ImportError raised inside a module into a SKIPPED report, not a FAILED
one. This scan (AST, so prose and strings are ignored) of the Phase 8 test files — ``tests/{bachelier,meanvar,
identification,regimes,dgraph,risk}/``, the Phase 8 files in ``tests/{heston,statarb,greeks,viz,econometrics}/``
and ``tests/infra/test_p8_*.py`` — asserts:

- ``pytest.importorskip`` only ever names an optional third-party extra (matplotlib, pandas, statsmodels,
  arch, or a submodule of one), never ``dlab.*``;
- every ``pytest.skip(...)`` / ``pytest.mark.skipif(..., reason=...)`` reason is a literal string that is
  data-gated (starts with "data-gated"; runbook ``docs/runbooks/phase8_data_gated.md``), names a missing
  installed extra ("missing extra: cvxpy" / "matplotlib"), or concerns an installed copy without the repository
  files (contains "installed"); the §1.3 G-gate vacuity reasons were deleted at G10, so a reason that names a
  gate now fails;
- no bare ``@pytest.mark.skip`` / ``pytest.mark.skipif`` attribute (used without a call, so with no reason).

The scanner is the Phase 6 one (``tests/infra/test_p6_test_hygiene.py``), self-checked there, widened here by
one extra: Phase 8 adds the optional ``cvxpy`` backend (``require_extra("opt")``, MV3(f)), so a "missing extra:
cvxpy" reason and ``importorskip("cvxpy")`` are accepted (contract §13.4).

Sources: Phase 8 interface contract §1.3, §11 ("tests/infra/test_p8_test_hygiene.py"), §13.4 (test hygiene);
Phase 6 ``tests/infra/test_p6_test_hygiene.py``; Phase 7 ``tests/infra/test_p7_test_hygiene.py``.
"""
from __future__ import annotations

import pathlib
import re

import pytest

from dlab.tests.infra.test_p6_test_hygiene import skip_findings

TESTS = pathlib.Path(__file__).resolve().parents[1]
#: the Phase 8 extra beyond the Phase 6 scanner's list (MV3(f); §13.4 "missing extra: cvxpy")
_CVXPY_OK = (re.compile(r"\('missing extra: cvxpy[^']*'\) is neither"),
             re.compile(r"importorskip\('cvxpy(\.[A-Za-z_.]+)?'\) is not an optional extra"))
#: contract §11: the new Phase 8 test packages (scanned whole)
P8_FOLDERS = ("bachelier", "meanvar", "identification", "regimes", "dgraph", "risk")
#: contract §11: the Phase 8 files in existing test packages (contract §5.2, §6.2, §7.2, §8.2, §9.2, §10.2)
P8_FILES = {
    "heston": ("test_h93_table1.py", "test_h93_cumulants.py", "test_h93_density.py", "test_h93_anchors.py",
               "test_h93_input_policy.py"),
    "statarb": ("test_corr_pca.py", "test_mp.py", "test_factor_count.py", "test_eigenportfolios.py",
                "test_alignment.py", "test_factor_residuals.py", "test_ou_fit.py", "test_rolling_s_score.py",
                "test_band_signals.py", "test_coint_gate.py", "test_ec7_migration.py", "test_half_life_fix.py",
                "test_statarb_p8_input_policy.py", "test_t4_planted.py", "test_hedge_tracking.py",
                "test_statarb_p8_hygiene.py", "test_eg_delegation.py"),
    "greeks": ("test_shadow_surface.py", "test_shadow_surface_book.py"),
    "econometrics": ("test_ols_multi.py",),
    "viz": ("test_bachelier_plot_data.py", "test_bachelier_figures.py", "test_bachelier1900_notebook.py",
            "test_meanvar_plot_data.py", "test_meanvar_figures.py", "test_markowitz1952_notebook.py",
            "test_heston93_plot_data.py", "test_heston93_figures.py", "test_heston1993_notebook.py",
            "test_mc_lab_plot_data.py", "test_master_charts_notebook.py", "test_statarb_plot_data.py",
            "test_statarb_lab_notebook.py", "test_identification_plot_data.py",
            "test_identification_lab_notebook.py", "test_greeks_plot_data.py", "test_greeks_figures.py",
            "test_greeks_labs_notebook.py", "test_dgraph_plot_data.py", "test_dgraph_figures.py",
            "test_dgraph_dashboard.py", "test_relationship_graph_notebook.py", "test_volforecast_plot_data.py",
            "test_volforecast_figures.py", "test_volforecast_dashboard.py",
            "test_volforecast_figures_notebook.py", "test_risk_plot_data.py", "test_risk_lab_notebook.py"),
}


def p8_skip_findings(source: str) -> list[str]:
    """The Phase 6 scanner's findings minus the sanctioned Phase 8 ``cvxpy`` extra."""
    return [f for f in skip_findings(source) if not any(r.search(f) for r in _CVXPY_OK)]


def p8_test_files() -> list[pathlib.Path]:
    files: list[pathlib.Path] = []
    for folder in P8_FOLDERS:
        files += sorted(p for p in (TESTS / folder).rglob("*.py") if p.name != "__init__.py")
    for folder, names in P8_FILES.items():
        files += [TESTS / folder / n for n in names]
    files += sorted((TESTS / "infra").glob("test_p8_*.py"))
    files += sorted((TESTS / "_p8_oracle").glob("*.py"))
    return files


def test_the_scan_covers_the_phase8_test_files():
    files = p8_test_files()
    assert all(p.is_file() for p in files), [str(p) for p in files if not p.is_file()]
    names = {p.relative_to(TESTS).as_posix() for p in files}
    for must in ("bachelier/test_bachelier_hygiene.py", "bachelier/test_price_forward.py",
                 "meanvar/test_meanvar_hygiene.py", "meanvar/test_cvxpy_backend.py",
                 "identification/test_identification_pit.py", "regimes/test_flip.py",
                 "dgraph/test_a10_continuous.py", "risk/test_var_pit.py", "heston/test_h93_density.py",
                 "statarb/test_rolling_s_score.py", "greeks/test_shadow_surface.py",
                 "econometrics/test_ols_multi.py", "viz/test_risk_lab_notebook.py",
                 "infra/test_p8_imports.py", "infra/test_p8_labels.py", "infra/test_p8_contract.py",
                 "infra/test_p8_test_hygiene.py", "infra/test_p8_oracle_bachelier.py"):
        assert must in names, must
    # every Phase 8 test package is non-empty and the scan is not vacuous
    for folder in P8_FOLDERS:
        assert any(p.parent.name == folder or folder in p.parts for p in files), folder
    assert len(files) >= 150, len(files)


def test_the_scanner_flags_a_g10_vacuity_skip():
    src = 'import pytest\ndef test_a(absent):\n    pytest.skip(f"G10: {absent} not landed yet")\n'
    found = p8_skip_findings(src)
    assert len(found) == 1 and "build gate" in found[0], found


def test_the_scanner_accepts_the_missing_extra_reasons():
    src = ('import pytest\n'
           'def test_a():\n    pytest.skip("missing extra: cvxpy")\n'
           'def test_b():\n    pytest.skip("missing extra: matplotlib")\n'
           'def test_c():\n    pytest.skip("data-gated: the 1894-1898 Rente columns")\n')
    assert p8_skip_findings(src) == [], p8_skip_findings(src)
    assert len(p8_skip_findings(src.replace("missing extra: cvxpy", "cvxpy broken"))) == 1


@pytest.mark.parametrize("path", p8_test_files(), ids=lambda p: p.relative_to(TESTS).as_posix())
def test_phase8_tests_never_skip_on_internal_modules_or_build_gates(path):
    found = p8_skip_findings(path.read_text(encoding="utf-8"))
    assert not found, f"{path.relative_to(TESTS).as_posix()}: {found}"
