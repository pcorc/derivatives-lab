"""Phase 7 test-suite hygiene: no silent skips left over from build-time gating (review R5-07, carried).

During the Phase 7 build tests were written before the modules they exercise (contract §13.2), and the package
hygiene scans guarded their "files exist" checks with G-gate vacuity skips until G10 (§1.3). Once the modules
exist such guards turn a rename or an ImportError raised inside a module into a SKIPPED report, not a FAILED
one. This scan (AST, so prose and strings are ignored) of the Phase 7 test files — ``tests/{calibration,rates,
heston}/``, the Phase 7 files in ``tests/{vol,paths,varswaps,attribution,structures,viz,catalog}/`` and
``tests/infra/test_p7_*.py`` — asserts:

- ``pytest.importorskip`` only ever names an optional third-party extra (matplotlib, pandas, statsmodels,
  arch, or a submodule of one), never ``dlab.*``;
- every ``pytest.skip(...)`` / ``pytest.mark.skipif(..., reason=...)`` reason is a literal string that is
  data-gated (starts with "data-gated"; runbook ``docs/runbooks/phase7_data_gated.md``), names a missing
  installed extra, or concerns an installed copy without the repository files (contains "installed"); the
  §1.3 G-gate vacuity reasons were deleted at G10, so a reason that names a gate now fails;
- no bare ``@pytest.mark.skip`` / ``pytest.mark.skipif`` attribute (used without a call, so with no reason).

The scanner is the Phase 6 one (``tests/infra/test_p6_test_hygiene.py``), self-checked there.

Sources: Phase 7 interface contract §1.3, §11 ("tests/infra/test_p7_test_hygiene.py"), §13.4 (test hygiene);
Phase 6 ``tests/infra/test_p6_test_hygiene.py``.
"""
from __future__ import annotations

import pathlib

import pytest

from dlab.tests.infra.test_p6_test_hygiene import skip_findings

TESTS = pathlib.Path(__file__).resolve().parents[1]
P7_FOLDERS = ("calibration", "rates", "heston")
P7_FILES = {
    "vol": ("test_surface_build.py", "test_surface_forward.py", "test_surface_iv.py", "test_surface_interp.py",
            "test_surface_arbitrage.py", "test_surface_time.py", "test_surface_beta.py",
            "test_surface_otm_price.py", "test_surface_labels.py", "test_surface_input_policy.py",
            "test_surface_perf.py", "test_sabr_formula.py", "test_sabr_atm.py", "test_sabr_alpha.py",
            "test_sabr_price.py", "test_sabr_deltas.py", "test_sabr_vegas.py", "test_sabr_risks.py",
            "test_sabr_density.py", "test_sabr_backbone.py", "test_sabr_input_policy.py",
            "test_sabr_vs_exact_mc.py", "test_vol_p7_hygiene.py"),
    "paths": ("test_hedge_cv.py", "test_gamma_cv.py", "test_se_ladder.py", "test_hedge_cv_bug04.py",
              "test_hedge_cv_input_policy.py"),
    "varswaps": ("test_convexity_laplace.py", "test_convexity_moments.py", "test_vol_swap_strike.py",
                 "test_brockhaus_long.py", "test_discrete_floor.py", "test_capped_variance.py",
                 "test_convexity_mc.py", "test_convexity_input_policy.py"),
    "attribution": ("test_recalibration.py", "test_recalibration_nontautological.py",
                    "test_recalibration_end_to_end.py", "test_recalibration_hygiene.py"),
    "structures": ("test_calibrated_surface_adapter.py",),
    "viz": ("test_varswaps_f5_plot_data.py", "test_varswaps_f5_figure.py", "test_calibration_plot_data.py",
            "test_calibration_figures.py", "test_q_calibration_notebook.py"),
    "catalog": ("test_bug_catalog.py",),
}


def p7_test_files() -> list[pathlib.Path]:
    files: list[pathlib.Path] = []
    for folder in P7_FOLDERS:
        files += sorted((TESTS / folder).rglob("test_*.py"))
    for folder, names in P7_FILES.items():
        files += [TESTS / folder / n for n in names]
    files += sorted((TESTS / "infra").glob("test_p7_*.py"))
    return files


def test_the_scan_covers_the_phase7_test_files():
    files = p7_test_files()
    assert all(p.is_file() for p in files), [str(p) for p in files if not p.is_file()]
    names = {p.relative_to(TESTS).as_posix() for p in files}
    for must in ("calibration/test_calibration_hygiene.py", "calibration/test_harness_merton.py",
                 "rates/test_rates_hygiene.py", "rates/test_box_waterfall.py", "heston/test_price_grid.py",
                 "vol/test_surface_build.py", "vol/test_sabr_formula.py", "paths/test_se_ladder.py",
                 "varswaps/test_vol_swap_strike.py", "attribution/test_recalibration.py",
                 "structures/test_calibrated_surface_adapter.py", "viz/test_q_calibration_notebook.py",
                 "infra/test_p7_contract.py", "infra/test_p7_oracle_heston.py", "infra/test_p7_test_hygiene.py"):
        assert must in names, must
    assert len(files) >= 100, len(files)


def test_the_scanner_flags_a_g10_vacuity_skip():
    src = 'import pytest\ndef test_a(absent):\n    pytest.skip(f"G10: {absent} not landed yet")\n'
    found = skip_findings(src)
    assert len(found) == 1 and "build gate" in found[0], found


@pytest.mark.parametrize("path", p7_test_files(), ids=lambda p: p.relative_to(TESTS).as_posix())
def test_phase7_tests_never_skip_on_internal_modules_or_build_gates(path):
    found = skip_findings(path.read_text(encoding="utf-8"))
    assert not found, f"{path.relative_to(TESTS).as_posix()}: {found}"
