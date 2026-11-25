PAIRS = [
("""| **Lead** | G0: branch; `[stats]` install and CI leg; pyproject marker; package `__init__.py` files (§1.2); `tests/_p6_oracle.py` [N]; ERRATA §0.4 + counts + id map; `docs/runbooks/phase6_data_gated.md` [N]. G9: `structures/__init__.py` (ladder export). G10: every package `__init__.py` (exports only), `src/dlab/__init__.py`, `greeks/__init__.py`, `viz/__init__.py`; `CHANGELOG.md`, `IMPLEMENTATION_PLAN.md`, `docs/TRACEABILITY.md`, `docs/conventions.md`, `docs/papers/2014-gjr-volatility-is-rough.md`, `README.md`, `docs/contracts/phase6_contract.md`, `_version.py`, regenerated figures | `infra/test_p6_oracle.py`, `infra/test_p6_imports.py`, `infra/test_p6_labels.py`, `infra/test_p6_contract.py`, the five hygiene files (§1.3); targeted edits (G9 / G10 only): `infra/test_repo_hygiene.py` (facade list), `infra/test_p4_imports.py`, `structures/test_invariant_battery.py`, `structures/test_roll_existence.py` (remove the placeholder) |""",
 """| **Lead** | G0: branch; `[stats]` install and CI leg; pyproject marker; package `__init__.py` files (§1.2); the `structures/ladder.py` **stub** and `structures/__init__.py` ladder import (§1.2; B9 owns `ladder.py` from then on); ERRATA §0.4 + counts + id map; `docs/runbooks/phase6_data_gated.md` [N]. G0-econ … G0-greeks: `tests/_p6_oracle/` package [N] (one module per domain, §1.4) and proposal merges during the waves. G9: `structures/_schema.py` / `structures/marks.py` docstring text (§10.6). G10: every package `__init__.py` (exports only), `src/dlab/__init__.py`, `greeks/__init__.py`, `viz/__init__.py`; `CHANGELOG.md`, `IMPLEMENTATION_PLAN.md`, `docs/TRACEABILITY.md`, `docs/conventions.md`, `docs/papers/2014-gjr-volatility-is-rough.md`, `README.md`, `docs/contracts/phase6_contract.md`, `_version.py`, regenerated figures | `infra/test_p6_oracle_{econ,garch,eval,dist,rough,greeks}.py`, `infra/test_p6_imports.py`, `infra/test_p6_labels.py`, `infra/test_p6_contract.py`, `infra/test_p6_test_hygiene.py`, the five hygiene files (§1.3); targeted edits: `infra/test_p4_imports.py` (G0: `INIT_ORDER` / `EXPORTS` ladder entry), `infra/test_repo_hygiene.py` (G10: facade list), `structures/test_invariant_battery.py` and `structures/test_roll_existence.py` (G9: remove the placeholder) |"""),
("""| **B2** econometrics II | `econometrics/_result.py`, `econometrics/timeseries_tests.py` [N]; `statarb/hedge_ratios.py` [X] (`_engle_granger` only) |""",
 """| **B2** econometrics II | `econometrics/_result.py`, `econometrics/timeseries_tests.py` [N]; `statarb/hedge_ratios.py` [X] (`_engle_granger` only, plus the comment / docstring text at lines 67 and 106 if G0 confirms MacKinnon 1991, §0.4) |"""),
("""| **B5** volforecast evaluation | `volforecast/evaluation.py`, `bridge.py`, `providers.py`, `vrp.py` [N] | `volforecast/test_losses.py`, `test_mincer_zarnowitz.py`, `test_diebold_mariano.py`, `test_proxies.py`, `test_rolling_origin.py`, `test_evaluate.py`, `test_evaluate_pit.py`, `test_bridge.py`, `test_providers.py`, `test_vrp.py` |""",
 """| **B5** volforecast evaluation | `volforecast/evaluation.py`, `bridge.py`, `providers.py`, `vrp.py` [N]; wave 3: `notebooks/volforecast_lab.py` [N] (§6.2b) | `volforecast/test_losses.py`, `test_mincer_zarnowitz.py`, `test_diebold_mariano.py`, `test_proxies.py`, `test_rolling_origin.py`, `test_evaluate.py`, `test_evaluate_pit.py`, `test_volforecast_pit.py` (after G4), `test_bridge.py`, `test_providers.py`, `test_vrp.py`; `viz/test_volforecast_notebook.py` |"""),
("""| `roughvol/test_kernel.py`, `test_forecast.py`, `test_rfsv_forecaster.py`, `test_rfsv_provider.py`, `test_rolling_h.py`, `test_benchmarks.py`, `test_evaluate.py`, `test_horse_race.py`, `test_longmemory.py`;""",
 """| `roughvol/test_kernel.py`, `test_forecast.py`, `test_rfsv_forecaster.py`, `test_rfsv_provider.py`, `test_rolling_h.py`, `test_benchmarks.py`, `test_evaluate.py`, `test_backtest_wiring.py`, `test_rfsv_evaluator.py`, `test_horse_race.py`, `test_longmemory.py`;"""),
("""| **B9** ladder | `structures/ladder.py` [N]; `structures/roll.py`, `structures/pricing.py` [X] (`solve_plug` range guard and `deep_leg_check` quotes branch only) |""",
 """| **B9** ladder | `structures/ladder.py` (replaces the G0 stub; same `__all__`); `structures/roll.py`, `structures/pricing.py` [X] (`solve_plug` range guard and `deep_leg_check` quotes branch only) |"""),
("""0. **G0 (lead, before any builder starts):** branch from the P5 close-out commit; §0.6 re-verified; `[stats]` install and
   baseline counts; CI leg and marker; package and test-package `__init__` files; hygiene scans; `_p6_oracle` + self-test;
   ERRATA §0.4 + counts + the id map applied to this file; runbook. Verify `[plot]` in `.venv`.""",
 """0. **G0 (lead, before any builder starts):** branch from the P5 close-out commit; §0.6 re-verified (including
   `check_chain`'s Finding fields and the G15 measured magnitudes); `[stats]` install (or the Anaconda / scratch-venv
   fallback) and baseline counts; CI leg and marker; package and test-package `__init__` files; the `structures/ladder.py`
   stub with the `INIT_ORDER` / `EXPORTS` / `structures/__init__` edits (§1.2); hygiene scans with G-gate vacuity skips;
   ERRATA §0.4 + counts + the id map applied to this file; the MacKinnon (1991) check; runbook. Verify `[plot]` in
   `.venv`. **Oracle sub-gates** (§1.4) follow in this order, each with its self-test green on both venvs:
   **G0-econ** (starts B1, B2), **G0-dist** (starts B3), **G0-garch** (starts B4), **G0-eval** (B5's goldens),
   **G0-rough** (starts B6, B7's goldens), **G0-greeks** (starts B8, B9's goldens). A builder may draft API skeletons
   and test scaffolds before its sub-gate but asserts no golden until it lands."""),
("""   - **B6**: fbm, rfsv, bias, adapters (no gate dependency); scaling after G1a → **G6**.
   - **B7**: kernel, c(H), E11 / E12, longmemory (no dependency); benchmarks after G2; forecasters / provider after G4a;
     evaluate after G5; horse race and rolling-H after G6 → **G7**.
   - **B8**: surfaces (no dependency); shadow after G1a → **G8**.
   - **B9**: ladder, interpolant check, LadderPricer, the two Phase 4 edits (prepared against scratch copies and landed in
     one step, then `tests/structures/*`, `infra/test_p4_imports.py` and `tests/exposure/*` on both venvs) → **G9**; the
     lead's §10.6 switch follows immediately.
3. **Wave 2.** After **G4**: **B1** `garch_spec` → **G1b**; the EWMA covariance wiring test (B1) after G4.
4. **Wave 3.** After **G3**: **B3** figures D1–D4. After **G6** and **G7**: **B7** roughvol figures.""",
 """   - **B5** also writes `test_volforecast_pit.py` after G4 (part of G5).
   - **B6**: fbm, rfsv, bias, adapters (after G0-rough); scaling and `split_sample_H` after G1a → **G6**.
   - **B7**: kernel, c(H), E11 / E12 (after G0-rough); longmemory after G2 and G1a (`acf`, OLS); benchmarks after G2 and
     G1a; fixed-H forecasters / provider after G4a; the trailing-H default after G6 (`fit_scaling`); evaluate,
     `backtest` and the RFSV-through-evaluator test (G30) after G5 and G6; horse race and rolling-H after G6 → **G7**.
   - **B8**: surfaces (after G0-greeks); shadow after G1a → **G8**.
   - **B9**: ladder (replacing the G0 stub), interpolant check, LadderPricer, the two Phase 4 edits (the Phase 4 edits
     prepared against scratch copies and landed in one step, then `tests/structures/*`, `infra/test_p4_imports.py` and
     `tests/exposure/*` on both venvs) → **G9**. The lead's §10.6 switch follows immediately. `tests/infra` stays green
     throughout because the stub already satisfies the P4 pins.
3. **Wave 2.** After **G4**: **B1** `garch_spec` → **G1b**; the EWMA covariance wiring test (B1) after G4.
4. **Wave 3.** After **G3**: **B3** figures D1–D4. After **G6** and **G7**: **B7** roughvol figures and the notebook.
   After **G1b**, **G2** and **G5**: **B5** `notebooks/volforecast_lab.py` (§6.2b)."""),
("""- **Slow and performance:** `-m "not slow"` while iterating; each builder runs its own `slow` tests once before
  announcing its gate and reports the timings.
- **Before finishing (lead only):** both venvs with `-W error::RuntimeWarning`, then `.venv/Scripts/python
  tools/trace_check.py`.""",
 """- **Slow and performance:** `-m "not slow"` while iterating; each builder runs its own `slow` tests once before
  announcing its gate and reports the timings.
- **Warnings as errors (every builder, before every gate):** run your own folders on **both** venvs with
  `-W error::RuntimeWarning` (e.g. `.venv/Scripts/python -m pytest -q -W error::RuntimeWarning <paths>`). The scipy
  1.11 SLSQP clip warning and `log` / `exp` / division warnings must be handled in the library (VF4), not discovered at
  G10.
- **Before finishing (lead only):** both venvs, full suite, with `-W error::RuntimeWarning`, then `.venv/Scripts/python
  tools/trace_check.py`. No `tests/infra` failure is expected at any point between G0 and G10."""),
("""- **`[stats]` oracle tests** live in `tests/stats_oracles/`, are marked `stats_oracle`, call `pytest.importorskip` at
  module level, pass **every** tuning keyword explicitly (reader 1 could not run either package: the defaults below are
  unconfirmed and must never be relied on — HAC `use_correction`, `adfuller` maxlag / autolag, `kpss` nlags,
  `acorr_ljungbox` lags, `het_arch` nlags, `coint` critical-value nobs, `arch`'s backcast τ / λ, its GJR pre-sample bc/2,
  its variance bounds), and report a confirmed or refuted convention in the test docstring.""",
 """- **`[stats]` oracle tests** live in `tests/stats_oracles/`, are marked `stats_oracle`, call `pytest.importorskip` at
  module level and pass **every** tuning keyword explicitly. The statsmodels defaults were confirmed by the Revision 2
  critic (§1.1 list: HAC / cluster corrections, `adfuller` maxlag cap and autolag, `kpss` HFO, LB / ARCH-LM default lags,
  `het_arch` LM, `coint` critical values at len(y) − 1); cite that list in the docstring. The `arch` conventions are
  still unconfirmed and must never be relied on (backcast τ / λ, the GJR pre-sample bc/2, variance bounds, the
  constant-mean backcast): each test reports them as confirmed or refuted. Third-party calls run inside
  `warnings.catch_warnings()` with `simplefilter("ignore")`, so that only dlab code faces `-W error`.
- **Test hygiene (Phase 5 review R5-07, carried; enforced at G10 by `infra/test_p6_test_hygiene.py`).** Never
  `pytest.importorskip("dlab...")` and never skip because a dlab module or gate is missing: a test written before its
  upstream gate fails until the gate lands, which is the point. Skip / skipif reasons start with "data-gated"
  (runbook), name a missing installed extra, or (only the §1.3 vacuity checks, deleted at G10) name a G-gate.
- **Oracle additions.** A golden needed beyond `_p6_oracle`'s list goes through a proposal file in
  `scratchpad/p6_oracle_proposals/` (§1.4); never compute it in your own test module from your own library code."""),
("""- **Tolerances.** `assert_close` with atol / rtol; never exact float equality ("deterministic" means rtol 1e-15 or atol
  1e-15); convergence as an order (`loglog_slope`); spec 4- or 6-dp strings are documentation. Optimizer outputs are""",
 """- **Tolerances.** `assert_close` with atol / rtol; never exact float equality ("deterministic" means rtol 1e-15 or atol
  1e-15); convergence as an order (`loglog_slope`); spec 4- or 6-dp strings, and this contract's printed goldens, are
  documentation. Tests compare against `_p6_oracle` values computed **in the test**. A stored constant compared across
  venvs uses at least rel 1e-11 (scipy `betainc` spreads 1.75e-12 between 1.11 and 1.18). Optimizer outputs are"""),
("""  - Rolling evaluations use a refit cadence; full-history refits are `slow` (≈ 33 s per model at 4000 origins with refits
    every origin).""",
 """  - GARCH rolling evaluations use a refit cadence; GARCH refits at every origin are `slow` (≈ 33 s per model at 4000
    origins). AR / HAR refits at every origin (YW / OLS on 500 points) are cheap and are `backtest`'s paper default
    (`refit_every=1`)."""),
("""  - Variance-swap and display literals (365, 252, ×100, ×0.01) only through `core.daycount` / `greeks.units` /
    `volforecast.base` constants (hygiene scans).""",
 """  - Variance-swap and display literals (365, 252, ×100, ×0.01) only through `core.daycount` / `greeks.units` /
    `volforecast.base` constants (hygiene scans).
  - `infra/test_repo_hygiene.py`'s optional-import regex scans raw text, docstrings included: never start a docstring or
    comment line with `import` or `from` followed by `pandas`, `matplotlib`, `statsmodels`, `arch` or `cvxpy` (write
    "the `arch` package's `arch_model`" instead of "from arch import arch_model").
  - Every slice of a dated series goes through `volforecast.base.session_dates` (VF12): never compare a date-only asof
    with raw `datetime64[us]` stamps.
  - Structures hygiene bans the identifiers `n_nodes` and `u_max` (B9: use `ladder_size`; dict-key strings are fine)."""),
]
