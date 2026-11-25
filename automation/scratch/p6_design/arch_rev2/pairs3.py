PAIRS = [
(r"""tails at R 1e2/1e4/1e6 2.3526e-2 / 1.2394e-3 / 6.5048e-5 (RV-05, RV-15) | rel 1e-12 / 1e-10 |""",
 r"""tails at R 1e2/1e4/1e6 2.3526e-2 / 1.2394e-3 / 6.5048e-5 (RV-05, RV-15) | rel 1e-11 vs the in-test oracle (k ≤ 5; ≥ the 1.75e-12 cross-scipy spread of `betainc`) / 1e-10 |"""),
(r"""### 8.2 Acceptance (tests/roughvol/: test_kernel.py, test_forecast.py, test_rfsv_forecaster.py, test_rfsv_provider.py, test_rolling_h.py, test_benchmarks.py, test_evaluate.py, test_horse_race.py, test_longmemory.py)""",
 r"""### 8.2 Acceptance (tests/roughvol/: test_kernel.py, test_forecast.py, test_rfsv_forecaster.py, test_rfsv_provider.py, test_rolling_h.py, test_benchmarks.py, test_evaluate.py, test_backtest_wiring.py, test_rfsv_evaluator.py, test_horse_race.py, test_longmemory.py)
Goldens printed below are documentation; every test recomputes its expected values with `_p6_oracle` inside the
test (§1.4). Rows G09 / G10 at rel 1e-12 compare the library with the in-test oracle on the same venv."""),
(r"""C.1), [X] kernel weights, and the synthetic P table printed by `BacktestTable.table()`. Captions say "synthetic" and
carry only computed numbers. Real-data panels are data-gated (runbook).""",
 r"""C.1), [X] kernel weights, the split-sample H table (Table B.2 analogue, `split_sample_H` on synthetic paths), and the
synthetic P table printed by `BacktestTable.table()` (targets `log_var` and `total_var`). Captions say "synthetic" and
carry only computed numbers. Real-data panels are data-gated (runbook §1.5 (6)): the notebook reads an optional
`$DLAB_RV_CSV` through `data.io.rv_series_from_pandas` and `prepare_rv`, and otherwise prints "data-gated:
DLAB_RV_CSV not set"."""),
]
