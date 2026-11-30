"""BL-G18: input policy of the Bachelier lab (contract §0.1 R1, §0.2 D-inf, §0.5, §3.2 BL-G18).

R1 for the §0.5 kernels (all-0-d input: Python float; ndim >= 1: the broadcast shape, (1,) stays (1,)); NaN
propagates per cell; +/-inf, bools, None and strings raise ValueError naming the argument; n < 2, h <= 0,
c <= 0 (take-profit) raise naming them; dt missing raises; contract-term scalars refuse NaN and arrays.

Sources: Phase 8 interface contract §0.1 R1, §0.2, §0.5 (R1 scope), §3.1, §3.2 BL-G18; AGENTS.md hard rules.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.bachelier import bridge, carry, estimation, first_passage as fp, primes, replication, strategies

#: (function, valid scalar arguments, argument names) of the contract §0.5 R1 kernels of this package
KERNELS = [
    (fp.touch_prob, (0.5, 1.0, 1.0), ("c", "sigma_n", "T")),
    (fp.fp_density, (0.5, 0.5, 1.0), ("tau", "c", "sigma_n")),
    (fp.fp_cdf, (0.5, 0.5, 1.0), ("tau", "c", "sigma_n")),
    (fp.fp_mode, (0.5, 1.0), ("c", "sigma_n")),
    (fp.fp_median, (0.5, 1.0), ("c", "sigma_n")),
    (fp.truncated_mean, (0.5, 1.0, 1.0), ("c", "sigma_n", "T")),
    (fp.absorbed_density, (0.1, 0.5, 1.0, 1.0), ("x", "c", "sigma_n", "T")),
    (fp.no_touch_mass, (0.5, 1.0, 1.0), ("c", "sigma_n", "T")),
    (primes.prime_value, (0.2, 1.0, 1.0), ("m", "sigma_n", "T")),
    (bridge.normal_from_lognormal, (0.2, 100.0, 1.0), ("sigma_ln", "F", "T")),
    (bridge.lognormal_from_normal, (20.0, 100.0, 1.0), ("sigma_n", "F", "T")),
    (carry.directional_probability, (5.0, 20.0), ("drift", "sigma_T")),
    (carry.buyer_advantage, (5.0, 20.0), ("mu", "sigma_T")),
    (estimation.sigma_n_from_k, (5.0,), ("k",)),
    (estimation.k_from_sigma_n, (12.0,), ("sigma_n",)),
]
IDS = [k[0].__name__ for k in KERNELS]


@pytest.mark.parametrize("f, args, names", KERNELS, ids=IDS)
def test_r1_shapes(f, args, names):
    assert type(f(*args)) is float
    assert type(f(*(np.float64(a) for a in args))) is float
    for i in range(len(args)):
        one = list(args)
        one[i] = np.array([args[i]])
        out = f(*one)
        assert isinstance(out, np.ndarray) and out.shape == (1,), names[i]
    grid = list(args)
    grid[0] = np.full((2, 1), args[0])
    if len(args) > 1:
        grid[-1] = np.full((3,), args[-1])
    assert f(*grid).shape == ((2, 3) if len(args) > 1 else (2, 1))


@pytest.mark.parametrize("f, args, names", KERNELS, ids=IDS)
def test_nan_propagates_per_cell(f, args, names):
    for i in range(len(args)):
        cells = list(args)
        cells[i] = np.array([args[i], np.nan])
        out = f(*cells)
        assert np.isfinite(out[0]) and np.isnan(out[1]), names[i]


@pytest.mark.parametrize("f, args, names", KERNELS, ids=IDS)
@pytest.mark.parametrize("bad", [np.inf, -np.inf, True, None, "1.0"], ids=["inf", "-inf", "bool", "None", "str"])
def test_invalid_numbers_raise_naming_the_argument(f, args, names, bad):
    for i, name in enumerate(names):
        call = list(args)
        call[i] = bad
        with pytest.raises(ValueError, match=name):
            f(*call)
        if bad is True:
            call[i] = np.array([1.0, 2.0]) > 0
            with pytest.raises(ValueError, match=name):
                f(*call)


@pytest.mark.parametrize("f, args, i, name", [
    (fp.touch_prob, (0.5, -1.0, 1.0), 1, "sigma_n"), (fp.touch_prob, (0.5, 1.0, -1.0), 2, "T"),
    (fp.truncated_mean, (0.5, 1.0, -1.0), 2, "T"), (fp.absorbed_density, (0.1, 0.5, 0.0, 1.0), 2, "sigma_n"),
    (fp.absorbed_density, (0.1, 0.5, 1.0, 0.0), 3, "T"), (fp.relative_median, (0.5, 0.0, 1.0), 1, "sigma_n"),
    (fp.relative_median, (0.5, 1.0, 0.0), 2, "T"), (primes.prime_value, (0.2, -1.0, 1.0), 1, "sigma_n"),
    (primes.prime_series, (0.2, 0.0), 1, "sigma_T"), (carry.directional_probability, (1.0, 0.0), 1, "sigma_T"),
    (carry.buyer_advantage, (1.0, -2.0), 1, "sigma_T"), (bridge.normal_from_lognormal, (0.2, 0.0, 1.0), 1, "F"),
    (bridge.normal_from_lognormal, (-0.2, 1.0, 1.0), 0, "sigma_ln"),
    (bridge.normal_from_lognormal, (0.2, 1.0, 0.0), 2, "T"), (estimation.sigma_n_from_k, (-1.0,), 0, "k"),
])
def test_domain_violations_raise_naming_the_argument(f, args, i, name):
    with pytest.raises(ValueError, match=name):
        f(*args)


def test_result_functions_refuse_invalid_contract_terms():
    with pytest.raises(ValueError, match="n"):
        primes.call_of_more(1, 1.0, 1.0)
    for bad_n in (True, 2.0, "3", None):
        with pytest.raises(ValueError, match="n"):
            primes.call_of_more(bad_n, 1.0, 1.0)
    for bad_h in (0.0, -1.0, np.nan, np.inf, True):
        with pytest.raises(ValueError, match="h"):
            primes.prime(bad_h, 1.0, 1.0)
    for bad_c in (0.0, -0.5, np.nan):
        with pytest.raises(ValueError, match="c"):
            strategies.take_profit(bad_c, 1.0, 1.0)
    for fn in (primes.prime, primes.call_of_more, strategies.take_profit):
        first = 2 if fn is primes.call_of_more else 0.5
        with pytest.raises(ValueError, match="sigma_n"):
            fn(first, 0.0, 1.0)
        with pytest.raises(ValueError, match="T"):
            fn(first, 1.0, 0.0)
        with pytest.raises(ValueError, match="sigma_n"):
            fn(first, np.array([1.0]), 1.0)
    with pytest.raises(ValueError, match="sigma_n"):
        primes.atm_quantities(-1.0, 1.0)
    with pytest.raises(ValueError, match="T"):
        primes.atm_quantities(1.0, np.nan)
    with pytest.raises(ValueError, match="c"):
        fp.first_passage(np.inf, 1.0, 1.0)
    with pytest.raises(ValueError, match="terms"):
        primes.prime_series(0.1, 1.0, terms=5)
    with pytest.raises(ValueError, match="form"):
        carry.buyer_advantage(1.0, 1.0, form="paper")
    with pytest.raises(ValueError, match="n"):
        carry.carry_per_day(25.0, 17.0, 0)


def test_estimators_refuse_bad_series_and_units():
    X = np.arange(10.0)
    for fn in (estimation.sigma_n_hat, estimation.k_hat, estimation.normality_ratio):
        with pytest.raises(TypeError):
            fn(X)                                         # dt is keyword-only and has no default (BA-16)
        for bad in (None, 0.0, -1.0, np.nan, np.inf, True):
            with pytest.raises(ValueError, match="dt"):
                fn(X, dt=bad)
        with pytest.raises(ValueError, match="X"):
            fn(np.array([1.0, 2.0]), dt=1.0)
        with pytest.raises(ValueError, match="X"):
            fn(np.array([1.0, np.inf, 2.0, 3.0]), dt=1.0)
        with pytest.raises(ValueError, match="X"):
            fn(np.ones((3, 3)), dt=1.0)
        with pytest.raises(ValueError, match="X"):
            fn([True, False, True], dt=1.0)
    with pytest.raises(ValueError, match="days_per_year"):
        estimation.per_sqrt_day_to_per_sqrt_year(1.0, days_per_year=0)


def test_hedging_illustration_refuses_bad_inputs():
    good = dict(sigma_n=10.0, T=1.0, K=100.0, F0=100.0, mu=0.0, financing_rate=0.0, n_rebalances=(2, 4),
                n_paths=10)
    with pytest.raises(TypeError):
        replication.hedging_illustration(**{k: v for k, v in good.items() if k != "mu"})   # explicit drift
    for key, bad in (("sigma_n", 0.0), ("T", -1.0), ("K", np.inf), ("mu", np.nan), ("financing_rate", True),
                     ("transaction_cost", -0.01), ("n_paths", 1), ("n_paths", 10.0), ("n_rebalances", (2, 3)),
                     ("n_rebalances", ()), ("n_rebalances", (0,)), ("n_rebalances", "4"), ("n_rebalances", (4, 4))):
        with pytest.raises(ValueError, match=key):
            replication.hedging_illustration(**{**good, key: bad})
    with pytest.raises(ValueError, match="seed"):
        replication.hedging_illustration(**good, seed=-1)
