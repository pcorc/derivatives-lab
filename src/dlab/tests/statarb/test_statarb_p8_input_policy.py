"""Input policy of the Phase 8 statarb functions (Phase 8 contract §0.2 D-inf, §0.5 validation, §6.2 SA-G18).

One table: every public function refuses ±inf, bools and bad windows / counts with a ValueError naming the
argument; ``window < 2`` and ``k > min(N, T − 1)`` raise naming them; contract terms (dt, level, thresholds,
sigma2) refuse NaN. The "no 252 literal" rule is the hygiene scan (``test_statarb_p8_hygiene.py``); here a
source check confirms that annualization goes through ``SESSIONS_PER_YEAR``.

Sources: Phase 8 interface contract §0.2 (D-inf, bools), §0.3 SA5, §0.5, §6.2 SA-G18.
"""
from __future__ import annotations

import inspect
import math

import numpy as np
import pytest

from dlab.statarb import cointegration as C
from dlab.statarb import factors as Fm
from dlab.tests._p8_oracle import statarb as O

R, _B, _F = O.planted_factor_returns(120, 8, 2, 0.6, 5)
R = R * 0.01
P = Fm.corr_pca(R)
EP = Fm.eigenportfolios(P, 2)
FR = np.asarray(Fm.factor_returns(R, EP))
X2 = np.array(O._X2)
S = np.array(O._BAND_PATH)
y, x = O.coint_level100_fixture(200)


def _inf(a, i=0):
    a = np.array(a, dtype=float, copy=True)
    a.flat[i] = np.inf
    return a


CASES = [
    # (id, callable, argument name the message must contain)
    ("corr_pca R inf", lambda: Fm.corr_pca(_inf(R)), "R"),
    ("corr_pca R bool", lambda: Fm.corr_pca(R > 0), "R"),
    ("corr_pca missing", lambda: Fm.corr_pca(R, missing="drop"), "missing"),
    ("mp_edges q inf", lambda: Fm.marchenko_pastur_edges(math.inf), "q"),
    ("mp_edges q bool", lambda: Fm.marchenko_pastur_edges(True), "q"),
    ("mp_pdf sigma2 nan", lambda: Fm.marchenko_pastur_pdf(1.0, 0.2, sigma2=-1.0), "sigma2"),
    ("n_factors sigma2 nan", lambda: Fm.n_factors(P.eigenvalues, 120, n_assets=8, sigma2=math.nan), "sigma2"),
    ("n_factors eigenvalues inf", lambda: Fm.n_factors(_inf(P.eigenvalues), 120, n_assets=8), "eigenvalues"),
    ("eigenportfolios k too large", lambda: Fm.eigenportfolios(P, 9), "k"),
    ("eigenportfolios k zero", lambda: Fm.eigenportfolios(P, 0), "k"),
    ("eigenportfolios k bool", lambda: Fm.eigenportfolios(P, True), "k"),
    ("factor_returns R inf", lambda: Fm.factor_returns(_inf(R), EP), "R"),
    ("align V_new inf", lambda: Fm.align_eigenvectors(EP.vectors, _inf(EP.vectors)), "V_new"),
    ("factor_residuals F inf", lambda: Fm.factor_residuals(R, _inf(FR)), "F"),
    ("factor_residuals R bool", lambda: Fm.factor_residuals(R > 0, FR), "R"),
    ("ou X inf", lambda: C.ou_from_ar1(_inf(X2)), "X"),
    ("ou dt nan", lambda: C.ou_from_ar1(X2, dt=math.nan), "dt"),
    ("ou ddof bool", lambda: C.ou_from_ar1(X2, ddof=False), "ddof"),
    ("rolling window < 2", lambda: C.rolling_s_score(R, FR, window=1), "window"),
    ("rolling window bool", lambda: C.rolling_s_score(R, FR, window=True), "window"),
    ("rolling R inf", lambda: C.rolling_s_score(_inf(R), FR, window=30), "R"),
    ("rolling F bool", lambda: C.rolling_s_score(R, FR > 0, window=30), "F"),
    ("rolling eig window < 2", lambda: C.rolling_eigenportfolio_returns(R, window=1, k=1), "window"),
    ("rolling eig k too large", lambda: C.rolling_eigenportfolio_returns(R, window=30, k=9), "k"),
    ("bands s inf", lambda: C.band_signals(_inf(S)), "s"),
    ("bands threshold nan", lambda: C.band_signals(S, s_open_long=math.nan), "s_open_long"),
    ("bands kappa_min nan", lambda: C.band_signals(S, kappa=np.ones(S.size), kappa_min=math.nan), "kappa_min"),
    ("bands kappa inf", lambda: C.band_signals(S, kappa=_inf(np.ones(S.size)), kappa_min=1.0), "kappa"),
    ("gate level nan", lambda: C.cointegration_gate(y, x, level=math.nan), "level"),
    ("gate y inf", lambda: C.cointegration_gate(_inf(y), x), "y"),
]


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_refusals_name_the_argument(case):
    _, fn, name = case
    with pytest.raises(ValueError, match=name):
        fn()


def test_annualization_goes_through_sessions_per_year():
    from dlab.core.daycount import SESSIONS_PER_YEAR

    assert math.isclose(C.AL_KAPPA_MIN, SESSIONS_PER_YEAR / 30.0, rel_tol=1e-15)
    src = inspect.getsource(C)
    assert "SESSIONS_PER_YEAR" in src
    f = C.ou_from_ar1(X2)
    assert math.isclose(f.dt, 1.0 / SESSIONS_PER_YEAR, rel_tol=1e-15)


def test_no_runtime_warning_on_degenerate_but_valid_inputs():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        C.ou_from_ar1(np.array(O._X1))
        C.ou_from_ar1(np.full(12, 1.0))
        C.band_signals(np.full(5, np.nan))
        Fm.marchenko_pastur_pdf(np.array([np.nan, 0.0, 1.0]), 2.0)
        Fm.n_factors(np.zeros(3), 10, n_assets=3)
