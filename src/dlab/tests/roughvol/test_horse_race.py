"""G24: the synthetic RFSV horse race (Phase 6 contract §8.2 row G24, RF9; spec §6.7 validation, §8 Phase 3;
ERRATA RV-11, RV-16; gate G7 part B). [R-approx]

8 seeds (``independent_seeds(8)``), N 3500, H .14, ν .3, m −5, α 5e-4, steps_per_day 8 with the **full-day** proxy
(RF9: acceptance on daily-averaged proxies), window 500, ``backtest(lookahead="paper", refit_every=1)`` (whole-sample
Ĥ, ν̂ for RFSV, spec footnote 14; AR / HAR re-fitted at every origin, the protocol the reader measured):

* RFSV P < min(AR5, AR10, HAR) at Δ 20 and at Δ 5 in ≥ 6/8 seeds (reader: 8/8), and the seed-mean ordering
  holds at both horizons;
* point-sampled results are reported in the test output, not asserted (on point samples the left-bucket kernel
  is worst at Δ 1 in 8/8 seeds, ERRATA RV-11 / RV-16);
* no HAR < AR ordering is asserted (ERRATA RV-11).

Non-slow: one seed, Δ 20, RFSV < AR5 (the last 1500 origins).

Simulated inputs come from ``roughvol.rfsv`` (B6); the criteria are majority / ordering checks (Appendix A "MC").

Sources: Phase 6 interface contract §0.3 RF7, RF9, §8.2 G24, Appendix A (G24 MC); SPEC_ROUGH_VOLATILITY §3.7,
§6.7, §8 Phase 3; catalog RV.C06; ERRATA RV-07, RV-11, RV-16.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.roughvol import benchmarks as B
from dlab.roughvol import evaluate as E
from dlab.roughvol.forecast import RFSVForecaster
from dlab.roughvol.rfsv import daily_proxy, simulate_rfsv
from dlab.tests._helpers import independent_seeds

REF = dict(H=0.14, nu=0.3, alpha=5e-4, m=-5.0)
BENCH = ("ar5", "ar10", "har")


def proxies(seed, n_days: int = 3500) -> tuple[np.ndarray, np.ndarray]:
    """(full-day proxy, point-sampled σ²) of one seeded path with 8 steps per session."""
    paths = simulate_rfsv(n_days, steps_per_day=8, seed=seed, **REF)
    full = np.asarray(daily_proxy(paths, kind="full").values[0])
    point = np.asarray(daily_proxy(paths, kind="point").values[0])
    return full, point


def models():
    return {"rfsv": RFSVForecaster(), "ar5": B.ARForecaster(5), "ar10": B.ARForecaster(10), "har": B.HARForecaster()}


@pytest.mark.replication
def test_g24_reduced_one_seed_delta_20():
    full, _ = proxies(independent_seeds(1)[0])
    bt = E.backtest(full, horizons=(20,), models={"rfsv": RFSVForecaster(), "ar5": B.ARForecaster(5)},
                    lookahead="paper", first_origin=full.size - 1 - 20 - 1499)
    assert bt.point_in_time is False and bt.H_source == "full_sample" and bt.refit_every == 1
    print("\nG24 reduced (1 seed, last 1500 origins, full-day proxy):\n" + bt.table())
    assert bt.p_for("rfsv", 20) < bt.p_for("ar5", 20)


@pytest.mark.slow
@pytest.mark.replication
def test_g24_horse_race_eight_seeds():
    wins = {5: 0, 20: 0}
    P_full = {h: {m: [] for m in ("rfsv",) + BENCH} for h in (1, 5, 20)}
    P_point = {h: {m: [] for m in ("rfsv",) + BENCH} for h in (1, 5, 20)}
    worst_at_1_point = 0
    for seed in independent_seeds(8):
        full, point = proxies(seed)
        bt = E.backtest(full, models=models(), lookahead="paper", refit_every=1)
        for h in (1, 5, 20):
            for m in ("rfsv",) + BENCH:
                P_full[h][m].append(bt.p_for(m, h))
        for h in (5, 20):
            wins[h] += bt.p_for("rfsv", h) < min(bt.p_for(m, h) for m in BENCH)
        bp = E.backtest(point, horizons=(1, 5, 20), models=models(), lookahead="paper", refit_every=1)
        for h in (1, 5, 20):
            for m in ("rfsv",) + BENCH:
                P_point[h][m].append(bp.p_for(m, h))
        worst_at_1_point += bp.p_for("rfsv", 1) > max(bp.p_for(m, 1) for m in BENCH)
    lines = ["\nG24 horse race, 8 seeds (P per seed; full-day proxy asserted, point-sampled reported):"]
    for label, P in (("full-day", P_full), ("point", P_point)):
        for h in (1, 5, 20):
            for m in ("rfsv",) + BENCH:
                lines.append(f"  {label:8s} Delta {h:2d} {m:5s} " + " ".join(f"{p:.3f}" for p in P[h][m])
                             + f"   mean {np.mean(P[h][m]):.4f}")
    lines.append(f"  RFSV lowest P (full-day): Delta 5 {wins[5]}/8, Delta 20 {wins[20]}/8; RFSV worst at Delta 1 on "
                 f"point samples: {worst_at_1_point}/8 (reported only, RV-11 / RV-16)")
    print("\n".join(lines))
    assert wins[20] >= 6 and wins[5] >= 6, wins
    for h in (5, 20):
        assert np.mean(P_full[h]["rfsv"]) < min(np.mean(P_full[h][m]) for m in BENCH), h
