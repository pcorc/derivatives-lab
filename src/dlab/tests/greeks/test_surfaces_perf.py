"""Performance guard of the Greek surfaces (Phase 6 contract §9.3 "performance"; Appendix A perf).

241 x 120 cells x the four-leg Ticket-A package at bsm order 3 (115,680 cell x leg elements) through
``structure_surface`` -> ``book_surface`` -> ``exposure.pricing.price_positions`` (one bsm fast-path
call) must finish within a generous 1 s (measured by the reader: bsm alone 0.038 s, 0.07 s through
``price_positions``, probe ``fa5_surface_perf.py``). The best of three runs is asserted; the measured
times are printed for the gate report. Values are checked against the oracle at a few cells so the
timed call is a real one.

Load robustness (review R5-02): a flat 1 s bound failed whenever the whole machine was slowed down
(reviewer: best 1.47 s with bsm alone at 1.17 s, 30x its idle time; reproduced here with 22 CPU
burners: best 2.82 s, bsm alone 0.77 s). The bound is therefore ``max(1.0 s, 20 x t_bsm)``, where
``t_bsm`` is the best of three runs of bsm alone on the same elements, interleaved with the surface
runs so both see the same load. On an idle machine (t_bsm 0.04-0.06 s) 20 x t_bsm is at most about 1
s, so the contract's absolute 1 s budget is the binding bound; under load the bound scales with the
measured machine speed. The measured ratio surface / bsm is 2.5 idle and 1.3-3.7 under load, so
under load a slowdown of the surface path relative to bsm by more than about 6x still fails; idle,
the absolute 1 s (about 10x the measured 0.09 s) applies exactly as before.

Sources: Phase 6 interface contract §9.3, §13.4 (performance tests: generous guards, measured times
reported); Appendix A perf.
"""
from __future__ import annotations

import time

import numpy as np
import pytest

from dlab.core.result import GREEK_FIELDS
from dlab.greeks import bsm
from dlab.greeks import surfaces as SF
from dlab.structures import fixtures as FX
from dlab.structures.roll import solve_plug
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import greeks_ladder as O

M = O.MOCK
N_TICKET = M["contracts"] * M["contract_multiplier"]


@pytest.mark.performance
def test_package_surface_241_by_120_at_order_3_within_one_second():
    terms = FX.ticket_a_terms(term_years=1.0)
    pricer = FX.mock_pricers()["bs_skew"]
    s = solve_plug(terms, pricer).structure
    S = np.linspace(0.85 * M["spot"], 1.15 * M["spot"], 241)
    y = np.geomspace(1e-3, 1.0, 120)
    fields = GREEK_FIELDS + ("rho_b",)
    legs = O.ticket_a_legs(plug=float(s.strikes[3]))
    SS = np.broadcast_to(S[:, None, None], (241, 120, 4))
    TT = np.broadcast_to(y[None, :, None], (241, 120, 4))
    rights = np.where(legs["rights"] > 0, "call", "put")
    times, t_bsms = [], []
    surf = None
    for _ in range(3):
        t0 = time.perf_counter()
        surf = SF.structure_surface(s, pricer, as_of=terms.trade_instant, spot_grid=S, y_axis="tau",
                                    y_grid=y, fields=fields, kind="raw")
        times.append(time.perf_counter() - t0)
        # the reference: bsm alone on the same 115,680 elements, interleaved (same load)
        t0 = time.perf_counter()
        bsm.price(SS, legs["strikes"], TT, M["r"], legs["sigmas"], M["q"], rights, greeks=True,
                  order=3)
        t_bsms.append(time.perf_counter() - t0)
    best, t_bsm = min(times), min(t_bsms)
    bound = max(1.0, 20.0 * t_bsm)
    print(f"\nstructure_surface 241 x 120 x 4 legs, order 3, {len(fields)} fields: best {best:.3f} s "
          f"(runs {', '.join(f'{t:.3f}' for t in times)}); bsm alone best {t_bsm:.3f} s; "
          f"bound {bound:.3f} s")
    assert best <= bound, (times, t_bsms)
    assert surf["speed"].values.shape == (241, 120)
    for i, j in ((0, 0), (120, 60), (240, 119)):
        pk = O.package_greeks(float(S[i]), float(y[j]), legs)
        for f in ("delta", "gamma", "color", "ultima"):
            assert_close(surf[f].values[i, j] / N_TICKET, pk[f], rtol=1e-9,
                         atol=1e-12 * max(1.0, abs(pk[f])), label=f"{f}[{i},{j}]")
