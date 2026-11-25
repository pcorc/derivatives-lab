"""GS perf claim: 241 x 120 cells x 4-leg BS package at order 3 <= 1 s through exposure.price_positions
(the book_surface path), plus greeks.units.to_display per cell. Read-only use of dlab."""
import time, warnings
import numpy as np
from dlab.structures import fixtures as fx, roll, bridge
from dlab.exposure.pricing import price_positions
p = fx.mock_pricers()["bs_skew"]
terms = fx.ticket_a_terms(term_years=1.0)
res = roll.solve_plug(terms, p)
st = res.structure

as_of = terms.trade_instant
book = bridge.structure_book(st, as_of=as_of, T=p.T)
pol = bridge.structure_policy(p)
sig = bridge._leg_sigmas(st, p)
S = np.linspace(0.9, 1.1, 241) * p.spot
taus = np.geomspace(1/365, 1.0, 120)
SS, TT = np.meshgrid(S, taus, indexing="ij")
cells = SS.size
for order in (1, 2, 3):
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bp = price_positions(book, S=SS.reshape(-1, 1), tau=TT.reshape(-1, 1), r=p.r, sigma=sig, q=p.q,
                             policy=pol, greeks=True, order=order)
    print(f"order {order}: {cells} cells x 4 rows: {time.perf_counter()-t0:.2f}s; value shape {np.shape(bp.value)}")
