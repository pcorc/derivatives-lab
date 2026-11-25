"""How often does scipy's SLSQP itself emit a RuntimeWarning (outside-bounds clip) during a QMLE fit?"""
import warnings
import numpy as np
import scipy
from fa1_qmle import simulate, qmle

print("numpy", np.__version__, "scipy", scipy.__version__)
for obj in ("sum", "mean"):
    hits = []
    for sd in range(40):
        r = simulate(np.random.default_rng(100 + sd), 1e-6, 0.08, 0.0, 0.90, 5000)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            with np.errstate(all="ignore"):
                qmle(r, False, obj, 1e-10)
        rw = [str(x.message)[:60] for x in w if issubclass(x.category, RuntimeWarning)]
        if rw:
            hits.append((sd, len(rw), rw[0]))
    print(f"obj={obj}: fits with a scipy RuntimeWarning: {len(hits)}/40 {hits[:3]}")
