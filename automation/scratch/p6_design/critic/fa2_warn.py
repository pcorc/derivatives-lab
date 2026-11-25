"""Under warnings-as-errors for RuntimeWarning (contract §11 G10 gate), does an SLSQP QMLE survive on
each scipy? Counts which warnings arise and whether np.errstate alone is enough."""
import warnings
import numpy as np
import scipy
from fa1_qmle import simulate, qmle, terms

print("numpy", np.__version__, "scipy", scipy.__version__)
rng = np.random.default_rng(0)
r = simulate(rng, 1e-6, 0.08, 0.0, 0.90, 5000)
rg = simulate(np.random.default_rng(1), 1e-6, 0.03, 0.09, 0.90, 5000)

for gjr, data in ((False, r), (True, rg)):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with np.errstate(all="ignore"):
            qmle(data, gjr, "mean", 1e-10)
    msgs = sorted({(type(x.message).__name__, str(x.message)[:70], x.filename.split("\\")[-1]) for x in w})
    print("gjr" if gjr else "garch", "warnings with np.errstate(all='ignore'):", len(w), msgs)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with np.errstate(all="ignore"):
                th, res, s, x = qmle(data, gjr, "mean", 1e-10)
        print("   -W error::RuntimeWarning + errstate: OK", res.success)
    except Exception as exc:
        print("   -W error::RuntimeWarning + errstate: RAISES", type(exc).__name__, str(exc)[:90])
