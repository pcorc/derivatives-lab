import warnings, numpy as np, scipy
from scipy.stats import qmc
print("numpy", np.__version__, "scipy", scipy.__version__)
for kw in ("seed", "rng"):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            e = qmc.LatinHypercube(d=5, **{kw: np.random.default_rng(0)})
            x = e.random(5)
            print(kw, "ok; first row", np.round(x[0], 4), "warnings:", [str(i.message)[:70] for i in w])
        except TypeError as ex:
            print(kw, "TypeError:", ex)
# hand-rolled LHS with a Generator: stratification check
g = np.random.default_rng(0)
n, d = 7, 5
U = (g.permuted(np.tile(np.arange(n), (d, 1)), axis=1).T + g.random((n, d))) / n
print("hand LHS strata per dim:", [sorted(np.floor(U[:, j] * n).astype(int).tolist()) == list(range(n)) for j in range(d)])
# least_squares jac keyword & x_scale='jac' availability
from scipy.optimize import least_squares
import inspect
print("least_squares params:", [p for p in inspect.signature(least_squares).parameters][:20])
