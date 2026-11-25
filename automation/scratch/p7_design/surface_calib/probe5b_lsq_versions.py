import numpy as np, scipy
from scipy.optimize import least_squares
calls = {"n": 0}
def f(x):
    calls["n"] += 1
    t = np.linspace(0, 3, 30)
    return x[0] * np.exp(-x[1] * t) + x[2] - (2.0 * np.exp(-1.3 * t) + 0.5 + 0.01 * np.sin(7 * t))
for xs in ("jac", 1.0):
    calls["n"] = 0
    s = least_squares(f, [1.0, 0.5, 0.0], bounds=([0, 0, -1], [5, 5, 1]), x_scale=xs, method="trf",
                      xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=200)
    print(scipy.__version__, "x_scale", xs, "x", np.round(s.x, 12), "nfev", s.nfev, "calls", calls["n"], "njev", s.njev, "status", s.status)
