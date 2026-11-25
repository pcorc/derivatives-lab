"""G-SCALE: own QMLE on r and c*r (internal RMS scaling): are alpha, beta invariant to rtol 1e-6, omega to c^2?"""
import warnings, numpy as np, scipy
from fa1_qmle import simulate, qmle
print("scipy", scipy.__version__)
warnings.simplefilter("ignore")
worst = {}
for sd in range(12):
    r = simulate(np.random.default_rng(500 + sd), 1e-6, 0.08, 0.0, 0.90, 2000)
    with np.errstate(all="ignore"):
        th1, res1, s1, x1 = qmle(r, False, "mean", 1e-10)
        for c in (100.0, 3.7, 1e-3):
            thc, resc, sc, xc = qmle(c * r, False, "mean", 1e-10)
            same_x = np.array_equal(x1, xc)
            rel = np.abs(thc / np.array([c * c, 1, 1]) / th1 - 1)
            worst[c] = max(worst.get(c, (0, None))[0], rel.max()), worst.get(c, (0, 0))[1] if worst.get(c, (0, 0))[1] else 0
            if rel.max() > 1e-6:
                print(f"seed {sd} c {c}: x bit-identical {same_x}; max rel param diff {rel.max():.2e} (omega, alpha, beta {rel.round(9)})")
print({c: f"{v[0]:.2e}" for c, v in worst.items()})
