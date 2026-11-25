"""G02: MacKinnon (1994) p-value and (2010) critical-value response surfaces (N=1 'n','c','ct'; N=2
'c' for Engle-Granger), written from the published tables, validated against an independent Monte
Carlo of the Dickey-Fuller t distribution. numpy/scipy only; dlab imported read-only at the end only to
measure the existing statarb _engle_granger."""
import sys
import time
import numpy as np
from scipy.stats import norm

# ---- MacKinnon (2010) finite-sample critical values: b0 + b1/T + b2/T^2 + b3/T^3
CRIT2010 = {
    ("n", 1): {"1%": (-2.56574, -2.2358, -3.627, 0.0), "5%": (-1.94100, -0.2686, -3.365, 31.223),
               "10%": (-1.61682, 0.2656, -2.714, 25.364)},
    ("c", 1): {"1%": (-3.43035, -6.5393, -16.786, -79.433), "5%": (-2.86154, -2.8903, -4.234, -40.040),
               "10%": (-2.56677, -1.5384, -2.809, 0.0)},
    ("ct", 1): {"1%": (-3.95877, -9.0531, -28.428, -134.155), "5%": (-3.41049, -4.3904, -9.036, -45.374),
                "10%": (-3.12705, -2.5856, -3.925, -22.380)},
    ("c", 2): {"1%": (-3.89644, -10.9519, -33.527, 0.0), "5%": (-3.33613, -6.1101, -6.823, 0.0),
               "10%": (-3.04445, -4.2412, -2.720, 0.0)},
}
# ---- MacKinnon (1994) p-value approximation: p = Phi(poly(tau)); small-p below tau_star, large-p above
P1994 = {
    ("n", 1): dict(star=-1.04, mn=-19.04, mx=np.inf, small=(0.6344, 1.2378, 0.032496),
                   large=(0.4797, 0.93557, -0.06999, 0.033066)),
    ("c", 1): dict(star=-1.61, mn=-18.83, mx=2.74, small=(2.1659, 1.4412, 0.038269),
                   large=(1.7339, 0.93202, -0.12745, -0.010368)),
    ("ct", 1): dict(star=-2.89, mn=-16.18, mx=0.70, small=(3.2512, 1.6047, 0.049588),
                    large=(2.5261, 0.61654, -0.37956, -0.060285)),
    ("c", 2): dict(star=-2.62, mn=-18.86, mx=0.92, small=(2.92, 1.5012, 0.039796),
                   large=(2.1945, 0.64695, -0.29198, -0.042377)),
}


def crit(reg, N, T):
    out = {}
    for lev, b in CRIT2010[(reg, N)].items():
        out[lev] = b[0] + b[1] / T + b[2] / T**2 + b[3] / T**3
    return out


def pval(stat, reg, N):
    d = P1994[(reg, N)]
    stat = np.asarray(stat, float)
    poly_s = sum(c * stat**i for i, c in enumerate(d["small"]))
    poly_l = sum(c * stat**i for i, c in enumerate(d["large"]))
    p = np.where(stat <= d["star"], norm.cdf(poly_s), norm.cdf(poly_l))
    p = np.where(stat > d["mx"], 1.0, p)
    p = np.where(stat < d["mn"], 0.0, p)
    return p
