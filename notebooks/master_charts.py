# %% [markdown]
# # MASTER Phase 4 charts: the Monte Carlo SE ladder and Merton smile generation
#
# A `# %%` script (VS Code / Jupytext "percent" cells) that runs top to bottom headless and:
#
# 1. runs the control-variate SE ladder at equal path count (S 100, K 90 / 100 / 110, T 1, r 8%, q 3%, σ 25%,
#    52 hedge steps) and draws it (`mc_se_ladder.png`), printing the MS-38 orderings it shows;
# 2. generates the Merton jump-diffusion implied-vol smile for three maturities (σ 20%, λ 1, μ_J −0.1, δ 0.3)
#    and draws it (`mc_merton_smile.png`), printing the ATM skew and the near-money / wing curvature (MS-37).
#
# The ladder is seeded (seed 20261130); everything else is deterministic. Figures go to `$DLAB_FIGURE_DIR`, or
# `docs/figures/mc_lab/` by default. `DLAB_MASTER_CHARTS_QUICK=1` uses 10 000 paths instead of 100 000 (the smoke
# test). Needs the [plot] extra (matplotlib).
#
# Sources: Phase 8 interface contract §5.1 (viz/mc_lab.py), §5.2 H93-G12, FG2; SPEC_DERIVATIVES_LAB §8 Phase 4
# charts; Phase 7 contract §14; ERRATA MS-37, MS-38.

# %%
from __future__ import annotations

import os
import pathlib
import sys

try:                                   # a Windows cp1252 console cannot encode σ, Δ, Γ
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError, OSError):
    pass

import matplotlib

matplotlib.use("Agg")                  # headless

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from dlab.models import paths  # noqa: E402
from dlab.viz import mc_lab as vm  # noqa: E402
from dlab.viz.attribution import save_figure  # noqa: E402


def _repo_root() -> pathlib.Path:
    try:
        return pathlib.Path(__file__).resolve().parents[1]
    except NameError:                  # run cell by cell in an interactive window
        cwd = pathlib.Path.cwd()
        return cwd.parent if cwd.name == "notebooks" else cwd


OUT = pathlib.Path(os.environ.get("DLAB_FIGURE_DIR") or _repo_root() / "docs" / "figures" / "mc_lab")
QUICK = os.environ.get("DLAB_MASTER_CHARTS_QUICK") == "1"
N_PATHS = 10_000 if QUICK else 100_000
SEED = 20261130


def rule(title: str) -> None:
    print()
    print(title)
    print("=" * len(title))


def save(fig, name: str) -> None:
    path = save_figure(fig, OUT / name)
    plt.close(fig)
    print(f"wrote {name} ({path.stat().st_size:,} bytes)")


print(f"figure directory: {OUT}")
print(f"quick mode: {QUICK}")

# %% [markdown]
# ## 1. SE ladder (ERRATA MS-38)

# %%
rule("1. SE ladder")
K = np.array([90.0, 100.0, 110.0])
LADDER = paths.se_ladder(100.0, K, 1.0, 0.08, 0.25, 0.03, "call", n_steps=52, n_paths=N_PATHS, seed=SEED)
D = vm.mc_se_ladder_data(LADDER)
for j, e in enumerate(D.estimators):
    cells = "  ".join(f"K {k:g}: {p:.5f} ± {s:.5f} (VRF {v:,.1f})"
                      for k, p, s, v in zip(K, D.price[j], D.stderr[j], D.vrf[j]))
    print(f"ladder {e:<16s} {cells}")
i = {e: j for j, e in enumerate(D.estimators)}
se = D.stderr
print("plain > antithetic (K 90, 100):", bool(np.all(se[i["plain"], :2] > se[i["antithetic"], :2])))
print("antithetic > delta_cv > delta_gamma_cv:",
      bool(np.all(se[i["antithetic"]] > se[i["delta_cv"]]) and np.all(se[i["delta_cv"]] > se[i["delta_gamma_cv"]])))
print("combined / delta_gamma_cv VRF ratio:", np.round(D.vrf[i["combined"]] / D.vrf[i["delta_gamma_cv"]], 3),
      "(a band around 1, not an improvement)")
save(vm.plot_mc_se_ladder(D), "mc_se_ladder.png")

# %% [markdown]
# ## 2. Merton smile generation (ERRATA MS-37)

# %%
rule("2. Merton smile")
S, R, Q = 100.0, 0.03, 0.01
X = np.round(np.arange(-0.40, 0.4001, 0.025), 10)
SM = vm.mc_merton_smile_data(S=S, K=S * np.exp(X), T=np.array([0.1, 0.25, 1.0]), r=R, q=Q, lam=1.0, mu_j=-0.1,
                             delta=0.3, sigma=0.2)
for t, T in enumerate(SM.T):
    x, iv = SM.x[t], SM.iv[t]
    second = (iv[2:] - iv[1:-1]) / (x[2:] - x[1:-1]) - (iv[1:-1] - iv[:-2]) / (x[1:-1] - x[:-2])
    near = SM.near_money[t][1:-1]
    print(f"T {T:g}: ATM skew {SM.atm_skew[t]:+.4f} per unit x; convex near the money "
          f"{int(np.sum(second[near] > 0))}/{int(np.sum(near))}; concave interior points "
          f"{int(np.sum(second < 0))}/{second.size}; IV codes {sorted(set(SM.iv_code[t].tolist()))}")
save(vm.plot_mc_merton_smile(SM), "mc_merton_smile.png")
