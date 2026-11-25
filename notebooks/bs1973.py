# %% [markdown]
# # Black-Scholes (1973): Figure 1, the hedging illustration and the discrete-hedge study
#
# A `# %%` script (VS Code / Jupytext "percent" cells) that runs top to bottom headless and:
#
# 1. rebuilds Figure 1 ("the relation between option value and stock price") at chosen
#    parameters (K 20, r 5%, σ 30%, T 1.5 / 0.75 / 0.25; footnote 4) and prints its values;
# 2. prints the hedging illustration table (Δ = ½ at S 15, K 20; the paper's dollar figures are
#    not targets, ERRATA BS-24) and writes it as text;
# 3. runs the discrete-hedge study (BS.C18: short call, μ ∈ {−0.3, 0, 0.3}, n 8 … 512, 20,000
#    nested paths per μ; about 45 s) and prints the √Δt slopes;
#
# and writes `bs73_f1_option_value.png`, `bs73_hedging_illustration.txt` and
# `bs73_hedging_convergence.png` to `$DLAB_FIGURE_DIR`, or `docs/figures/bs1973/` by default.
# Every number comes from `dlab` code at run time. Needs the [plot] extra (matplotlib).
#
# Sources: Phase 5 interface contract §10 (C6-C8), §5.2; SPEC_black_scholes_1973 v1 §4.1-§4.2,
# §6.5, v2 §4.1-§4.2, §6.5, §8 Phase 4; specs/COMPONENT_CATALOG.md BS.C17, BS.C18; ERRATA BS-07,
# BS-11, BS-16, BS-20, BS-21, BS-24.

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

from dlab.viz import bs1973 as vb  # noqa: E402
from dlab.viz.attribution import save_figure  # noqa: E402


def _repo_root() -> pathlib.Path:
    try:
        return pathlib.Path(__file__).resolve().parents[1]
    except NameError:                  # run cell by cell in an interactive window
        cwd = pathlib.Path.cwd()
        return cwd.parent if cwd.name == "notebooks" else cwd


OUT = pathlib.Path(os.environ.get("DLAB_FIGURE_DIR")
                   or _repo_root() / "docs" / "figures" / "bs1973")


def rule(title: str) -> None:
    print()
    print(title)
    print("=" * len(title))


def save(fig, name: str) -> None:
    path = save_figure(fig, OUT / name)
    plt.close(fig)
    print(f"wrote {name} ({path.stat().st_size:,} bytes)")


# %% [markdown]
# ## 1. Figure 1 (chosen parameters; line B as printed, the tighter bound is ours)

# %%
rule("1. Figure 1: option value vs stock price")
SPOTS = np.array([10.0, 15.0, 20.0, 25.0, 30.0, 40.0])
F1 = vb.bs73_figure1_data()
print(F1.caption)
F1_POINTS = vb.bs73_figure1_data(S=SPOTS)
for j, t in enumerate(F1_POINTS.maturities):
    print(f"T {t:g} y: C(S = {', '.join(f'{s:g}' for s in SPOTS)}) = "
          f"{' / '.join(f'{c:.10f}' for c in F1_POINTS.call[j])}")
print(f"tighter-bound offsets K(1 − e^(−rT)): "
      f"{' / '.join(f'{x:.10f}' for x in F1.tighter_offsets)}")
print(f"time value at S = K: {' / '.join(f'{x:.10f}' for x in F1.time_value_at_K)}")
save(vb.plot_bs73_figure1(F1), "bs73_f1_option_value.png")

# %% [markdown]
# ## 2. The hedging illustration (Δ = ½ at S 15, K 20; ERRATA BS-24, BS-16)

# %%
rule("2. Hedging illustration")
ILLUS = vb.bs73_hedging_illustration()
TABLE = vb.format_bs73_hedging_table(ILLUS)
print(TABLE)
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "bs73_hedging_illustration.txt").write_text(TABLE + "\n", encoding="utf-8")
print("wrote bs73_hedging_illustration.txt")

# %% [markdown]
# ## 3. The discrete-hedge study (BS.C18; ERRATA BS-07: no μ-invariance at finite Δt)

# %%
rule("3. Discrete-hedge study")
CONV = vb.bs73_hedging_convergence_data()
print(CONV.caption)
for a, mu in enumerate(CONV.mus):
    print(f"μ {mu:+g}: slope {CONV.slope[a]:.4f}; sd(n = {int(CONV.n_rebalances[-1])}) "
          f"{CONV.sd[a, -1]:.4f} ± {CONV.stderr_sd[a, -1]:.4f}; mean(n = "
          f"{int(CONV.n_rebalances[0])}) {CONV.mean[a, 0]:+.4f} ± {CONV.stderr_mean[a, 0]:.4f}, "
          f"mean(n = {int(CONV.n_rebalances[-1])}) {CONV.mean[a, -1]:+.4f} ± "
          f"{CONV.stderr_mean[a, -1]:.4f}")
print(f"Derman-Kamal [H]: {' / '.join(f'{x:.4f}' for x in CONV.derman_kamal)} (n = "
      f"{', '.join(str(int(n)) for n in CONV.n_rebalances)})")
save(vb.plot_bs73_hedging_convergence(CONV), "bs73_hedging_convergence.png")
print(f"outputs written to {OUT}")
