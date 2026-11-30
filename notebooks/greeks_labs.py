# %% [markdown]
# # Greeks labs: G1-G4, the Helvia trio and shadow gamma (Phase 8 representative outputs)
#
# A `# %%` script (VS Code / Jupytext "percent" cells) that runs top to bottom headless and:
#
# 1. draws the G1 Greek atlas - every raw Greek through third order vs S/K at 60 / 20 / 5 / 1 sessions
#    (`gk_g1_atlas.png`);
# 2. renders the G2 Helvia trio (volga, vanna_futures, charm_futures of a short 1000 x 100 call, K 7500, sigma .18,
#    ES m_f 50, per session) with hedge-flow colouring and the 4-session flip plane (`gk_g2_helvia.png`), its
#    (S x sigma) panel (`gk_g2_helvia_sigma.png`) and a call-spread Book through `book_surface`
#    (`gk_g2_book_spread.png`); prints the GV-08 magnitudes;
# 3. draws the G3 vega-vs-gamma dominance map [HEUR] for one option and for a calendar (`gk_g3_flip_map.png`,
#    `gk_g3_flip_map_calendar.png`) and prints the flip-time table (tau* = 9/d sessions at sigma .18, GV-04);
# 4. draws the G4 regime timeline at S/K .95 and the ATM +/- 5% band maximum (`gk_g4_timeline.png`,
#    `gk_g4_timeline_band.png`): the "months volga, weeks vanna, last sessions charm" narrative is REPORTED, not
#    asserted (GV-34);
# 5. compares gamma with shadow gamma under a spot-vol beta of -0.8 (`gk_shadow.png`) and prints the shadow cells,
#    the ratio range and the long-option negative shadow-gamma band (GV-05).
#
# Every number comes from `dlab` code at run time; nothing is typed in by hand. Figures go to `$DLAB_FIGURE_DIR`,
# or `docs/figures/greeks/` by default. `DLAB_GREEKS_LABS_QUICK=1` runs reduced grids (the smoke test). Needs the
# [plot] extra (matplotlib).
#
# Sources: Phase 8 interface contract §8, FG2; SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.2-§3.6, §4.2, §4.5;
# catalog GV.C04, GV.C05, GV.C08; ERRATA GV-02, GV-03, GV-04, GV-05, GV-08, GV-16, GV-17, GV-30, GV-34.

# %%
from __future__ import annotations

import math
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

from dlab.core.daycount import SESSIONS_PER_YEAR  # noqa: E402
from dlab.core.snapshot import MarketSnapshot  # noqa: E402
from dlab.exposure.book import Book  # noqa: E402
from dlab.greeks import regimes  # noqa: E402
from dlab.greeks import surfaces as sf  # noqa: E402
from dlab.viz import greeks as vg  # noqa: E402
from dlab.viz.attribution import save_figure  # noqa: E402


def _repo_root() -> pathlib.Path:
    try:
        return pathlib.Path(__file__).resolve().parents[1]
    except NameError:                  # run cell by cell in an interactive window
        cwd = pathlib.Path.cwd()
        return cwd.parent if cwd.name == "notebooks" else cwd


OUT = pathlib.Path(os.environ.get("DLAB_FIGURE_DIR") or _repo_root() / "docs" / "figures" / "greeks")
QUICK = os.environ.get("DLAB_GREEKS_LABS_QUICK", "") == "1"
A = float(SESSIONS_PER_YEAR)
K, SIGMA = 7500.0, 0.18
N_S = 61 if QUICK else 241
N_SESS = 30 if QUICK else 120
N_TL = 2001 if QUICK else 20001
S_HELVIA = np.linspace(7200.0, 7800.0, N_S)
SESS_HELVIA = np.geomspace(1.0, 60.0, N_SESS)
print(f"mode: {'quick' if QUICK else 'full'}; figures -> {OUT.name}/")


def rule(title: str) -> None:
    print()
    print(title)
    print("=" * len(title))


def save(fig, name: str) -> None:
    path = save_figure(fig, OUT / name)
    plt.close(fig)
    print(f"saved {path.name}")


# %% [markdown]
# ## 1. G1 Greek atlas

# %%
rule("1. G1 Greek atlas")
atlas = vg.gk_atlas_data(moneyness=np.linspace(0.8, 1.2, 101 if QUICK else 401))
print(atlas.caption)
i_atm = int(np.argmin(np.abs(atlas.moneyness - 1.0)))
for j, n in enumerate(atlas.sessions):
    row = ", ".join(f"{f} {atlas.values[f][j, i_atm]:.12g}" for f in ("price", "delta", "gamma", "vega", "theta",
                                                                      "vanna", "volga", "charm", "color"))
    print(f"ATM n {n:g}: {row}")
save(vg.plot_gk_atlas(atlas), "gk_g1_atlas.png")

# %% [markdown]
# ## 2. G2 Helvia trio (display values; colour = hedge flow)

# %%
rule("2. G2 Helvia trio")
helvia = vg.gk_helvia_data(S_HELVIA, y_grid=SESS_HELVIA)
print(helvia.caption)
for k in helvia.keys:
    e = helvia.extremes[k]
    print(f"{k}: min {e['min']:.6f} at S {e['min_x']:.6g}, sessions {e['min_y']:.6g}; "
          f"max {e['max']:.6f} at S {e['max_x']:.6g}, sessions {e['max_y']:.6g}")
c0 = helvia.values["charm_futures"][:, 0]
print(f"charm_futures at {helvia.y[0]:g} session: [{c0.min():.6f}, {c0.max():.6f}]")
jf = int(np.argmin(np.abs(helvia.y - 5.0)))
fl = helvia.flow["vanna_futures"]
print(f"hedge flow per +1 vol point at {helvia.y[jf]:.6g} sessions: S {helvia.x[0]:g} {fl[0, jf]:+.6f}, "
      f"S {helvia.x[-1]:g} {fl[-1, jf]:+.6f} futures")
for note in helvia.notes:
    print("note:", note)
save(vg.plot_gk_helvia(helvia), "gk_g2_helvia.png")
helvia_sigma = vg.gk_helvia_data(S_HELVIA, T=5.0 / A, y_axis="sigma", y_grid=np.linspace(0.08, 0.40, N_SESS // 2))
save(vg.plot_gk_helvia(helvia_sigma), "gk_g2_helvia_sigma.png")

# a Book: long 1000 x 100 7400 calls, short 1000 x 100 7600 calls, 20 sessions out (book_surface route)
AS_OF = np.datetime64("2026-11-30T21:00", "us")
EXPIRY = AS_OF + np.timedelta64(28, "D")
book = Book.from_arrays(position_id=["long_7400", "short_7600"], instrument_id=["SPX-7400-C", "SPX-7600-C"],
                        underlying_id="SPX", quantity=[1000.0, -1000.0], multiplier=[100.0, 100.0], as_of=AS_OF,
                        kind="option", right=["call", "call"], strike=[7400.0, 7600.0],
                        expiry_at=[EXPIRY, EXPIRY], expiry=np.nan)
snap = MarketSnapshot(as_of=AS_OF, spot={"SPX": K}, rate=0.0, div_yield={"SPX": 0.0},
                      implied_vol={"SPX-7400-C": SIGMA, "SPX-7600-C": SIGMA})
book_surf = sf.book_surface(book, snap, spot_grid=S_HELVIA, y_axis="sessions", y_grid=SESS_HELVIA,
                            fields=("volga", "vanna_futures", "charm_futures"), conventions=vg.GK_HELVIA_CONVENTIONS)
spread = vg.gk_helvia_data_from_surfaces(book_surf, flip_sessions=4.0, title="7400 / 7600 call spread (Book)")
print(spread.caption)
save(vg.plot_gk_helvia(spread), "gk_g2_book_spread.png")

# %% [markdown]
# ## 3. G3 vega-vs-gamma dominance map [HEUR]

# %%
rule("3. G3 flip map [HEUR]")
for d in (1.0, 2.25, 3.0):
    ss = regimes.sigma_sigma_from_d(d)
    t_mean = regimes.flip_tau(SIGMA, sigma_sigma=ss, dt=1.0 / A) * A
    t_sd = regimes.flip_tau(SIGMA, sigma_sigma=ss, dt=1.0 / A, basis="sd_vs_sd") * A
    print(f"d {d:g} vol pts/session: sigma_sigma {ss:.6f}, tau* {t_mean:.6f} sessions (mean_vs_sd), "
          f"{t_sd:.6f} (sd_vs_sd)")
flip = vg.gk_flip_map_data(S_HELVIA, K, 0.0, SIGMA, sessions_grid=SESS_HELVIA, d=2.25)
print(flip.caption)
print(f"single option: flip line {np.nanmin(flip.flip_line):.6f} .. {np.nanmax(flip.flip_line):.6f} sessions; "
      f"plane {flip.is_plane}")
save(vg.plot_gk_flip_map(flip), "gk_g3_flip_map.png")
for name, legs in (("call spread 7400 / 7600, flat sigma", [(7400.0, SIGMA, 1.0), (7600.0, SIGMA, -1.0)]),
                   ("call spread 7400 / 7600, sigma .20 / .16", [(7400.0, 0.20, 1.0), (7600.0, 0.16, -1.0)]),
                   ("calendar 7500, +20 sessions back leg", [(7500.0, SIGMA, 1.0, 0.0), (7500.0, SIGMA, -1.0, 20.0)])):
    m = vg.gk_flip_map_data(S_HELVIA, K, 0.0, SIGMA, sessions_grid=SESS_HELVIA, d=2.25, legs=legs)
    j4 = int(np.argmin(np.abs(SESS_HELVIA - 4.0)))
    picks = [int(np.argmin(np.abs(S_HELVIA - x))) for x in (7300.0, 7450.0, 7550.0, 7700.0)]
    vals = ", ".join(f"{m.R[j4, i]:.6f}" for i in picks)
    print(f"{name}: plane {m.is_plane}; R at {SESS_HELVIA[j4]:.4g} sessions, S 7300/7450/7550/7700: {vals}")
    if name.startswith("calendar"):
        save(vg.plot_gk_flip_map(m), "gk_g3_flip_map_calendar.png")

# %% [markdown]
# ## 4. G4 regime timeline (narrative reported, not asserted)

# %%
rule("4. G4 regime timeline")
sess = np.geomspace(0.1, A, N_TL)
for mny in (0.95, 1.05):
    t = vg.gk_timeline_data(K * mny, sessions=sess, floor_sessions=0.1)
    am = ", ".join(f"{k} {t.argmax_sessions[k]:.6f}" for k in ("volga", "vanna", "charm"))
    print(f"S/K {mny:.2f}: argmax sessions {am}; volga/vanna ratio "
          f"{t.diagnostics['volga_vanna_argmax_ratio']:.6f}; narrative supported {t.narrative_supported}")
    if mny == 0.95:
        save(vg.plot_gk_timeline(t), "gk_g4_timeline.png")
band = vg.gk_timeline_data(K, sessions=np.geomspace(0.1, A, N_TL // 5 + 1), floor_sessions=0.1, band=0.05)
print(band.caption)
print(f"band max: charm argmax at {band.argmax_sessions['charm']:g} sessions (the floor; GV-34(a))")
save(vg.plot_gk_timeline(band), "gk_g4_timeline_band.png")

# %% [markdown]
# ## 5. Shadow gamma under a spot-vol beta

# %%
rule("5. Shadow gamma (beta -0.8)")
for S, n in ((7500.0, 5.0), (7350.0, 20.0), (7650.0, 1.0)):
    cell = sf.option_shadow_surface([S, S + 1.0], K, 0.0, 0.0, SIGMA, spot_vol_beta=-0.8, y_axis="sessions",
                                    y_grid=[n], kind="raw")
    disp = sf.option_shadow_surface([S, S + 1.0], K, 0.0, 0.0, SIGMA, spot_vol_beta=-0.8, y_axis="sessions",
                                    y_grid=[n], quantity=-1000.0, multiplier=100.0, fields=("gamma_units_shadow",))
    print(f"S {S:g}, n {n:g}: gamma_shadow {cell['gamma_shadow'].values[0, 0]:.12e}, delta_shadow "
          f"{cell['delta_shadow'].values[0, 0]:.12f}, position gamma_units_shadow "
          f"{disp['gamma_units_shadow'].values[0, 0]:.6f}")
shadow = vg.gk_shadow_data(S_HELVIA, y_grid=SESS_HELVIA)
print(shadow.caption)
for beta in (-0.8, -2.0):
    sd = vg.gk_shadow_data(S_HELVIA, y_grid=SESS_HELVIA, spot_vol_beta=beta)
    print(f"beta {beta:g}: Gamma_sh / Gamma in [{np.nanmin(sd.ratio):.6f}, {np.nanmax(sd.ratio):.6f}], "
          f"sign flips {sd.sign_flips}")
for tau in (0.25, 1.0, 2.0):
    x = np.linspace(-0.6, 0.2, 801 if QUICK else 8001)
    g = sf.option_shadow_surface(K * np.exp(x), K, 0.0, 0.0, SIGMA, spot_vol_beta=-0.8, y_axis="tau", y_grid=[tau],
                                 kind="raw", fields=("gamma_shadow",))["gamma_shadow"].values[:, 0]
    neg = x[g < 0.0]
    band_txt = f"({neg.min():.4f}, {neg.max():.4f})" if neg.size else "none"
    print(f"tau {tau:g}: long-option Gamma_sh < 0 for ln(S/K) in {band_txt} (grid step {x[1] - x[0]:.1e})")
save(vg.plot_gk_shadow(shadow), "gk_shadow.png")
print()
print("done")
