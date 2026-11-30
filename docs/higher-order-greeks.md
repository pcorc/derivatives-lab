# Higher-order Greeks, shadow Greeks and gamma / vega regimes

> **Status:** v1.0 (2026-11-30), a GREEKS Phase 4 living doc written at the Phase 8 close-out from the builders'
> reports and the module docstrings. Keep it current with the code: a change to the modules below updates this page
> and `CHANGELOG.md`.
> **Code:** `dlab.greeks.bsm` (closed forms, P2), `dlab.greeks.surfaces` (surfaces P6; shadow surfaces P8),
> `dlab.greeks.shadow` (P6), `dlab.greeks.regimes` (P8), `dlab.viz.greeks` (G1–G4 and shadow figures, P8),
> `notebooks/greeks_labs.py` → `docs/figures/greeks/`.
> **Companions:** `docs/conventions.md` §2 (raw Greeks), §3 (display), §11 and §13 (Phase 6 / 8 rules) ·
> `docs/greek-pnl-identification.md` (testing shadow gamma on P&L) · `docs/TRACEABILITY.md` TR-P8-34 … TR-P8-36 ·
> `specs/ERRATA.md` GV-02, GV-03, GV-04, GV-05, GV-08, GV-15, GV-16, GV-17, GV-30, GV-34.

---

## 1. Executive summary

- The library computes every first-, second- and third-order Black-Scholes-Merton Greek in closed form, as raw
  calculus (per 1.00 of σ, θ per calendar year); display units are applied only by `dlab.greeks.units`.
- **G1 (atlas)** and **G2 (the Helvia trio)** render those Greeks: G1 for single options at four maturities, G2 as
  3-D display surfaces of a short position near expiry, with the display sign and the hedge-flow sign labelled
  separately (they are opposite).
- **Shadow Greeks** add what implied vol does when spot moves. With a spot-vol beta s, the shadow gamma is
  Γ^sh = Γ + 2(s/S)·vanna + (s/S)²·volga. On the Helvia grid it ranges from 0.64 to 1.38 times Γ at s = −0.8, and a
  long option can have negative shadow gamma in a band below the strike.
- **Regimes (G3, G4)** are a labelled heuristic [HEUR]: the flip ratio R compares the gamma P&L of one session with
  the vega P&L of a one-standard-deviation vol move. For one option the flip happens at τ* = 9/d sessions
  (σ = 18%, d vol points per session); Helvia's "4 sessions" corresponds to d = 2.25.
- What the figures do **not** show: under flat-σ single-option BSM, volga and vanna peak at the same time to
  expiry, so the narrative "months volga, weeks vanna, last sessions charm" is only partly reproduced ("charm last"
  is). The figures report this; the tests never assert the narrative (ERRATA GV-34).

## 2. Plain English

**Higher-order Greeks** say how the first-order hedge numbers themselves move. Vanna is how delta changes when vol
moves (or, equivalently, how vega changes when spot moves). Volga is how vega changes when vol moves. Charm is how
delta drifts as time passes with spot and vol held, and color is the same for gamma. Speed is how gamma changes with
spot. Near expiry, charm and color grow like 1/τ, so they dominate the last sessions (ERRATA GV-03).

**Shadow Greeks** answer a different question: "if spot moves and implied vol moves with it as it usually does, how
does my position change?" A plain BS gamma assumes vol stays put. If vol falls when spot rises (s < 0, the usual
equity pattern), the option's value change also picks up vanna and volga terms. The shadow gamma folds them in. It is
a local derivative along a declared vol path, not a new model.

**Regimes** ask which risk dominates a short-dated option book over one session: the gamma P&L from a typical spot
move, or the vega P&L from a typical vol move. Far from expiry vega dominates; close to expiry gamma does. The flip
ratio R puts a number on that and the flip line marks R = 1 on a (spot, sessions-to-expiry) map. It is a heuristic:
it compares a mean with a standard deviation, ignores the correlation of spot and vol moves and the smile, and runs on
a trading-time clock.

## 3. Equations

Black-Scholes-Merton with carry b = r − q, w = +1 (call) / −1 (put), τ the ACT/365F time to expiry:

- d₁ = [ln(S/K) + (b + σ²/2)τ] / (σ√τ), d₂ = d₁ − σ√τ.
- Δ = w·e^{(b−r)τ}·N(w·d₁); Γ = e^{(b−r)τ}·φ(d₁) / (Sσ√τ); vega ν = S·e^{(b−r)τ}·φ(d₁)·√τ = Γ·S²·σ·τ.
- vanna = ∂²V/∂S∂σ = −e^{(b−r)τ}·φ(d₁)·d₂/σ; volga = ∂²V/∂σ² = ν·d₁·d₂/σ.
- charm = ∂Δ/∂t, color = ∂Γ/∂t (per calendar year), speed = ∂Γ/∂S, ultima = ∂volga/∂σ (the GV-16 form). The call
  and put share Γ, ν, vanna, volga, speed, color and ultima.

**Shadow Greeks** (spec §3.6, ERRATA GV-05). Along the vol path σ(S) = σ₀ + s·(S − S₀)/S₀ (s in decimal vol per unit
relative spot move), at the expansion point:

- Δ^sh = Δ + (s/S)·ν,
- Γ^sh = Γ + 2(s/S)·vanna + (s/S)²·volga.

s comes from a float (labelled `"P"`), a `SpotVolBeta` (a trailing regression on history, `"P"`) or a `SkewBeta` from
a fitted surface under a named smile-dynamics rule (labelled `"Q-model:smile_dynamics:<rule>"`, ERRATA GV-30).

**Flip ratio** (spec §3.5.3, ERRATA GV-04). Over one session dt = 1/A (A = `SESSIONS_PER_YEAR`), with σ_σ the
annualized vol-of-vol implied by d vol points per session, σ_σ = d·v_pt·√A (v_pt the `ConventionSet` vol point):

- R = ½·abs(Γ)·S²·σ²·dt / (abs(ν)·σ_σ·√dt) for `basis="mean_vs_sd"`; `"sd_vs_sd"` multiplies R by √2.
- One option (ν = ΓS²στ): R = σ√dt / (2τσ_σ), so R = 1 at τ* = σ√dt/(2σ_σ). At σ = 0.18, τ* = 9/d sessions
  (`"sd_vs_sd"`: 9√2/d, so Helvia's 4 sessions means d = 2.25, or 3.18 under `"sd_vs_sd"`).
- For a position R uses the summed Γ and ν. With flat σ and a common expiry ν is linear in the legs, so the flip is
  still a plane (a 7400 / 7600 call spread has R = 1 at every S at 4 sessions); with per-leg σ (R 0.49–1.83) or mixed
  expiries (a calendar: R 0.08–0.38) it is not (GV-04(c)).

**G4 normalization** (ERRATA GV-34). Each of volga, vanna and charm is divided by its own maximum over a declared
session range with a declared floor (default 1 session). The band-max abs(charm) grows like 1/τ, so its maximum sits at
the floor; the floor is part of the figure.

## 4. Walkthrough

```python
import numpy as np
from dlab.greeks import bsm, regimes
from dlab.greeks.surfaces import option_shadow_surface
from dlab.viz import greeks as vg

# raw higher-order Greeks of one option (per 1.00 σ, θ-type Greeks per calendar year)
g = bsm.greeks(100.0, 100.0, 0.25, 0.0, 0.18, order=2)

# flip ratio and flip time for one option (R1 kernels; σ_σ from d vol points per session)
s_sig = regimes.sigma_sigma_from_d(2.25)
tau_star = regimes.flip_tau(0.18, sigma_sigma=s_sig, dt=1 / 252)      # years; ≈ 4 sessions

# G3 map and G4 timeline (T-less signatures: the sessions axis replaces T)
rmap = regimes.regime_map(np.linspace(7000, 8000, 101), 7500, 0.0, 0.18,
                          sessions_grid=np.geomspace(0.5, 60, 80), d=2.25, quantity=-1000, multiplier=100)
tl = regimes.regime_timeline(7125, 7500, 0.0, 0.18, sessions=np.geomspace(0.1, 252, 400))

# shadow surfaces: s = −0.8 as a float (labelled "P"); display keys end in "_shadow"
surf = option_shadow_surface(np.linspace(7000, 8000, 81), 7500, 0.25, 0.0, 0.18,
                             spot_vol_beta=-0.8, y_axis="tau", y_grid=np.linspace(0.02, 0.25, 30))

# figures (matplotlib loads inside the plot functions)
fig = vg.plot_gk_helvia(vg.gk_helvia_data())
```

The exact keyword sets are in the docstrings; `notebooks/greeks_labs.py` runs the full set and writes nine files
(`gk_g1_atlas.png`, `gk_g2_helvia.png`, `gk_g2_helvia_sigma.png`, `gk_g2_book_spread.png`, `gk_g3_flip_map.png`,
`gk_g3_flip_map_calendar.png`, `gk_g4_timeline.png`, `gk_g4_timeline_band.png`, `gk_shadow.png`);
`DLAB_GREEKS_LABS_QUICK=1` runs reduced grids.

What the run shows:

- G1: every atlas field matches an independent oracle at rtol 1e-10 for call and put, ATM and with carry.
- G2: the Helvia magnitudes match at rtol 1e-9. The caption states the assumed conventions (m_f 50, quantity −1000,
  multiplier 100), the vanna tick mismatch with the source image (U6, ERRATA GV-08) and that the volga extremum sits on
  the edge of the spot window (GV-17).
- Shadow: Γ^sh/Γ ∈ [0.635, 1.378] at s = −0.8 and [0.211, 2.060] at s = −2 on the Helvia grid; a long option has
  Γ^sh < 0 for ln(S/K) ∈ (−0.268, −0.182) at τ = 0.25. A book's shadow surface is the sum of the per-row option
  shadows.
- G4: the volga / vanna argmax ratio is 0.94–1.05 across cases; charm peaks last (about 6–7 sessions at S/K 0.95 and
  1.05); the narrative flag is reported as not supported.

## 5. Limits and open points

- Regimes are heuristic: no Corr(dS, dσ), no smile, trading-time clock τ = sessions/A (ERRATA GV-15).
  `regime_map` handles one option; positions go through `gk_flip_map_data(legs=...)`, which finds the flip line by
  log-log interpolation between grid rows.
- Shadow surfaces are priced sticky strike along their axes; each cell is a local total derivative. Smile-aware
  (sticky-moneyness) surfaces along the spot axis are owner-gated, pending (owner question q22; TR-P7-38). One β per
  underlying; Black-Scholes IV rows only.
- Figures are static matplotlib (3-D axes for the Helvia trio); interactive surfaces are deferred.

Sources: SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.2, §3.5.3, §3.6, §4.2, §4.5, §8 Phases 2–4; catalog GV.C04, GV.C05,
GV.C08; Phase 8 contract §0.3 GR1–GR4, §8 (`docs/contracts/phase8_contract.md`).
