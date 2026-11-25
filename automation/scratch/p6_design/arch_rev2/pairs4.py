PAIRS = [
(r"""                   conventions=ConventionSet(), tau_min_minutes=TAU_MIN_MINUTES_DEFAULT) -> Mapping[str, GreekSurface]""",
 r"""                   conventions=ConventionSet(), tau_min_minutes=TAU_MIN_MINUTES_DEFAULT,
                   sessions_per_year=SESSIONS_PER_YEAR) -> Mapping[str, GreekSurface]"""),
(r"""                 allow_large_vol_shocks=False, seed=DEFAULT_SEED) -> Mapping[str, GreekSurface]""",
 r"""                 allow_large_vol_shocks=False, seed=DEFAULT_SEED,
                 sessions_per_year=SESSIONS_PER_YEAR) -> Mapping[str, GreekSurface]"""),
(r"""                      tau_min_minutes=TAU_MIN_MINUTES_DEFAULT) -> Mapping[str, GreekSurface]""",
 r"""                      tau_min_minutes=TAU_MIN_MINUTES_DEFAULT,
                      sessions_per_year=SESSIONS_PER_YEAR) -> Mapping[str, GreekSurface]"""),
(r"""`"sessions"` n gives τ = n/A (labelled trading-time mode, A = `conventions.time_basis` when 252,
else `SESSIONS_PER_YEAR`; GV-15 note in diagnostics);""",
 r"""`"sessions"` n gives τ = n/A (labelled trading-time mode, A = the `sessions_per_year` keyword, default
`core.daycount.SESSIONS_PER_YEAR`, never derived from `ConventionSet.time_basis`; GS3; GV-15 note in diagnostics);"""),
(r"""`"sigma"` overrides every `bs_iv` row's IV. τ_eff = max(τ, τ_min) with the clamp recorded (GS2); τ < 0 raises.""",
 r"""`"sigma"` overrides every `bs_iv` row's IV. τ_eff = max(τ, τ_min) with the clamp recorded (GS2); τ < 0 raises.
σ = 0 cells (GS8): no σ clamp; bsm's degenerate branch gives the forward-moneyness limits, and the forward-kink cells
S = K·e^{−bτ} are the R2 NaN-plus-warning cells, counted in `diagnostics["nan_cells"]` with reason `sigma_zero_kink`."""),
(r"""                           lookahead=None, iv_tag="unspecified") -> SpotVolBeta""",
 r"""                           lookahead=None, iv_tag="unspecified") -> SpotVolBeta
#   GS7 input rules: dates (when given, for both spot and iv) must be identical, else ValueError naming iv; zero-change
#   IV runs counted (diagnostics["zero_dsig_runs"]: count, longest) with a warning when the longest run >= 5 pairs;
#   iv_tag in {"fixed_strike", "atm_constant_maturity", "unspecified"} (semantics and GV-30 sign note in the docstring)"""),
(r"""| G10 trailing β | noiseless recovery (max err ≤ 1e-12; measured 4.4e-16); future-perturbation (data after t₀ 500 changed: β[:501] identical, β[501] changes);""",
 r"""| G10 trailing β | noiseless recovery (max err ≤ 1e-12; measured 4.4e-16); future-perturbation (data after t₀ 500 changed: β[:501] identical, β[501] changes) and append (extend by 100 pairs: earlier β identical); mismatched spot / iv dates raise naming `iv`; an IV series with a 6-pair flat run records `zero_dsig_runs` and warns; `iv_tag` recorded in `provenance`;"""),
(r"""| performance (`performance`) | 241 × 120 cells × 4-leg BS package at order 3 ≤ 1 s (bsm alone 0.038 s for 115,680 cells) | generous guard |""",
 r"""| performance (`performance`) | 241 × 120 cells × 4-leg BS package at order 3 ≤ 1 s (bsm alone 0.038 s for 115,680 cells; 0.07 s through `price_positions`, probe `fa5_surface_perf.py`) | generous guard |
| σ = 0 (GS8, GV-18) | `option_surface` with `y_axis="sigma"`, y_grid including 0.0, S_grid containing the forward kink S = K·e^{−bτ}: finite forward-moneyness values elsewhere (Δ ∈ {0, e^{−qτ}}, Γ = 0), NaN only at the kink with `nan_cells` reason `sigma_zero_kink` and the R2 warning; no σ floor anywhere (a cell at σ = 1e-5 equals bsm at 1e-5) | exact / rtol 1e-12 |
| sessions axis (GS3) | `y_axis="sessions"` with `sessions_per_year=SESSIONS_PER_YEAR` gives τ = n/252 and records `basis="trading_time"`, A; passing `sessions_per_year=260` gives τ = n/260 (no dependence on `ConventionSet.time_basis`) | rtol 1e-15 |"""),
]
