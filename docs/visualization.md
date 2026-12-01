# Visualization: the dashboard, the statistics layer and the build story

Milestones M02 and M03 (plans in `docs/milestones/`). Three things make the library visible:

| What | Where | Shows |
|---|---|---|
| Dynamic dashboard | `notebooks/dlab_dashboard.ipynb` | What the library computes: 91 panels in 7 tabs, with sliders, a book builder and a static export |
| Statistics layer | `dlab.analytics` (`docs/conventions.md` §14) | Return, risk and model-quality statistics as labelled results |
| Build story | `tools/quant_story/` | How the library was built: commits, specs, errata, traceability, tests |

The linear, executed tour `notebooks/dlab_tour.ipynb` is unchanged and remains the place for the worked examples and
their sanity asserts.

## Running the dashboard

```
.venv\Scripts\pip install -e .[notebook]
.venv\Scripts\jupyter notebook notebooks/dlab_dashboard.ipynb      # then Run All
```

The notebook is committed without outputs. *Run All* draws the first tab and the tables; each other tab draws its
panels the first time it is opened (a few seconds to half a minute, depending on the tab and the machine). Sliders
recompute on release. The last cell fails if any panel raised inside its
widget: widget output areas swallow exceptions, so the registry records them.

Headless (as the test suite and CI do): `src/dlab/tests/notebooks/test_notebooks_headless.py` runs the dashboard and
the tour under `nbclient` with the `python3` kernel; on Windows the client uses the selector event loop (zmq warns on
the default one).

## How a panel works

Every panel is a row of the registry `dlab.viz.dashboard.PANELS`: an existing `dlab.viz` data builder (`*_data`),
its `plot_*` function, and the live controls. `render(panel_id, **params)` builds the data (cached per parameter
set), draws it with the unchanged plot function and adds a footer:

```
measure: Q-model:heston  |  data: dlab.viz.explore.xp_heston_vega_data
```

The notebook computes nothing itself (project summary D.4). Where a builder needs an input that only a calculation
provides (a roll solve, a calibration, a simulated path, a PCA), a small cached adapter in the registry builds it
from library calls; the adapter is named in the footer.

**Controls.** Taken from the builder's scalar numeric defaults at ±50%, except where that would leave a model's
domain (the Merton-73 Eq. 46 condition E > d/r, the barrier ratio b ≤ 1 of ERRATA ME-19, ρ ∈ (−1, 1), the marked
spots of the value curve); those panels list explicit ranges. Sample sizes, grids and seeds are never sliders.
`viz/test_dashboard_registry.py` renders every panel at both ends of every slider.

**Speed.** Builders that take seconds at their defaults run with reduced sample sizes and have no sliders:
`bs73_hedging_convergence_data` (2,000 paths, about 2 s instead of 19 s), `vs_gamma_pnl_data` (4,000 paths),
`me73_figure3_data`, `dg_dashboard_data`, the Heston calibration. Everything with sliders recomputes in well under
a second on this laptop; the mechanism (caching, nothing refits when a cheap control moves) is tested, the
stopwatch is reported, not asserted.

## Units and measure labels

Units are in the axis labels and in each data object's `units` mapping. The measure labels follow
`docs/conventions.md` §4:

| Label | Meaning in the dashboard |
|---|---|
| `Q` | Risk-neutral prices and Greeks under Black-Scholes dynamics |
| `Q-model:<id>` | Prices under a named model (`heston`, `merton`, `bachelier`, `sabr`, a law) |
| `Q-model-free` | Model-free quantities (MFIV strip, variance-swap payoff) |
| `P` | Statistics of realised or simulated real-world series (hedging P&L, returns, frontier, factor panels) |
| `P-forecast:<model>` | Forecasts (GARCH family) |
| `traded` | Market quotes (calibration inputs, synthetic chains) |

A footer listing several labels means the figure combines series under different measures (for example a model IV
against a traded IV); they are never summed. "none (a function of model parameters)" marks theoretical curves such
as the rough-volatility scaling functions.

## Statistics (`dlab.analytics`)

Definitions are fixed in `docs/conventions.md` §14. In short: annualisation, the risk-free return and the Sortino
target are required arguments; VaR and ES use the tail probability α ∈ (0, 0.5) and report losses as positive
numbers; historical VaR / ES is the library's `exposure.p_scenarios.var_es`; parametric VaR comes normal (delta-method
bands) or Cornish-Fisher (closed-form ES, bootstrap bands). The dashboard's tab 7 and its *Tables* section show them
on a seeded Student-t series.

## Panels

### 1. Pricing, implied vol and Greeks (Phases 1-2)

| Panel | Shows | Data | Sliders |
|---|---|---|---|
| `sign_table` | Greek sign table across moneyness and maturity | `attribution.sign_table_data` | yes |
| `value_curve` | Option value, delta and gamma across spot | `attribution.value_curve_data` | yes |
| `gk_atlas` | Greek atlas to third order (small multiples) | `greeks.gk_atlas_data` | yes |
| `gk_helvia` | Position Greeks near expiry (Helvia trio) | `greeks.gk_helvia_data` | yes |
| `gk_timeline` | Greek regime timeline to expiry | `greeks.gk_timeline_data` | yes |
| `gk_shadow` | Shadow Greeks under a spot-vol beta | `greeks.gk_shadow_data` | yes |
| `xp_model_prices` | One option, five engines: errors against the closed form | `explore.xp_model_prices_data` | yes |
| `law_price_diff` | Non-Gaussian law prices minus Black-Scholes | `distributions.law_price_diff_data` | yes |
| `gl_american_engines` | American put across seven engines: value, early-exercise premium, error against a fine lattice, cost against accuracy (M04) | `gallery.gl_american_engines_data`; `models.binomial.price`, `models.finite_difference.price` (projection and PSOR), `models.approximations.price` (baw, bjs, bjs2002), `models.lsm.price` | yes |

### 2. Exposure, attribution and defined outcome (Phases 3-4)

| Panel | Shows | Data | Sliders |
|---|---|---|---|
| `binomial_convergence` | Binomial convergence (CRR vs Leisen-Reimer) | `structures.binomial_convergence_data` | no |
| `dynamics_smiles` | Smiles of the BS, Merton and Heston engines | `structures.dynamics_smile_data` | no |
| `payoff` | Defined-outcome payoff with the corrected bounds (ERRATA DO-04) | `dlab.viz.dashboard` adapter → structures | no |
| `engine_smiles` | Cap across pricing engines | `dlab.viz.dashboard` adapter → structures | no |
| `cost_curve` | Package cost against the plug strike | `dlab.viz.dashboard` adapter → structures | no |
| `xp_leg_jacobian` | Leg-bump Jacobian of the cap | `explore.xp_leg_jacobian_data` | yes |
| `cap_curves` | Cap against ATM vol and skew slope | `dlab.viz.dashboard` adapter → structures | no |
| `gl_book_builder` | Book builder: a flat-vol option book, its Greeks and P&L across spot (M03) | `gallery.gl_book_builder_data`; `models.black_scholes.price`, `greeks.units.to_display` | yes |
| `gl_dollar_greeks` | Dollar Greeks by underlying, structure and fund (M03) | `gallery.gl_dollar_greeks_data`; `models.black_scholes.price`, `exposure.Book.from_arrays`, `exposure.aggregate` | yes |
| `gl_spot_vol_pnl` | Spot x vol P&L grid of a book, with the Taylor error (M03) | `gallery.gl_spot_vol_pnl_data`; `exposure.scenarios.revalue_grid`, `exposure.book.Book.from_arrays`, `core.snapshot.MarketSnapshot` | yes |
| `gl_pnl_waterfalls` | P&L attribution three ways: Taylor, step-wise and Shapley (M03) | `gallery.gl_pnl_waterfalls_data`; `attribution.report.attribute`, `attribution.result.AttributionConfig`, `attribution.states.FACTORS` | yes |

### 3. Model-free variance, Merton-73, BS-73 (Phase 5)

| Panel | Shows | Data | Sliders |
|---|---|---|---|
| `vs_payoff` | Variance-swap payoff | `varswaps.vs_payoff_data` | yes |
| `vs_strip_weights` | MFIV strip weights and contributions per strike | `varswaps.vs_strip_weights_data` | yes |
| `vs_replication_error` | Replication error: truncation vs discretisation | `varswaps.vs_replication_error_data` | no |
| `vs_gamma_pnl` | Delta-hedged variance-swap P&L distribution | `varswaps.vs_gamma_pnl_data` | no |
| `vs_jensen_gap` | Vol-swap convexity (Jensen gap) | `varswaps.vs_jensen_gap_data` | yes |
| `me73_figure1` | Merton (1973) Figure 1 | `merton1973.me73_figure1_data` | yes |
| `me73_figure2` | Merton (1973) Figure 2 | `merton1973.me73_figure2_data` | yes |
| `me73_figure3` | Merton (1973) Figure 3 (American, CRR) | `merton1973.me73_figure3_data` | no |
| `me73_figure4` | Merton (1973) Figure 4 | `merton1973.me73_figure4_data` | yes |
| `bs73_figure1` | Black-Scholes (1973) Figure 1 | `bs1973.bs73_figure1_data` | yes |
| `bs73_hedging` | Discrete-hedging error against rebalancing frequency | `bs1973.bs73_hedging_convergence_data` | no |
| `gl_rational_bounds` | No-arbitrage bounds check of an option chain (dlab.diagnostics) (M03) | `gallery.gl_rational_bounds_data`; `diagnostics.rational_bounds.check_chain`, `diagnostics.rational_bounds.rational_bounds_report`, `models.black_scholes.price` | yes |
| `gl_structural` | Structural credit spreads and warrant dilution (Black-Scholes 1973) (M03) | `gallery.gl_structural_data`; `structural.bs1973.structural_value`, `structural.warrants.warrant_price`, `models.black_scholes.price` | yes |
| `gl_vs_mtm_path` | Variance-swap mark-to-market along a path (M03) | `gallery.gl_vs_mtm_path_data`; `data.synthetic.gbm_paths`, `varswaps.VarSwapTerms`, `varswaps.realized_variance` | yes |
| `gl_fair_strike` | Fair variance strike against realised variance (M03) | `gallery.gl_fair_strike_data`; `varswaps.fair_strike_from_prices`, `varswaps.realized_variance`, `varswaps.conventions.DEFAULT_ANNUALIZATION` | yes |
| `gl_jump_bias` | Jump bias of the variance-swap replication (Merton jumps) (M03) | `gallery.gl_jump_bias_data`; `varswaps.jump_bias (analytic fields plus numerical strip via merton.price and measures.mfiv_from_prices)`, `varswaps.jumps._real (input validation before sizing the strike grid)` | yes |

### 4. P-measure volatility (Phase 6)

| Panel | Shows | Data | Sliders |
|---|---|---|---|
| `vf_paths` | GARCH-family conditional volatility paths | `volforecast.vf_paths_data` | no |
| `vf_term_structure` | Forecast term structure of total variance | `volforecast.vf_term_structure_data` | yes |
| `vf_nic` | News-impact curves | `volforecast.vf_nic_data` | no |
| `vf_forecast_value` | Value of a volatility forecast | `volforecast.vf_forecast_value_data` | yes |
| `vf_dashboard` | Volatility-forecast dashboard | `volforecast.vf_dashboard_data` | yes |
| `rough_scaling` | Rough volatility: scaling of log-vol increments (H estimate) | `dlab.viz.dashboard` adapter → roughvol | no |
| `rough_fsv_m2` | Rough volatility: second moment of increments | `roughvol.rough_fsv_m2_data` | yes |
| `rough_f_theta` | Rough volatility: f(theta) | `roughvol.rough_f_theta_data` | yes |
| `rough_m_delta` | Rough volatility: m(q, Delta) | `roughvol.rough_m_delta_data` | yes |
| `rough_kernel_weights` | Rough volatility: forecast kernel weights | `roughvol.rough_kernel_weights_data` | yes |
| `gl_dm_matrix` | Diebold-Mariano matrix and QLIKE / MSE loss table (M03) | `gallery.gl_dm_matrix_data`; `volforecast.garch.GarchSpec`, `volforecast.garch.simulate`, `volforecast.garch.ParamForecaster` | yes |
| `gl_mincer_zarnowitz` | Mincer-Zarnowitz regression of realised on forecast variance (M03) | `gallery.gl_mincer_zarnowitz_data`; `volforecast.garch.GarchSpec`, `volforecast.garch.simulate`, `volforecast.ewma.ewma_variance` | yes |
| `gl_rolling_losses` | Rolling-origin QLIKE losses of volatility forecasters (M03) | `gallery.gl_rolling_losses_data`; `volforecast.garch.simulate`, `volforecast.garch.GarchSpec`, `volforecast.garch.ParamForecaster` | yes |
| `gl_garch_diagnostics` | GARCH(1,1) fit diagnostics: residuals, QQ, ACF, parameters (M03) | `gallery.gl_garch_diagnostics_data`; `volforecast.garch.GarchSpec`, `volforecast.garch.simulate`, `volforecast.garch.fit` | yes |

### 5. Q calibration and Monte Carlo (Phase 7)

| Panel | Shows | Data | Sliders |
|---|---|---|---|
| `cal_sabr_deltas` | SABR deltas (Bartlett vs Hagan) | `calibration.cal_sabr_deltas_data` | yes |
| `xp_surface` | Implied-vol surface slices and total variance, arbitrage-checked | `explore.xp_surface_data` | yes |
| `xp_surface_inverted` | An inverted term structure: the calendar-arbitrage finding | `explore.xp_surface_data` | no |
| `xp_calibration_residuals` | Heston calibration residuals by expiry and strike | `explore.xp_calibration_residuals_data` | no |
| `xp_heston_vega` | Heston four-way vega across strikes | `explore.xp_heston_vega_data` | yes |
| `mc_se_ladder` | Monte Carlo standard-error ladder by control variate | `dlab.viz.dashboard` adapter → mc_lab | no |
| `mc_merton_smile` | Merton jump-diffusion smile | `dlab.viz.dashboard` adapter → mc_lab | yes |
| `gl_surface_3d` | Implied-vol surface in 3-D (M03) | `gallery.gl_surface_3d_data`; `data.synthetic.bs_chain`, `vol.surface.build_surface` | yes |
| `gl_multistart` | Latin-hypercube multistart spread of a SABR calibration (M03) | `gallery.gl_multistart_data`; `calibration.sabr.fit_smile`, `calibration.least_squares.QuoteSet.from_arrays`, `calibration.least_squares.CalibrationResult.starts / diagnostics['best_start'] / diagnostics['multistart_dispersion']` | yes |
| `gl_sabr_risk` | SABR risk bars: delta, vega and parameter sensitivities (M03) | `gallery.gl_sabr_risk_data`; `vol.sabr.sabr_risks`, `vol.sabr.price`, `vol.sabr.hagan_atm_vol` | yes |
| `gl_sabr_smile` | SABR smile from raw parameters (Hagan) (M03) | `gallery.gl_sabr_smile_data`; `vol.sabr.hagan_vol`, `vol.sabr.hagan_atm_vol`, `vol.sabr.alpha_from_atm` | yes |
| `gl_heston_schemes` | Heston Monte Carlo bias against the CF for full-truncation Euler and Andersen QE; Heston and Bates smiles (M04) | `gallery.gl_heston_schemes_data`; `models.heston.price_mc` (`scheme="qe"`), `models.heston.price`, `models.bates.price`, `vol.implied_vol` | yes |

### 6. Reference replications and labs (Phase 8)

| Panel | Shows | Data | Sliders |
|---|---|---|---|
| `ba_fig1_2` | Bachelier: forward carry (Figures 1-2) | `bachelier.ba_fig1_2_data` | yes |
| `ba_fig3` | Bachelier: forward payoff (Figure 3) | `bachelier.ba_fig3_data` | no |
| `ba_fig4_6` | Bachelier: prime payoffs (Figures 4-6) | `bachelier.ba_fig4_6_data` | yes |
| `ba_fig5` | Bachelier: prime density (Figure 5) | `bachelier.ba_fig5_data` | yes |
| `ba_fig7_10` | Bachelier: combinations (Figures 7-10) | `bachelier.ba_fig7_10_data` | yes |
| `ba_fig11` | Bachelier: absorbed density (Figure 11) | `bachelier.ba_fig11_data` | yes |
| `ba_density_fan` | Bachelier: density fan | `bachelier.ba_density_fan_data` | no |
| `ba_prime_curve` | Bachelier: prime curve | `bachelier.ba_prime_curve_data` | yes |
| `ba_fp_density` | Bachelier: first-passage density | `bachelier.ba_fp_density_data` | yes |
| `ba_touch_rule` | Bachelier: touch rule by Monte Carlo | `bachelier.ba_touch_rule_data` | no |
| `ba_bs_comparison` | Bachelier vs Black-Scholes prices and vols | `bachelier.ba_bs_comparison_data` | yes |
| `ba_hedging` | Bachelier: discrete hedging | `bachelier.ba_hedging_data` | no |
| `mv_frontier` | Markowitz frontier with the GMV point | `dlab.viz.dashboard` adapter → meanvar | no |
| `xp_frontier_weights` | Markowitz frontier weights and the effective number of holdings | `explore.xp_frontier_weights_data` | no |
| `sa_scree` | Stat-arb: eigenvalue scree vs the Marchenko-Pastur edge | `dlab.viz.dashboard` adapter → statarb | no |
| `sa_mp_histogram` | Stat-arb: eigenvalue histogram vs the Marchenko-Pastur law | `dlab.viz.dashboard` adapter → statarb | no |
| `h93_fig1` | Heston (1993) Figure 1: densities | `heston93.h93_fig1_data` | no |
| `h93_fig2` | Heston (1993) Figure 2 | `heston93.h93_fig2_data` | no |
| `h93_fig3` | Heston (1993) Figure 3: smiles | `heston93.h93_fig3_data` | no |
| `h93_fig4` | Heston (1993) Figure 4 | `heston93.h93_fig4_data` | no |
| `id_power` | Greek identification: power by sample size | `identification.id_power_data` | yes |
| `dg_graph` | Distribution relationship graph | `dgraph.dg_graph_data` | no |
| `dg_d5` | Lattice convergence envelope (D5) | `dgraph.dg_d5_data` | no |
| `dg_dashboard` | Distributions dashboard | `dgraph.dg_dashboard_data` | no |
| `gl_var_fan` | VaR fan of a book from the P-scenario sample (M03) | `gallery.gl_var_fan_data`; `volforecast.garch.simulate`, `volforecast.garch.GarchSpec`, `exposure.p_scenarios.shocks_from_garch` | yes |
| `gl_vrp_history` | Variance risk premium history: model-free implied against realised (M03) | `gallery.gl_vrp_history_data`; `measures.mfiv_from_prices`, `models.black_scholes.price`, `varswaps.realized.realized_variance` | yes |
| `gl_eigenportfolios` | Eigenportfolio weights and explained variance (M03) | `gallery.gl_eigenportfolios_data`; `statarb.factors.corr_pca`, `statarb.factors.eigenportfolios`, `statarb.factors.WEIGHT_PRESETS` | yes |
| `gl_fdr_size` | False discovery rate (Benjamini-Hochberg) and test size under the null (M03) | `gallery.gl_fdr_size_data`; `attribution.identification.adjust_pvalues`, `econometrics.regression.ols` | yes |

### 7. Performance and risk statistics (dlab.analytics)

| Panel | Shows | Data | Sliders |
|---|---|---|---|
| `xp_return_stats` | Return, drawdown and VaR / ES statistics of a seeded return series | `explore.xp_return_stats_data` | yes |

## Coverage

M03 (plan: `docs/milestones/M03_visualization-complete/PLAN.md`) built every chart M02 deferred: the Should items
(dollar Greeks, spot × vol grid, Diebold-Mariano matrix, Mincer-Zarnowitz), the P&L waterfalls, VaR fan and VRP
history, and the whole Could tier, including the book builder (a notebook cell over `gallery.gl_book_builder_data`)
and the static export below. Every package of `src/dlab` is used by at least one panel's builder;
`src/dlab/tests/infra/test_m03_gallery.py` keeps it so.

## Static export

```
.venv\Scripts\python tools\export_dashboard_html.py            # -> build/dashboard/index.html (git-ignored)
```

Renders every panel at its defaults into one self-contained HTML page (images inline, no scripts, no network): a
read-only copy of the dashboard to open from disk or attach. A panel that fails to render is listed on the page and
fails the command.

## Caveats

- Panels show synthetic or paper-parameter data; nothing here is a market view.
- Widgets are tested at their defaults and at the ends of every slider; combinations of slider values are not.
- There is no 3-D rotation (ipympl is not in the `[notebook]` extra); 3-D figures are static.
- Timing depends on the machine: on the development laptop the same panels ran 3x slower depending on core
  placement (the effect recorded as owner question O-2). Building every tab up front took 65 s in one state and
  over 250 s in another, which is why tabs build on first opening.

## Build story

`python tools/quant_story/build_story_data.py --standalone` writes `tools/quant_story/story_standalone.html`
(git-ignored); open it from disk. Milestone snapshots live in `docs/milestones/MNN_*/`. The page loads d3, plotly.js
and KaTeX from cdnjs with integrity hashes (plotly.js here is an owner-approved exception to the matplotlib default,
M02 decision O2); without a network the charts show a message instead of drawing.
