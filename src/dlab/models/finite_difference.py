"""Finite-difference theta-scheme solver — Model 4.

Purpose: European and American vanillas from the Black-Scholes PDE on a uniform log-spot grid, one
shared grid for a whole strike chain, with grid-read Greeks.

Equations: in x = ln S and remaining time tau = T - t the PDE has constant coefficients,
  dV/dtau = 1/2 sigma^2 V_xx + nu V_x - r V,   nu = r - q - sigma^2/2.
Central differences on n_space nodes (odd, so ln S sits on the centre node) give the tridiagonal
weights a = sigma^2/(2dx^2) - nu/(2dx), b = -sigma^2/dx^2 - r, c = sigma^2/(2dx^2) + nu/(2dx).
theta-family stepping in tau: 0 explicit, 1 fully implicit, 0.5 Crank-Nicolson (default) with
Rannacher start-up (first two steps implicit) to damp the payoff-kink oscillation. American exercise
by projection V = max(V, intrinsic) after each step (default, ``american_solver="projection"``), or
(M04, catalog MS.C14) by projected SOR on each step's linear complementarity problem
(``american_solver="psor"``; section "American LCP by PSOR" below).
- Cell Peclet number Pe = |nu| dx / sigma^2. a, c >= 0 (no negative off-diagonal weight) iff
  Pe <= 1 (the classical "cell Reynolds number <= 2" for D = sigma^2/2).
- Domain: half-width L = max(5 sigma sqrt(T), max_K |ln(K/S)| + 3 sigma sqrt(T)) around ln S
  (vol-aware; dx = 2L/(n_space - 1)). American: when the perpetual early-exercise boundary
  S_inf = K g/(g - 1) (g the root of 1/2 sigma^2 g^2 + nu g - r = 0 that is < 0 for puts, r > 0,
  and > 1 for calls, q > 0; S_inf bounds the finite-maturity boundary from the far side) lies
  within the drift footprint |nu| T + 5 sigma sqrt(T), L is widened to |ln(S/S_inf)| +
  sigma sqrt(T) so the exercise region (where V = intrinsic exactly) reaches the wall.
- Dirichlet walls at the slice's remaining time tau (ERRATA MS-22), equal to the sigma -> 0
  value at the wall node: European max(phi (S_w e^{-q tau} - K e^{-r tau}), 0) (the deep in/out
  of the money asymptote, never negative, exact as sigma -> 0); American the deterministic
  optimal-exercise value max_{t <= tau} e^{-rt} payoff(S_w e^{(r-q)t}) (>= intrinsic and >= the
  European wall).
- Explicit stability (ERRATA MS-06, MS-30): all three explicit weights must be >= 0:
  p_d = dt a, p_u = dt c (i.e. Pe <= 1, dx <= sigma^2/|nu|) and p_m = 1 + dt b
  (dt (sigma^2/dx^2 + r) <= 1). With nonnegative weights summing to 1 - r dt the scheme is
  monotone and max-norm stable; this implies the von Neumann conditions
  dt (sigma^2/dx^2 + r/2) <= 1 and dt nu^2 <= sigma^2, so no further condition is needed.
  A violation on the price or on any Greek bump leg raises ValueError naming the minimum
  n_space (ceil(2 L |nu| / sigma^2) + 1, odd) and/or n_time.
- Implicit / CN: 1 < Pe <= 3 runs and sets ``diagnostics["monotonicity_warning"]`` (naming the
  negative weight: p_d when nu > 0, p_u when nu < 0). Pe > 3 cannot be resolved on this grid
  (measured on 360 chain cells: errors grow ~linearly with Pe and reach the time value
  0.4 S sigma sqrt(T) beyond Pe ~ 5): price and Greeks are NaN with ``diagnostics["error"]``
  naming the n_space that gives Pe <= 1. The cut at 3 (not 1) keeps the coarse grids of the
  bug-catalog domain test (Pe 2.5 at n_space = 101) usable.
- Default grid (Phase 2; ``n_space=None``, ``n_time=None``), with w = sigma sqrt(T) and
  rho = |nu| T / w (the drift over the life in units of w):
    dx <= w / (20 sqrt(max(1, rho)))   and   Pe <= 1           (n_space >= 401, odd)
    drift Courant |nu| dt/dx <= 1 when a strike lies within 6 w + 3 |nu| T/200 + 3 dx of the
    forward (farther strikes are insensitive to it)                          (n_time >= 200)
  plus, for the explicit scheme, dt (sigma^2/dx^2 + r) <= 1 on every leg solved on the grid,
  and, for implicit / explicit (theta_s != 1/2, fix round E1), the first-order time error
  |theta_s - 1/2| dt T |d2V/dtau2| at the at-the-forward strike K = S e^{(r-q)T} within
  5e-4 of its price (d2V/dtau2 from the BSM value; sized at that one strike so n_time does not
  depend on the rest of the chain). Near the forward at low volatility d2V/dtau2 ~
  (nu/sigma)^2 V/T^2: the numerical diffusion nu^2 dt that left implicit +7.5% / explicit
  -1.2% at sigma = 0.5% (+5.3% / -0.6% at 1%, implicit +1.4% at 2%) on the Phase 2 draft
  grid, silently; now 4.3e-4 / -2.8e-4 at sigma = 5%, 4.5e-4 / -5.5e-4 at 2% (5820 steps),
  6.0e-4 / -6.2e-4 at 1% (20000-step cap), and at 0.5% 2.5e-3 with a warning (the cap).
  Caps: n_space <= 20001, n_time <= 20000, n_space x n_strikes <= 2e5 and
  n_space x n_time x n_strikes <= 4e7 (0.5-3 s; under that budget the spacing target yields to
  the Courant condition, never to Pe <= 1). Measured near-forward error (CN + Rannacher,
  Courant <= 1, 7 markets with rho in [0.1, 50]) ~0.05 max(1, rho) (dx/w)^2 S w, so the target
  keeps it near 1e-4 S w, about 3e-4 of the at-the-forward price. A single strike with
  rho <= 4 (e.g. sigma >= 1.25% at |nu| = 5%, T = 1) keeps the Phase 1 grid exactly (401 x 200,
  dx = w/40). The Phase 1 default (401 x 200 for every market) under-resolved chains whose far
  strikes set the domain, with no diagnostic: 1 day, sigma = 10%, r = 5%, K = 50/100/200 gave
  ATM 0.20218 vs BSM 0.215722 (-6.3%), now 0.215655 (-3.1e-4) on 5419 x 200 nodes. Integer
  n_space / n_time fix the grid (n_space rounded up to odd) exactly as in Phase 1.
- Resolution warnings (``diagnostics["warnings"]``): dx above twice the spacing target with a
  finite strike within 3 w + 3 dx of the forward (error estimate and the n_space needed in the
  text), 1 < Courant <= 3 with a strike near the forward (the n_time needed), and (fix round
  E1; implicit / explicit, any n_time) a strike whose estimated first-order time error
  exceeds 1e-3 of max(V, 1e-2 x 0.4 S e^{-qT} sigma sqrt(T)) (the n_time needed; e.g. the
  out-of-the-money wing of an implicit sigma = 20% chain, K = 165: +2.6% at the automatic 256
  steps, estimate +2.3%); all say when the automatic grid stopped at a cap. The estimate
  (``_time_error``) tracked the measured error to ~10% on the review cases.
- Accuracy gate, per strike (NaN + ``diagnostics["error"]``; (i) and (iii) are decided before
  the solve, so a chain whose every strike fails them is not solved, nor are its Greek legs
  -- fix round E2: sigma = 4e-4 at the forward with greeks=True took 14 s to return NaN, now
  ~1 ms; (ii) needs the solution): (i) when
  dx > sigma sqrt(T) (a chain whose far strikes set the domain) strikes within 3 dx of the
  forward, |ln(S/K) + nu T| < 3 dx, have an unresolved kink (measured: up to 7% of
  S sigma sqrt(T) at dx = sigma sqrt(T), 40%, i.e. the whole time value, at dx >> sigma sqrt(T);
  strikes farther out stay within 0.4%); (ii) when Pe > 1, prices outside the static no-arbitrage
  bounds (European: forward intrinsic and S e^{-qT} / K e^{-rT}; American: the deterministic
  exercise value and S max(1, e^{-qT}) / K max(1, e^{-rT}), ERRATA MS-28) by more than
  1e-3 S e^{-qT} w + 1e-6 max(S, K), e.g. a put of 0.085 returned as -0.090 (unchanged from
  Phase 1; see Limitations for the small negative prices inside that tolerance);
  (iii) (Phase 2) when the drift Courant number |nu| dt/dx exceeds 3, strikes within
  6 w + 3 |nu| dt + 3 dx of the forward (measured near-forward error at Peclet <= 1: Courant 1
  -> ~2e-3 S w, 3.1 -> 6e-3, 4 -> 2e-2, 6.7 -> 6e-2, 12.5 -> 6e-2, 50 -> 0.4 S w).
- sigma sqrt(T) <= 1e-6 (and sigma <= 1e-12, T <= 1e-12) returns the sigma -> 0 / T -> 0 limits
  shared with ``dlab.models.binomial``: European via the closed form (``black_scholes``, exact),
  American by deterministic optimal exercise (the time value dropped is of order
  S sigma sqrt(T) <= 1e-6 S). Below this threshold the drift footprint |nu| T is far wider than
  any affordable grid resolves.
Greeks (raw calculus, opt-in, docs/conventions.md §2): delta and gamma by central differences on
the final slice (chain rule from x to S); theta = dV/dt per calendar year = -dV/dtau, read from
the last three time slices with the second-order one-sided formula
-(3V_T - 4V_{T-dt} + V_{T-2dt})/(2dt) (needs n_time >= 3; its step is the grid's own
dt = T/n_time, so the stencil spans 2T/n_time and its error falls with the grid, unlike a fixed
re-pricing bump); vega (per 1.00 sigma) and rho (per 1.00 r, q fixed) by central re-solves on
the SAME grid, divided by the width actually taken
(``central_bump``; the sigma leg is clipped at 0). A bump leg that the grid cannot resolve (NaN by
the Pe > 3 rule or the accuracy gate) falls back to a one-sided difference, recorded in
``diagnostics["warnings"]``; Greeks of a NaN price are NaN.
Units: T in years (ACT/365F), r, q, sigma annualized decimals.

Inputs: S, K, T, r, sigma, q broadcast; a scalar market with an array of strikes is solved on one
grid (multiple right-hand sides; LAPACK dgttrf once per scheme weight, dgttrs per step),
heterogeneous markets by an element loop (each element sizes its own default grid). Return
shapes (owner decision R1, ``dlab._util.arrays.finalize``): Python floats when all six numeric
inputs are 0-d, else arrays of the broadcast shape (a one-element input stays shape (1,); Phase 1
collapsed it to a float). ValueError for S < 0, K <= 0, T < 0, sigma < 0, unknown
right/style/scheme, None / non-numeric inputs and +/-inf in any of S, K, T, r, sigma, q (D-inf,
naming the argument), and for n_space / n_time that are not integers (bool, float, inf, NaN, str;
None selects the default grid) or n_space < 3, n_time < 1 (< 3 with greeks). NaN inputs give NaN
outputs (price and Greeks). Labels (D-measure): ``measure = "Q"``,
``model_id = "finite_difference:<scheme>"``. Diagnostics add ``n_space_auto`` / ``n_time_auto``
and ``courant``; ``n_space`` / ``n_time`` report the grid actually used. Limits: S = 0, T = 0 and
sigma = 0 use the same closed limits as ``dlab.models.binomial`` (European sigma = 0 / T = 0 via
``black_scholes``; American sigma = 0 by deterministic optimal exercise, American T = 0 by the
expiry limits with theta 0 in the exercise region), including its Dirac-gamma cells (owner
decision R2: gamma NaN + ``diagnostics["warnings"]`` at T = 0 on the strike, the sigma = 0
forward kink and the American exercise kinks). The grid itself never produces a Dirac cell.

Sources: SPEC_DERIVATIVES_LAB §3.4 (log-space theta-scheme, Rannacher, American projection;
the theta-scheme's local error (theta - 1/2) dt^2 L^2 V, standard modified-equation analysis);
ERRATA MS-06 and MS-30 (explicit: all weights p_u, p_m, p_d >= 0), MS-22 (boundary at tau),
MS-28 (American upper bounds, used by the accuracy gate); specs/COMPONENT_CATALOG MS.C13;
IMPLEMENTATION_PLAN §1.2 (BC at calendar time, explicit garbage, clipped bumps divided by 2h),
§4 Phase 2 (grid sizing in sigma sqrt(T); R1, R2, D-inf, D-measure per the Phase 2 interface
contract §0, §1, §9). Phase 5 diagnostics: interface contract §7.4 (decisions M8, M11),
SPEC_MERTON_1973 §3.6 (Eqs. 44a/44b/45), §4 Fig. 3, catalog ME.C11, ME.C18; ERRATA ME-02 (and its
Phase 5 clarification: the automatic grid at long maturity), ME-26 (gate).
PSOR (M04): specs/COMPONENT_CATALOG MS.C14; Cryer (1971), SIAM J. Control 9(3),
"The solution of a quadratic programming problem using systematic overrelaxation" (projected
SOR for the LCP); Wilmott, Howison & Dewynne (1995), The Mathematics of Financial Derivatives,
ch. 9 (American LCP, PSOR); Young (1971) (optimal SOR factor for consistently ordered
matrices); Forsyth & Vetzal (2002), SIAM J. Sci. Comput. 23(6) (projection vs exact LCP,
convergence order of CN American); Reisinger & Whitley (2014), IMA J. Numer. Anal. 34(3)
(order reduction of uniform-step CN at the expiry free boundary). No ERRATA ids apply (the
catalog card states no equations).

Limitations:
- Central differencing in x is not monotone for 1 < Pe <= 3 (flagged; measured errors up to ~8%
  of S sigma sqrt(T) on coarse grids). Small negative prices inside the gate (ii) tolerance
  1e-3 S e^{-qT} sigma sqrt(T) pass with only ``monotonicity_warning`` on caller-chosen grids
  with 1 < Pe <= 3: the bug-catalog domain grid (n_space = 101, n_time = 50; S = K = 100, T = 1,
  r = 5%, sigma = 1%, chain 80-125, Pe 2.53) gives the K = 100 put -1.2e-4 (BSM 8.4e-9), and
  401 x 200 nodes at T = 5, r = 20%, q = 5%, sigma = 2% (Pe 1.9) a deep-OTM put -6.2e-5. The
  default grid removes both (Pe <= 1: 5.0e-8 and >= 0); tightening the tolerance would also
  NaN deep in-the-money strikes that sit 1.9e-4 below the forward intrinsic on the same coarse
  grid (discretization, not oscillation). No upwinding is offered: monotone upwind or
  exponentially fitted schemes add numerical variance ~|nu| dx (sigma_eff^2 = Pe coth(Pe)
  sigma^2), which misprices options near the forward by more than the central scheme does
  and, for the fitted scheme, breaks the exact drift of S (in-the-
  money error S (sigma_eff^2 - sigma^2) T / 2). Pe > 3 returns NaN; refine n_space.
- The European domain is not widened for drift: the walls carry the sigma -> 0 value, which is
  exact on the inflow side (the drift carries the wall's forward away from the strikes) and only
  felt through a boundary layer of width ~sigma^2/|nu| on the outflow side. Widening by |nu| T
  was less accurate at fixed n_space because dx grows.
- American: the domain is widened to reach the perpetual boundary only when that boundary lies
  within the drift footprint; otherwise the wall value is the deterministic (sigma = 0) American
  value, which omits the wall's own sigma-premium. Band exercise regions (r < 0 puts with q < r,
  q < 0 calls with r < q) are not specially handled. American exercise by projection is first
  order in dt near the free boundary; ``american_solver="psor"`` removes that splitting error
  (section "American LCP by PSOR").
- One grid per strike chain: L covers the farthest strike, so each strike's price (and error)
  depends on the other strikes in the call (ATM S = K = 100, T = 1, r = 5%, sigma = 20%:
  10.44997 alone, 10.44829 in a chain with K = 1000 on the default grid, 583 nodes (10.44579 on
  the Phase 1 401); BSM 10.45058); when a cap binds, the near-forward strikes of a wide chain can
  be NaN (gate (i)) or carry a resolution warning although each alone is fine.
- Low-vol limits of the uniform grid (Pe <= 1 together with Courant <= 1 costs ~sigma^-4): a
  single strike at S, T = 1, r = 5% is priced for every sigma sqrt(T) > ~8.3e-6 (Phase 1: NaN for
  sigma in (1e-6, 4e-4]); NaN (Pe > 3 at the 20001-node cap) remains for sigma sqrt(T) in
  (1e-6, 10 |nu| sqrt(T) / (3 x 20000)], i.e. (1e-6, ~8.3e-6] there. A strike AT the forward
  needs the drift resolved too: within 1e-3 for sigma >= 1e-3 (rT = 0.05; Phase 1: NaN for
  sigma <= 2e-3), within 9e-4 with a Courant warning at sigma = 6e-4, NaN with an error naming
  the n_space / n_time needed for sigma <= 4e-4 (before solving: no time spent).
- Cost (fix round E2): the automatic grid caps n_space x n_time x n_strikes at 4e7 node-steps
  PER SOLVE (~0.6 s measured on the loaded CI box); greeks=True solves up to five times (base,
  sigma and r legs), so a call costs up to 2e8 node-steps (~3 s), and heterogeneous arrays
  multiply that by the number of elements. There is deliberately no total budget across the
  legs: sharing it would make the base grid, hence the price, depend on the greeks flag.
  Measured (review repros, Phase 2 draft -> now, same grids and prices): sigma = 1e-3 at the
  forward with greeks 35 s -> 3.0 s (9117 x 4300 nodes; 13.8 s -> ~1.2 s on the reviewer's
  box), its American put 6.0 s -> 3.1 s, 50-strike sigma = 0.5% chain with greeks 14.6 s ->
  3.2 s, five low-vol markets 7.7 s -> 0.8 s. Most of the former time was subnormal arithmetic
  in the LAPACK back-substitution (Gaussian tails; 4500 subnormal entries per step at
  sigma = 1e-3): the solve now carries an exact constant solution of the scheme as an offset
  (``_solve``), and the right-hand side is built in preallocated buffers.
- CN accuracy is O(dx^2 + dt^2) only when the strike sits on (or the error is averaged over) grid
  nodes; off-node strikes see an O(dx^2) kink error that oscillates with the strike position.
- The element loop solves one grid per element: heterogeneous arrays cost one solve (five with
  greeks) per element.
- The error model behind the default grid and the warnings was measured on European calls near
  the forward (strikes on and off the nodes); American cells add the first-order projection
  error, which the sizing does not target (the implicit / explicit time-error estimate uses
  the European d2V/dtau2 as a proxy for American strikes).
- Implicit / explicit: n_time is sized at the at-the-forward strike only; out-of-the-money
  strikes at low volatility can need far more steps (sigma = 2%, K = 110: ~1e5) and are
  warned, not resized. The explicit default grid can still raise (positivity needs more steps
  than the work budget allows, e.g. sigma = 0.5% with strikes 95-110: n_time >= 4004 at
  n_space = 2793 against a 3580 cap); the message names the n_time needed (pre-existing).
- Shares private helpers with ``dlab.models.binomial`` (limits, broadcasting, result labels,
  input validation, bump fallback, exercise-boundary keys).
- Automatic grid at long maturity (ERRATA ME-02 Phase 5 clarification; contract decision M11):
  the automatic grid is validated only for T <= 10 and sigma sqrt(T) <= 2. Outside that domain it
  is silently inaccurate: American put S = K = 100, r 5%, sigma 30%, T = 100: 22.895229 (-1.376%
  vs Eq. 52); European call there +0.26% at T = 100 and 113.636074 > S at T = 1000 (violates
  C <= S). Phase 5 makes it non-silent WITHOUT changing any price: every run whose space or time
  grid was auto-sized with T > 10 or sigma sqrt(T) > 2 gets the ``auto_grid_long_maturity``
  warning and flag (Exercise-boundary and long-maturity diagnostics, below). Fixing the grid is
  owner question §14 #18; pass explicit n_space / n_time (e.g. 1601 x 8000: 23.203030, -0.050%).
- Exercise-boundary curve: single-option calls only; projection makes the boundary first order
  in dt; node_spacing is the first-order local spacing S* dx of the log grid. Per time step the
  capture compares only the in-the-money interior nodes from a 3-node window next to the
  previous step's S* onward (two vector operations and an argmax; exact: it falls back to the
  rest of the in-the-money range when the window holds no exercised node). Overhead (shared box,
  S = K = 100 put, min over interleaved runs, review R3-F3; capture on vs off, and vs the Phase 4
  engine): +15% to +19% on the automatic 401 x 200 grid, +14% to +17% at 801 x 2000, +10% to
  +15% at 1601 x 8000 (the reviewer measured +37% there with the full in-the-money scan);
  contract target <= 25%.

American LCP by PSOR (M04, catalog MS.C14; ``american_solver="psor"``)
- Each step solves the linear complementarity problem on the interior nodes
    M v >= f,   v >= g,   (M v - f)'(v - g) = 0,   M = I - th dt A (tridiagonal),
  f = (I + (1 - th) dt A) v_prev plus the new wall terms, g the payoff: the exact discrete
  American step, instead of the projection max(M^{-1} f, g) (which is first order in dt at the
  free boundary). Explicit steps (th = 0, M = I) make the two identical.
- Projected SOR, red-black ordering (vectorized over one colour's nodes and over the strikes):
  v_i <- max(g_i, v_i + omega ((f_i - l v_{i-1} - u v_{i+1})/d - v_i)), warm-started from the
  projected linear solve (the projection's answer). Stop when max |update| <= psor_tol x
  max(S, max K) x min(omega, 1) (default psor_tol 1e-10) in every strike column; the factor
  min(omega, 1) keeps under-relaxed runs honest (an update is omega times the Gauss-Seidel
  correction). At most psor_max_iter sweeps per step (default 1000). The stopping quantity is
  an update, not the error: measured price error against psor_tol = 1e-15 on a 201 x 100 put
  grid, in units of psor_tol x max(S, max K): 0.3 with the automatic omega, at most 21 for
  omega in [0.05, 1.98] (per-step errors accumulate over the steps). omega (default) is
  Young's linear-system optimum 2/(1 + sqrt(1 - rho_J^2)),
  rho_J = 2 sqrt(l u) cos(pi/(n_int + 1))/d (red-black is a consistent ordering), separately for
  the CN and the Rannacher (implicit) steps; for cell Peclet > 1 (l u < 0) 2/(1 + sqrt(1 +
  rho_J^2)) < 1. M is an M-matrix for Peclet <= 1, so the LCP has a unique solution.
- Diagnostics (American, psor only): ``american_solver``, ``psor_status`` ("converged" or
  "not converged: ..."), ``psor_tol``, ``psor_max_iter``, ``psor_omega`` (and
  ``psor_omega_rannacher``), ``psor_iterations_max`` / ``psor_iterations_mean`` (sweeps per
  step), ``psor_residual`` (largest final update), ``psor_lcp_residual``
  (max |min(M v - f, v - g)|, zero exactly at the LCP solution) and ``psor_complementarity``
  (max |(M v - f)(v - g)|), maxima over steps and converged strikes, in price units. A strike
  that has not converged at some step is NaN with ``diagnostics["error"]`` naming it (never the
  last iterate). European style ignores the solver; the default (projection) output, including
  its diagnostics, is unchanged. The Greek re-solves (vega, rho) use the same solver.
- Measured (S = K = 100, T = 1, 401 nodes): put r 5%, q 0, sigma 30% on the automatic
  401 x 200 grid: PSOR 9.868090, projection 9.865319, CRR-4000/4001 9.870224 (errors -2.1e-3 /
  -4.9e-3); 11 sweeps per step on average, 15 at most. Time convergence at a fixed space grid
  (local orders over n_time 25 -> 400): put S = 85, r 6%, q 8%, sigma 20% (boundary starts at
  r K / q = 75 < K): PSOR 2.00 / 1.99 / 1.99 / 2.00, projection 1.52 / 1.36 / 1.22 / 1.13 (-> 1).
- Limitation: with uniform time steps and the boundary starting AT the strike (put r > q, call
  q > r) the free-boundary singularity at expiry (S* ~ K (1 - c sqrt(tau |ln tau|))) caps
  PSOR + CN + Rannacher at order ~1.3 in time (put S = K = 100, r 5%, sigma 30%: 1.38 / 1.31 /
  1.34 / 1.28; projection ~1.1); second order there needs non-uniform (e.g. tau = s^2) time
  steps (Reisinger & Whitley 2014), not offered. Cost: PSOR adds ~10-30 vectorized sweeps per
  step (more on coarse time grids: 32 on average at n_time = 25) of a few numpy operations
  each, so it is much slower than the projection: ~0.25 s vs ~0.01 s for that put on the
  automatic 401 x 200 grid (5x that with greeks=True). The exercise-boundary scan still reads
  the linear solve before the LCP, as for the projection.

Exercise-boundary [X] and long-maturity diagnostics (Phase 5 contract §7.4; decisions M8, M11)
- American single-option calls (all six numeric inputs 0-d) record, on the base solve only (the
  vega / rho re-solves never do; prices bit-identical), the same keys as ``dlab.models.binomial``:
  ``diagnostics["exercise_boundary_curve"] = {"t", "tau", "S_star", "node_spacing"}`` over the
  time slices i = 0 .. n_time-1 (t_i = i dt, tau_i = T - t_i: slice i is the solution at
  remaining time tau_i, so i = 0 is tau = T) and ``diagnostics["boundary_at_valuation"]`` from
  the earliest slice with a finite S* (FDM resolves tau = T: step 0, tau_gap 0). Exercised set of
  a slice: interior nodes with intrinsic > 0 and intrinsic > continuation + 64 eps max(K, S_node),
  the continuation being the slice BEFORE the American projection with the solver's constant
  offset c_n removed; S* = max S (put) / min S (call) over it, NaN if empty; node_spacing =
  S* dx. Inside the ME-26 gate (put r <= min(q, 0), call q <= min(r, 0)) nothing is scanned
  (boundary_note "no early exercise (ME-26 gate)"); limits, NaN inputs and NaN grid prices give
  None keys with a ``boundary_note``; American array calls get
  ``diagnostics["exercise_boundary_note"] = "single-option calls only"``.
- ``auto_grid_long_maturity`` (European and American, scalar and array): when n_space or n_time
  was auto-sized and T > 10 or sigma sqrt(T) > 2, ``diagnostics["warnings"]`` gains an entry
  starting "auto_grid_long_maturity" and ``diagnostics["auto_grid_long_maturity"] = True``. Domain
  first measured on the unmodified solver (S = K = 100, sigma in {.1, .2, .3, .5, .8}, (r, q) in
  {(5%, 0), (2%, 3%)}, European calls / puts vs the closed form and American puts vs the mean of
  CRR-4000/4001): worst error 4.09e-4 S inside the domain (architect: 4.2e-4 S); outside it from
  2.8e-4 S (T 12, sigma 10%) to 6.7e-2 S (sigma 80%, T 100), growing roughly linearly in T.
  Re-measured over a wider carry set (review R3-F2; S = K = 100, T in {.25, 1, 2.5, 5, 6.25, 10},
  sigma in {.1, .2, .3, .4, .5, .6, .632, .8} with sigma sqrt(T) <= 2, (r, q) in 13 pairs with
  r in [-1%, 15%], q in [0, 10%]; 1222 European cells vs the closed form, 752 American puts and
  calls vs the mean of CRR-2000/2001, worst cells re-checked at CRR-8000): the error inside the
  domain grows with T and with the carry |r| T, |q| T: worst 5.0e-4 S European (r -1%, T 10),
  5.8e-4 S at r = 0, q 3%, 7.2e-4 S at r 10% (American put, sigma 60%, T 10: 34.433715 vs
  34.5058), 8.1e-4 S for the American call at r 5%, q 10%, 1.0e-3 S at r 15%; beyond the measured
  carry it keeps growing (1.25e-3 S at r 25%, 1.4e-3 S at r 30%, T 10). The warning text quotes
  ``_AUTO_INSIDE_WORST`` = 1.1e-3 S for r, q in [-1%, 15%]; inside the domain there is no warning,
  so a run at higher rates is less accurate than that figure without being flagged (tightening the
  domain, e.g. with a bound on |r| T, needs lead sign-off: contract §7.4).
  Heterogeneous array calls (priced element by element, diagnostics merged per element): the flag
  is True when any element was flagged and ``auto_grid_long_maturity_elements`` holds the
  per-element mask (only when the elements differ); ``diagnostics["warnings"]`` keeps the merged
  per-element lists, so the flagged elements' own lists carry the text (review R3-F8).
  Explicit n_space and n_time never warn; the closed limits (no grid) never warn.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg.lapack import dgttrf, dgttrs
from scipy.special import ndtr

from .._util.arrays import all_scalar
from .._util.validate import central_bump, check_right, check_style
from ..core.result import PricingResult
from .binomial import (
    _GATE_NOTE,
    _GREEK_FIELDS,
    _SCAN_WINDOW,
    _TIE_MARGIN,
    _boundary_keys,
    _boundary_scope,
    _broadcast_price,
    _check_count,
    _degenerate,
    _fd1,
    _no_boundary,
    _no_early_exercise,
    _result,
    _spot_zero_limit,
    _validated_inputs,
    _zero_vol_american_value,
)

_TINY = 1e-12
_VOL_FLOOR = 1e-6   # sigma sqrt(T) at or below which the sigma -> 0 limit is returned
_PE_MAX = 3.0       # cell Peclet number above which implicit / CN return NaN
_SCHEMES = {"explicit": 0.0, "implicit": 1.0, "crank_nicolson": 0.5}
# default grid sizing (n_space=None / n_time=None), in units of w = sigma sqrt(T)
_N_SPACE_MIN = 401        # never fewer nodes than the Phase 1 default
_N_SPACE_MAX = 20001      # node cap of the automatic grid
_N_TIME_MIN = 200         # never fewer steps than the Phase 1 default
_N_TIME_MAX = 20000       # step cap of the automatic grid
_WORK_BUDGET = 40_000_000  # n_space * n_time * n_strikes cap of the automatic grid (0.5-3 s)
_CELL_BUDGET = _WORK_BUDGET // _N_TIME_MIN   # n_space * n_strikes cap (memory 1.6 MB/array)
_NODES_PER_W = 20         # automatic grid: dx <= w / 20 (ATM error ~3e-4 relative, measured)
_COURANT_MAX = 3.0        # drift Courant |nu| dt/dx above which near-forward strikes are NaN
_OFFSET = 1e-100          # constant carried through the solve, x max(S, K) (no subnormals)
_TIME_TOL = 1e-3          # theta != 1/2: time-error tolerance, relative to max(V, 1e-2 A)
_TIME_SIZE = 0.5          # the automatic n_time targets _TIME_SIZE x _TIME_TOL
# validated domain of the automatic grid (contract M11; ERRATA ME-02 Phase 5 clarification)
_AUTO_T_MAX = 10.0        # T above which an auto-sized grid is flagged
_AUTO_W_MAX = 2.0         # sigma sqrt(T) above which an auto-sized grid is flagged
# measured worst |error| / S of the automatic grid INSIDE that domain, over r, q in [-1%, 15%]
# (review R3-F2 re-measurement: 1.0e-3 S at r 15%, sigma 60%, T 10; it grows with T and the carry)
_AUTO_INSIDE_WORST = 1.1e-3
_LONG_MATURITY_KEY = "auto_grid_long_maturity"
_NAN_GRID_NOTE = "no boundary (grid price NaN: see diagnostics['error'])"
# American LCP solver (M04, catalog MS.C14): "projection" (default, Phase 1 behaviour) or "psor"
_AMERICAN_SOLVERS = ("projection", "psor")
_PSOR_TOL = 1e-10         # default stopping tolerance on max |update|, relative to max(S, max K)
_PSOR_MAX_ITER = 1000     # default PSOR sweep cap per time step


def _check_real(name: str, x, lo: float, hi: float) -> float:
    """A real scalar strictly inside (lo, hi) (bool, str, NaN, inf rejected) -> float."""
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer,
                                                             np.floating)):
        raise ValueError(f"{name} must be a real number, got {x!r}")
    v = float(x)
    if not (lo < v < hi):
        raise ValueError(f"{name} must lie in ({lo:g}, {hi:g}), got {x!r}")
    return v


def _psor_settings(tol, omega, max_iter, S, K) -> dict:
    """Per-solve PSOR settings (internal): ``tol`` relative to max(S, max K), ``omega`` None for
    the automatic relaxation factor (``_psor_omega``). ``_solve`` writes its statistics under
    ``"stats"``."""
    return {"tol": float(tol), "tol_abs": float(tol) * max(float(S), float(np.max(K))),
            "omega": omega, "max_iter": int(max_iter)}


def _psor_omega(lo, d, up, n_int) -> float:
    """SOR-optimal relaxation for the constant tridiagonal (lo, d, up) of size n_int (Young):
    the Jacobi spectral radius is rho = 2 sqrt(|lo up|) cos(pi/(n_int + 1)) / d; red-black is a
    consistent ordering, so omega* = 2/(1 + sqrt(1 - rho^2)) when lo up >= 0 (real Jacobi
    spectrum, cell Peclet <= 1) and 2/(1 + sqrt(1 + rho^2)) < 1 when lo up < 0 (imaginary
    spectrum, Peclet > 1). For the LCP this is the linear-system optimum: a good, not an
    optimal, choice."""
    rho = 2.0 * math.sqrt(abs(lo * up)) * math.cos(math.pi / (n_int + 1)) / d
    if lo * up >= 0.0:
        return 2.0 / (1.0 + math.sqrt(max(0.0, 1.0 - rho * rho)))
    return 2.0 / (1.0 + math.sqrt(1.0 + rho * rho))


def _psor_lcp(P, f, g, lo, d, up, omega, tol, max_iter):
    """Projected SOR (red-black ordering, vectorized over the nodes of one colour and over the
    strikes) for the LCP  lo v_{i-1} + d v_i + up v_{i+1} >= f_i,  v_i >= g_i, with equality in
    one of the two at every node, on the interior P[1:-1] of the padded array P (P[0] = P[-1] =
    0: the wall terms are already in f). P holds the warm start and is updated in place. Sweep:
    for each colour, v_i <- max(g_i, v_i + omega ((f_i - lo v_{i-1} - up v_{i+1})/d - v_i)).
    Stops when max |update| <= tol in every column. Returns (sweeps, max |last update| per
    column)."""
    n_int = P.shape[0] - 2
    sets = []
    for s in (1, 2):
        if s <= n_int:
            sets.append((P[s:n_int + 1:2], P[s - 1:n_int:2], P[s + 1:n_int + 2:2],
                         f[s - 1::2], g[s - 1::2]))
    delta = np.zeros(P.shape[1])
    for k in range(1, max_iter + 1):
        delta[:] = 0.0
        for cur, low, upp, fs, gs in sets:
            new = (fs - lo * low - up * upp) / d
            new -= cur
            new *= omega
            new += cur
            np.maximum(new, gs, out=new)
            np.maximum(delta, np.max(np.abs(new - cur), axis=0), out=delta)
            cur[...] = new
        if np.all(delta <= tol):
            return k, delta
    return max_iter, delta


def _long_maturity_warning(T, w, auto_space, auto_time) -> str | None:
    """Diagnostics-only warning when an auto-sized grid runs outside its validated domain
    (T <= 10 and sigma sqrt(T) <= 2, both inclusive), else None. Never changes the grid."""
    if not (auto_space or auto_time) or not (T > _AUTO_T_MAX or w > _AUTO_W_MAX):
        return None
    axes = " and ".join(a for a, f in (("n_space", auto_space), ("n_time", auto_time)) if f)
    return (f"{_LONG_MATURITY_KEY}: the automatic grid is validated for T <= {_AUTO_T_MAX:g} and "
            f"sigma sqrt(T) <= {_AUTO_W_MAX:g} (measured worst error {_AUTO_INSIDE_WORST:.1e} x S "
            "inside for r, q in [-1%, 15%], growing with T and the carry; up to 6.7e-2 x S "
            f"outside, C > S at T = 1000); here T = {T:.6g}, sigma sqrt(T) = {w:.4g} "
            f"with {axes} auto-sized. Prices are unchanged and may be inaccurate: pass explicit "
            "n_space/n_time (e.g. 1601 x 8000 gives the 100 y American put within 0.05%)")


def _long_maturity_scope(diag: dict) -> None:
    """Heterogeneous array calls price element by element and merge the per-element diagnostics
    (``binomial._merge_diagnostics``: one value when all agree, else the per-element list). The
    ``auto_grid_long_maturity`` flag is True whenever any element was flagged (contract M11:
    scalar and array; review R3-F8): a mixed merged list collapses to True and the per-element
    mask (list of bool, C order over the evaluated elements) is kept under
    ``auto_grid_long_maturity_elements`` (absent when every evaluated element agrees: then the
    merged value already is True). ``diagnostics["warnings"]`` keeps the merged per-element
    structure (the flagged elements' own lists carry the text)."""
    flags = diag.get(_LONG_MATURITY_KEY)
    if diag.get("elementwise") and isinstance(flags, list):
        diag[_LONG_MATURITY_KEY] = True
        diag[_LONG_MATURITY_KEY + "_elements"] = [v is True for v in flags]


def _is_limit(T, sigma) -> bool:
    """T -> 0 or sigma -> 0 regime handled by the closed limits (no grid)."""
    return T <= _TINY or sigma <= _TINY or sigma * math.sqrt(T) <= _VOL_FLOOR


def _perpetual_boundary(K, r, q, sigma, right):
    """Perpetual American exercise boundary S_inf = K g/(g - 1), or None when there is none.

    g solves 1/2 sigma^2 g^2 + (r - q - sigma^2/2) g - r = 0: the negative root for a put
    (needs r > 0), the root > 1 for a call (needs q > 0). Roots by the cancellation-free form.
    """
    if (right == "put" and not r > 0.0) or (right == "call" and not q > 0.0):
        return None
    a, b, c = 0.5 * sigma**2, r - q - 0.5 * sigma**2, -r
    disc = b * b - 4.0 * a * c
    if not disc >= 0.0:
        return None
    qq = -0.5 * (b + math.copysign(math.sqrt(disc), b if b != 0.0 else 1.0))
    roots = [qq / a, c / qq] if qq != 0.0 else []
    if right == "put":
        g = [x for x in roots if x < 0.0]
    else:
        g = [x for x in roots if x > 1.0]
    if not g:
        return None
    return K * g[0] / (g[0] - 1.0)


def _halfwidth(S, K, T, sigma, r, q, right, american):
    w = sigma * math.sqrt(T)
    half = max(5.0 * w, float(np.max(np.abs(np.log(K / S)))) + 3.0 * w)
    if american:
        kref = float(np.min(K)) if right == "put" else float(np.max(K))
        sb = _perpetual_boundary(kref, r, q, sigma, right)
        if sb is not None:
            need = (math.log(S / sb) if right == "put" else math.log(sb / S)) + w
            reach = abs(r - q - 0.5 * sigma**2) * T + 5.0 * w
            if need <= reach:  # the boundary can matter: put the wall inside the exercise region
                half = max(half, need)
    return half


def _n_space_monotone(half, nu, sigma) -> int:
    """Smallest odd n_space with dx = 2 half/(n_space - 1) <= sigma^2/|nu| (cell Peclet <= 1)."""
    n = math.ceil(2.0 * half * abs(nu) / sigma**2) + 1
    return n + 1 - n % 2


def _odd(n: int) -> int:
    return n + 1 - n % 2


def _dx_target(w, nu, T) -> float:
    """Automatic-grid spacing target: dx <= w / (20 sqrt(max(1, rho))), w = sigma sqrt(T),
    rho = |nu| T / w the drift over the life in units of w. Measured (CN + Rannacher, drift
    Courant <= 1, strikes within +-w of the forward, 7 markets with rho in [0.1, 50]): the
    largest error is about 0.05 max(1, rho) (dx/w)^2 S w, so the target keeps it near
    1.2e-4 S w (~3e-4 of the at-the-forward price 0.4 S w) whatever the drift."""
    return w / (_NODES_PER_W * math.sqrt(max(1.0, abs(nu) * T / w)))


def _auto_n_space(half, w, nu, sigma, T, n_strikes) -> tuple[int, bool]:
    """Default grid (n_space=None): the smallest odd n_space >= 401 with dx <= ``_dx_target``
    and cell Peclet |nu| dx/sigma^2 <= 1, capped at 20001 nodes and n_space * n_strikes <= 2e5.
    Under the work budget the spacing target yields first to the drift Courant condition of
    ``_auto_n_time`` (n_space <= sqrt(budget 2 half/(|nu| T n_strikes)), so that n_space x n_time
    fits), but never below what cell Peclet <= 1 needs. Returns (n_space, capped)."""
    m = max(int(n_strikes), 1)
    n_pe = _n_space_monotone(half, nu, sigma)
    need = max(_N_SPACE_MIN, math.ceil(2.0 * half / _dx_target(w, nu, T)) + 1, n_pe)
    cap = max(_N_SPACE_MIN, min(_N_SPACE_MAX, _CELL_BUDGET // m))
    if nu != 0.0:
        n_bal = math.isqrt(int(0.98 * _WORK_BUDGET * 2.0 * half / (abs(nu) * T * m)))
        cap = min(cap, max(_N_SPACE_MIN, n_bal, min(n_pe, cap)))
    return _odd(min(need, cap)), need > cap


def _auto_n_time(T, dx, nu, n_space, n_strikes, explicit_k=None, drift=True,
                 acc_need=0) -> tuple[int, bool]:
    """Default n_time (n_time=None): the smallest count >= 200 with drift Courant number
    |nu| dt/dx <= 1 when ``drift`` (some strike near the forward, ``_courant_near``; farther
    strikes are insensitive to it), for the explicit scheme dt (sigma^2/dx^2 + r) <= 1 for
    the largest sigma / r of the price and Greek legs (``explicit_k``), and for theta != 1/2
    the first-order time-error target ``acc_need`` (``_time_error``); capped at 20000 steps
    and at n_space * n_time * n_strikes <= 4e7. Returns (n_time, capped)."""
    need = max(_N_TIME_MIN, math.ceil(abs(nu) * T / dx) if drift else 0, int(acc_need))
    if explicit_k is not None:
        need = max(need, math.ceil(T * explicit_k / (1.0 + 1e-12)))
    cap = max(_N_TIME_MIN,
              min(_N_TIME_MAX, _WORK_BUDGET // (int(n_space) * max(int(n_strikes), 1))))
    return min(need, cap), need > cap


def _bsm_value(S, K, tau, r, q, sigma, right):
    """Closed-form European BSM value, vectorized over K and tau (used only to estimate the
    theta-scheme time error; the solver never uses it as a price)."""
    v = sigma * np.sqrt(tau)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * tau) / v
    d2 = d1 - v
    fs, fk = S * np.exp(-q * tau), K * np.exp(-r * tau)
    if right == "call":
        return fs * ndtr(d1) - fk * ndtr(d2)
    return fk * ndtr(-d2) - fs * ndtr(-d1)


def _time_error(S, K, T, r, q, sigma, right, theta_s):
    """First-order time error of the theta-scheme (theta_s != 1/2), per strike.

    For constant coefficients the scheme's one-step operator (1 - th dt L)^{-1}(1 + (1-th) dt L)
    differs from e^{dt L} by (th - 1/2) dt^2 L^2 + O(dt^3); the semigroup commutes with L, so the
    n_time = T/dt local errors add up to (th - 1/2) dt T L^2 V(T) = (th - 1/2) dt T V_tautau
    (V_tautau = d2V/dtau2 at fixed S, K). At a strike near the forward at low volatility
    V_tautau ~ (nu/sigma)^2 V / T^2 (the numerical diffusion nu^2 dt): implicit overprices,
    explicit underprices (review E1: +7.5% / -1.2% at sigma = 0.5%, measured, matching this
    estimate to ~5%). V_tautau is taken from the European BSM value (for American strikes a
    proxy; the projection adds its own first-order error, not targeted) by a central
    difference in tau with step 0.02 T / max(1, rho, |ln(F/K)|/w) (the tau-scale of V).
    Returns (coef, tol): the error is ~coef / n_time and the tolerance is
    _TIME_TOL max(V, 1e-2 A), A = 0.4 S e^{-qT} sigma sqrt(T) the at-the-forward price scale
    (prices far below 1e-2 A are judged absolutely)."""
    w = sigma * math.sqrt(T)
    nu = r - q - 0.5 * sigma**2
    scale = np.maximum(max(1.0, abs(nu) * T / w), np.abs(np.log(S / K) + nu * T) / w)
    h = 0.02 * T / scale
    v0 = _bsm_value(S, K, T, r, q, sigma, right)
    vpp = (_bsm_value(S, K, T + h, r, q, sigma, right) - 2.0 * v0
           + _bsm_value(S, K, T - h, r, q, sigma, right)) / h**2
    coef = abs(theta_s - 0.5) * T * T * np.abs(vpp)
    tol = _TIME_TOL * np.maximum(v0, 1e-2 * 0.4 * S * math.exp(-q * T) * w)
    return coef, tol


def _time_warning(coef, tol, n_time, bad, scheme, auto, capped) -> str | None:
    """Warning text when the theta-scheme time error estimate exceeds its tolerance at some
    strike that is not already NaN, else None."""
    ratio = np.where(bad, 0.0, coef / (n_time * tol))
    if not np.any(ratio > 1.0):
        return None
    n_need = int(math.ceil(float(np.max(np.where(bad, 0.0, coef / (_TIME_SIZE * tol))))))
    msg = (f"time grid under-resolves the {scheme} scheme's first-order time error "
           f"({int(np.sum(ratio > 1.0))} strike(s)): estimated (theta - 1/2) dt T d2V/dtau2 up "
           f"to {float(np.max(ratio)) * _TIME_TOL:.2g} relative to max(V, 1e-2 x the "
           f"at-the-forward price) (numerical diffusion nu^2 dt near the forward at low "
           f"volatility). Use n_time >= {n_need}, or scheme='crank_nicolson' (second order)")
    if auto and capped:
        msg += (f"; the automatic grid stops at the cap ({_N_TIME_MAX} steps, n_space x n_time x "
                f"strikes <= {_WORK_BUDGET:.0e})")
    return msg


def _near_forward(S, K, nu, T, width):
    return np.abs(np.log(S / K) + nu * T) < width


def _resolution_warning(S, K, T, nu, w, half, dx, bad, auto, capped) -> str | None:
    """Warning text when the grid under-resolves w = sigma sqrt(T) near the forward, else None.

    Measured (CN + Rannacher): the near-the-money error is about 0.13 (dx/w)^2 relative to the
    ATM price when the drift is weak (3e-4 at dx = w/20, the automatic target, 1.4e-3 at w/10,
    6% at 0.68 w) and grows like sqrt(rho), rho = |nu| T / w, when it is not (``_dx_target``).
    A warning is attached when dx exceeds twice the automatic target and some finite strike
    lies within 3 w + 3 dx of the forward (farther strikes are insensitive to the kink
    smoothing). Strikes with dx > w within 3 dx of the forward are already NaN (accuracy gate).
    """
    target = _dx_target(w, nu, T)
    if not dx > 2.0 * target * (1.0 + 1e-9):
        return None
    near = _near_forward(S, K, nu, T, 3.0 * w + 3.0 * dx) & ~bad
    if not near.any():
        return None
    n_need = _odd(math.ceil(2.0 * half / target) + 1)
    msg = (f"grid under-resolves sigma sqrt(T) = {w:.3g} near the forward ({int(near.sum())} "
           f"strike(s)): dx = {dx:.3g} = sigma sqrt(T)/{w / dx:.3g}, above twice the target "
           f"{target:.3g} (sigma sqrt(T)/{w / target:.3g}); near-the-money error up to about "
           f"{0.13 * (dx / target) ** 2 / _NODES_PER_W ** 2:.2g} of the ATM price. Use "
           f"n_space >= {n_need}")
    if auto and capped:
        msg += (f"; the automatic grid stops at the cap ({_N_SPACE_MAX} nodes, n_space x strikes "
                f"<= {_CELL_BUDGET:.0e}): pass n_space explicitly, or price these strikes "
                "without the far strikes that widen the shared grid")
    return msg


def _negative_weight(nu) -> str:
    return "p_d" if nu > 0.0 else "p_u"


def _explicit_guard(T, sigma, r, q, half, n_time, n_space, leg="price"):
    """Raise unless all explicit weights are >= 0 (ERRATA MS-06, MS-30)."""
    dx = 2.0 * half / (n_space - 1)
    nu = r - q - 0.5 * sigma**2
    k = sigma**2 / dx**2 + r
    c = (T / n_time) * k
    pe = abs(nu) * dx / sigma**2
    tag = "" if leg == "price" else f" on the {leg} (sigma={sigma:.6g}, r={r:.6g})"
    if pe > 1.0 + 1e-12:
        ns = _n_space_monotone(half, nu, sigma)
        dxm = 2.0 * half / (ns - 1)
        nt = max(1, math.ceil(T * (sigma**2 / dxm**2 + r) / (1.0 + 1e-12)))
        raise ValueError(
            f"explicit scheme not monotone{tag}: cell Peclet |nu| dx/sigma^2 = {pe:.4g} > 1 makes "
            f"the weight {_negative_weight(nu)} negative (ERRATA MS-06, MS-30: explicit needs "
            f"p_u, p_m, p_d >= 0); use n_space >= {ns} and n_time >= {nt} (at that n_space), "
            "or scheme='crank_nicolson'"
        )
    if c > 1.0 + 1e-12:
        n_min = max(1, math.ceil(T * k / (1.0 + 1e-12)))
        raise ValueError(
            f"explicit scheme unstable{tag}: dt*(sigma^2/dx^2 + r) = {c:.4g} > 1 (centre weight "
            f"p_m < 0; positivity / von Neumann bound, ERRATA MS-06); use n_time >= {n_min} for "
            f"n_space={n_space}, or scheme='crank_nicolson'"
        )


def _solve(S, K, T, r, sigma, q, right, american, n_space, n_time, theta_s, rannacher, half,
           boundary_out=None, psor=None):
    """March the theta-scheme from tau = 0 to tau = T. Returns the final grid (n_space, m), the
    centre-node values at tau = T - 2dt, T - dt, T (as far as they exist) and dx.

    ``boundary_out`` (internal, American single strike only; never a public argument): an array
    of ``n_time`` NaNs; step m (the slice at remaining time (m + 1) dt, calendar index
    i = n_time - 1 - m) records S*_i over the interior nodes from the continuation values BEFORE
    the projection, offset removed (the rule of ``binomial._rollback``: intrinsic > 0 and
    intrinsic > continuation + 64 eps max(K, S_node); put: the largest such S, call: the
    smallest). The scan only reads the grid, so prices are bit-identical.

    Subnormal-free arithmetic (fix round E2): the grid carries U = V + c_n, c_n a constant
    vector, c_0 = 1e-100 max(S, K). A constant is an exact solution of the discrete scheme
    (a + b + c = -r on every interior row), c_{n+1} = c_n (1 - (1 - th) r dt) / (1 + th r dt)
    for the step's weight th, with the walls (and the American obstacle) shifted by c_{n+1};
    by linearity V = U - c_n exactly up to rounding (~1e-116 max(S, K)). Without it the
    Gaussian tails of low-volatility solutions underflowed into subnormal numbers inside the
    LAPACK back-substitution, which ran 4-5x slower (measured 4500 subnormal entries per step
    at sigma = 1e-3; Phase 2 draft flushed |V| < 1e-200 after each step, which does not reach
    the substitution's intermediates). Outputs below 64 eps c_n in magnitude are set to 0.

    ``psor`` (internal; American only; ``_psor_settings``): solve each step's LCP by projected
    SOR (``_psor_lcp``) warm-started from the projected linear solve, instead of projecting.
    The LCP is solved for U (the shifted grid): the constant offset is an exact solution of the
    linear scheme and shifts the obstacle by the same c_n, so the shifted LCP is equivalent.
    The exercise-boundary scan still reads the linear solve before the LCP (unchanged rule).
    Statistics land in ``psor["stats"]`` (sweeps per step; per strike the max final update,
    the natural residual max |min(M U - f, U - g)|, max |(M U - f)(U - g)| and a mask of
    strikes that did not converge at some step)."""
    x0 = math.log(S)
    x = np.linspace(x0 - half, x0 + half, n_space)
    dx = x[1] - x[0]
    Sx = np.exp(x)
    dt = T / n_time
    nu = r - q - 0.5 * sigma**2
    i0 = n_space // 2  # ln S sits exactly here

    sign = 1.0 if right == "call" else -1.0
    payoff = np.maximum(sign * (Sx[:, None] - K[None, :]), 0.0)  # (n_space, m)
    off = _OFFSET * max(S, float(np.max(K)))     # c_n: exact constant solution carried along
    V = payoff + off

    a = 0.5 * sigma**2 / dx**2 - nu / (2 * dx)  # sub-diagonal
    b = -(sigma**2) / dx**2 - r                 # diagonal
    c = 0.5 * sigma**2 / dx**2 + nu / (2 * dx)  # super-diagonal
    n_int = n_space - 2

    # walls: sigma -> 0 value at the wall nodes at each slice's REMAINING time tau (MS-22),
    # rows m = 0..n_time-1 hold tau = (m + 1) dt; each (n_time, n_strikes)
    taus = (np.arange(n_time) + 1.0)[:, None] * dt
    if american:
        wall_lo = _zero_vol_american_value(Sx[0], K[None, :], taus, r, q, right)
        wall_hi = _zero_vol_american_value(Sx[-1], K[None, :], taus, r, q, right)
    else:
        dq, dr = np.exp(-q * taus), np.exp(-r * taus)
        wall_lo = np.maximum(sign * (Sx[0] * dq - K[None, :] * dr), 0.0)
        wall_hi = np.maximum(sign * (Sx[-1] * dq - K[None, :] * dr), 0.0)

    def factor(th):
        """LU of the constant tridiagonal (I - th dt A) once per theta (LAPACK dgttrf, partial
        pivoting); every time step is then a dgttrs back-substitution."""
        dl = np.full(n_int - 1, -th * dt * a)
        d = np.full(n_int, 1.0 - th * dt * b)
        du = np.full(n_int - 1, -th * dt * c)
        lu = dgttrf(dl, d, du)
        if lu[-1] != 0:  # exactly singular system (not expected); never silent
            raise ArithmeticError(f"FDM tridiagonal factorization failed (info={lu[-1]})")
        return lu[:-1]

    lhs = {th: factor(th) for th in {theta_s, 1.0} if th > 0.0}
    n_rann = 2 if (rannacher and theta_s == 0.5) else 0
    use_psor = american and psor is not None
    if use_psor:
        n_k = K.size
        coef = {}
        for th in {theta_s, 1.0}:
            lo_c, d_c, up_c = -th * dt * a, 1.0 - th * dt * b, -th * dt * c
            om = psor["omega"]
            if om is None:
                om = _psor_omega(lo_c, d_c, up_c, n_int)
            # stop on max |update| <= tol_abs min(omega, 1): under-relaxed updates are omega
            # times the Gauss-Seidel correction (review: omega = 0.05 stopped ~300 tol_abs away)
            coef[th] = (lo_c, d_c, up_c, om, psor["tol_abs"] * min(om, 1.0))
        P = np.zeros((n_space, n_k))
        fbuf = np.empty((n_int, n_k))
        gbuf = np.empty((n_int, n_k))
        sweeps = np.zeros(n_time, dtype=np.int64)
        p_delta = np.zeros(n_k)
        p_nat = np.zeros(n_k)
        p_comp = np.zeros(n_k)
        p_fail = np.zeros(n_k, dtype=bool)
    centre = []
    V = np.asfortranarray(V)          # columns (strikes) contiguous for LAPACK, no copies
    buf = np.empty((n_int, V.shape[1]), order="F")   # right-hand side (overwritten by dgttrs)
    tmp = np.empty_like(buf)
    scan = american and boundary_out is not None
    if scan:
        # the exercise rule of binomial._rollback, with fixed slices and buffers (the grid does not
        # move): interior nodes only (the walls carry boundary data, not continuation values),
        # in the money only (intrinsic > 0: S < K for a put, a prefix of the ascending grid, where
        # max(K, S) = K; S > K for a call, a suffix, where max(K, S) = S). The grid always holds
        # K at least 3 sigma sqrt(T) inside its walls (``_halfwidth``), so the exercised set is
        # bracketed by out-of-the-money nodes on its continuation side (no censored reading, the
        # lattice issue of review R3-F1). The margin is folded into the intrinsic once:
        # intrinsic - 64 eps max(K, S) > continuation (the same inequality; review R3-F3).
        K0 = float(K[0])
        S_int = Sx[1:-1]
        if right == "put":
            ia, ib = 0, int(np.searchsorted(S_int, K0, side="left"))
            marg = _TIE_MARGIN * K0
        else:
            ia, ib = int(np.searchsorted(S_int, K0, side="right")), S_int.size
            marg = _TIE_MARGIN * S_int[ia:ib]
        S_itm, n_itm = S_int[ia:ib], ib - ia
        ex_m = payoff[1 + ia:1 + ib, 0] - marg     # intrinsic minus the tie margin
        V_itm = V[1 + ia:1 + ib, 0]                # a view: V is updated in place every step
        cbuf, hbuf = np.empty(n_itm), np.empty(n_itm, dtype=bool)
        scan = n_itm > 0
        put = right == "put"
        kp = -1             # S* index (within the in-the-money slice) of the previous step, or -1
    for m in range(n_time):
        th = 1.0 if m < n_rann else theta_s
        off = off * (1.0 - (1.0 - th) * r * dt) / (1.0 + th * r * dt)
        lo, hi = wall_lo[m] + off, wall_hi[m] + off  # remaining time (m + 1) dt, shifted
        Vi = V[1:-1]
        rhs = buf   # preallocated; the same operations in the same order as
        if th < 1.0:  # (1 - th) dt (a V[:-2] + b Vi + c V[2:]) + Vi, without temporaries
            np.multiply(V[:-2], a, out=rhs)
            np.multiply(Vi, b, out=tmp)
            rhs += tmp
            np.multiply(V[2:], c, out=tmp)
            rhs += tmp
            rhs *= (1.0 - th) * dt
            rhs += Vi
        else:
            np.copyto(rhs, Vi)
        if th > 0.0:
            # implicit side: the new wall values are known; move them to the right-hand side
            rhs[0] += th * dt * a * lo
            rhs[-1] += th * dt * c * hi
            if use_psor:
                np.copyto(fbuf, rhs)   # the LCP right-hand side f (dgttrs overwrites rhs)
            Vn, info = dgttrs(*lhs[th], rhs, overwrite_b=1)
            if info != 0:
                raise ArithmeticError(f"FDM tridiagonal solve failed (info={info})")
        else:
            Vn = rhs
            if use_psor:
                np.copyto(fbuf, rhs)
        V[0], V[1:-1], V[-1] = lo, Vn, hi
        if scan:  # intrinsic - 64 eps max(K, S) > continuation - c_n, before the projection
            # windowed (review R3-F3): put, from k_prev - 3 up to the in-the-money end, falling
            # back to the nodes below only when that holds no exercised node (exact max); call,
            # from the in-the-money start up to k_prev + 3, then the nodes above (exact min)
            k = -1
            if put:
                ja = kp - _SCAN_WINDOW if kp > _SCAN_WINDOW else 0
                cw, hw = cbuf[ja:], hbuf[ja:]
                np.subtract(V_itm[ja:], off, out=cw)
                np.greater(ex_m[ja:], cw, out=hw)
                jj = n_itm - 1 - int(hw[::-1].argmax())
                if hbuf[jj]:
                    k = jj
                elif ja:
                    cw, hw = cbuf[:ja], hbuf[:ja]
                    np.subtract(V_itm[:ja], off, out=cw)
                    np.greater(ex_m[:ja], cw, out=hw)
                    jj = ja - 1 - int(hw[::-1].argmax())
                    if hbuf[jj]:
                        k = jj
            else:
                jb = kp + _SCAN_WINDOW + 1 if 0 <= kp < n_itm - _SCAN_WINDOW - 1 else n_itm
                cw, hw = cbuf[:jb], hbuf[:jb]
                np.subtract(V_itm[:jb], off, out=cw)
                np.greater(ex_m[:jb], cw, out=hw)
                jj = int(hw.argmax())
                if hbuf[jj]:
                    k = jj
                elif jb < n_itm:
                    cw, hw = cbuf[jb:], hbuf[jb:]
                    np.subtract(V_itm[jb:], off, out=cw)
                    np.greater(ex_m[jb:], cw, out=hw)
                    jj = jb + int(hw.argmax())
                    if hbuf[jj]:
                        k = jj
            if k >= 0:    # put: largest exercised S; call: smallest
                boundary_out[n_time - 1 - m] = S_itm[k]
            kp = k
        if use_psor:  # this step's LCP by projected SOR; warm start = projected linear solve
            lo_c, d_c, up_c, om, tol_m = coef[th]
            np.add(payoff[1:-1], off, out=gbuf)
            np.maximum(V[1:-1], gbuf, out=P[1:-1])
            k, dlt = _psor_lcp(P, fbuf, gbuf, lo_c, d_c, up_c, om, tol_m, psor["max_iter"])
            sweeps[m] = k
            p_fail |= ~(dlt <= tol_m)
            np.maximum(p_delta, dlt, out=p_delta)
            U = P[1:-1]
            wres = d_c * U + lo_c * P[:-2] + up_c * P[2:] - fbuf   # M U - f
            slack = U - gbuf
            np.maximum(p_nat, np.max(np.abs(np.minimum(wres, slack)), axis=0), out=p_nat)
            np.maximum(p_comp, np.max(np.abs(wres * slack), axis=0), out=p_comp)
            V[1:-1] = U
        if american:
            np.maximum(V, payoff + off, out=V)
        if m >= n_time - 3:
            centre.append(_unshift(V[i0], off))
    if use_psor:
        psor["stats"] = {"sweeps": sweeps, "delta": p_delta, "natural": p_nat,
                         "complementarity": p_comp, "failed": p_fail,
                         "omega": coef[theta_s][3],
                         "omega_rannacher": coef[1.0][3] if n_rann else None}
    return _unshift(V, off), centre, dx


def _unshift(U, off):
    """V = U - c_n, with |V| <= 64 eps c_n (offset rounding, ~1e-114 max(S, K)) set to 0."""
    V = U - off
    V[np.abs(V) <= 64.0 * np.finfo(float).eps * abs(off)] = 0.0
    return V


def _chain(S, K, T, r, sigma, q, right, american, n_space, n_time, scheme, rannacher, greeks,
           half=None, boundary=False, psor=None):
    """Scalar market, 1-D vector of non-NaN strikes -> (price (m,), greeks dict | None, diag).
    ``half`` freezes the grid (used by the vega/rho re-solves, which also get the resolved
    ``n_space``). ``n_space=None`` sizes the grid automatically (``_auto_n_space``).
    ``boundary`` (internal; ``price`` sets it for single-option American calls, the re-solves
    never do): record the exercise-boundary diagnostics of the base solve (contract §7.4).
    ``psor`` (American only): (tol, omega, max_iter) of the PSOR LCP solver (M04), None for the
    projection."""
    diag = {"model": "finite_difference", "scheme": scheme, "n_space": n_space, "n_time": n_time}
    psor = psor if american else None
    if psor is not None:
        diag["american_solver"] = "psor"
        diag["psor_status"] = "no grid solve (closed limit, or NaN before the solve)"
    boundary = boundary and american and K.size == 1
    if boundary and _no_early_exercise(right, r, q):  # ME-26 gate first: no scan
        _no_boundary(diag, _GATE_NOTE)
        boundary = False
    if S == 0.0:
        px, g = _spot_zero_limit(K, T, r, q, right, american)
        diag["note"] = "S = 0 limit"
        if boundary:
            _no_boundary(diag, "no grid solve (S = 0 limit)")
        return px, (g if greeks else None), diag
    if _is_limit(T, sigma):
        px, g, note, dwarns = _degenerate(S, K, T, r, sigma, q, right, american, greeks)
        if T > _TINY and sigma > _TINY:
            note += (f" (sigma sqrt(T) = {sigma * math.sqrt(T):.3g} <= {_VOL_FLOOR:g}: "
                     "sigma -> 0 threshold of the FDM)")
        diag["note"] = note
        if dwarns:
            diag["warnings"] = dwarns
        if boundary:
            _no_boundary(diag, "no grid solve (T = 0 / sigma -> 0 limit)")
        return px, g, diag

    if half is None:
        half = _halfwidth(S, K, T, sigma, r, q, right, american)
    w = sigma * math.sqrt(T)
    nu = r - q - 0.5 * sigma**2
    auto = n_space is None
    capped = False
    if auto:
        n_space, capped = _auto_n_space(half, w, nu, sigma, T, K.size)
        diag["n_space"] = n_space
    diag["n_space_auto"] = auto
    dx = 2.0 * half / (n_space - 1)
    pe = abs(nu) * dx / sigma**2
    s_up, s_dn, _ = central_bump(sigma, max(1e-4, 1e-3 * sigma), lower=0.0)
    r_up, r_dn, _ = central_bump(r, 1e-4)
    theta_s = _SCHEMES[scheme]
    t_coef = t_tol = None
    if theta_s != 0.5:  # first-order time error of implicit / explicit (fix round E1)
        t_coef, t_tol = _time_error(S, K, T, r, q, sigma, right, theta_s)
    t_auto = n_time is None
    t_capped = False
    if t_auto:
        k_exp = None
        if scheme == "explicit":  # positivity of p_m on every leg solved on this grid
            # sized for the Greek legs even when greeks=False, so the default grid (and hence
            # the price) does not depend on the opt-in greeks flag
            k_exp = s_up**2 / dx**2 + r_up
        drift = bool(_courant_near(S, K, T, nu, w, dx, T / _N_TIME_MIN).any())
        acc = 0
        if t_coef is not None:
            # sized at the at-the-forward strike only, so n_time (and every price) does not
            # depend on the other strikes of the chain; other strikes are warned if needed
            c_f, tol_f = _time_error(S, np.array([S * math.exp((r - q) * T)]), T, r, q, sigma,
                                     right, theta_s)
            acc = math.ceil(float(c_f[0] / (_TIME_SIZE * tol_f[0])))
        n_time, t_capped = _auto_n_time(T, dx, nu, n_space, K.size, k_exp, drift, acc)
        diag["n_time"] = n_time
    diag["n_time_auto"] = t_auto
    dt = T / n_time
    courant = abs(nu) * dt / dx
    diag.update(domain_halfwidth=float(half), dx=float(dx), dt=dt, peclet=float(pe),
                courant=float(courant))
    # validated domain of the automatic grid (M11): diagnostics only, the grid is unchanged
    lm_msg = _long_maturity_warning(T, w, auto, t_auto)
    lm_warns = [lm_msg] if lm_msg else []
    if lm_msg:
        diag[_LONG_MATURITY_KEY] = True
    if scheme == "explicit":  # every leg that will be solved on this grid must be monotone
        legs = [("price", sigma, r)]
        if greeks:
            legs += [("sigma-up vega leg", s_up, r), ("sigma-down vega leg", s_dn, r),
                     ("r-up rho leg", sigma, r_up), ("r-down rho leg", sigma, r_dn)]
        for leg_name, sg, rr in legs:
            if not _is_limit(T, sg):
                _explicit_guard(T, sg, rr, q, half, n_time, n_space, leg_name)
    elif pe > _PE_MAX:
        diag["error"] = (
            f"cell Peclet |nu| dx/sigma^2 = {pe:.4g} > {_PE_MAX:g}: the drift is too strong for "
            f"the central scheme on this grid (dx = {dx:.3g} vs sigma^2/|nu| = "
            f"{sigma**2 / abs(nu):.3g}); returning NaN. Use n_space >= "
            f"{_n_space_monotone(half, nu, sigma)} (cell Peclet <= 1)"
            + (", or black_scholes" if not american else "")
            + (f"; the automatic grid stops at {n_space} nodes (cap {_N_SPACE_MAX}, "
               f"n_space x strikes <= {_CELL_BUDGET:.0e})" if auto else "")
        )
        if lm_warns:
            diag["warnings"] = list(lm_warns)
        if boundary:
            _no_boundary(diag, _NAN_GRID_NOTE)
        nan = np.full(K.size, np.nan)
        return nan, ({f: nan.copy() for f in _GREEK_FIELDS} if greeks else None), diag
    if pe > 1.0:
        diag["monotonicity_warning"] = (
            f"cell Peclet |nu| dx/sigma^2 = {pe:.4g} > 1 (dx={dx:.4g} > sigma^2/|nu|="
            f"{sigma**2 / abs(nu):.4g}): the central-difference weight {_negative_weight(nu)} is "
            "negative, the scheme is not monotone and may oscillate (ERRATA MS-06, MS-30); "
            f"n_space >= {_n_space_monotone(half, nu, sigma)} makes it monotone"
        )

    # accuracy gates that do not need the solution run first (fix round E2): a chain whose
    # every strike fails them is not solved at all (nor are its Greek legs)
    bad, errors = _pre_gate(S, K, T, nu, w, half, dx, dt, n_space)
    if bad.all():
        diag["error"] = "; ".join(errors)
        if lm_warns:
            diag["warnings"] = list(lm_warns)
        if boundary:
            _no_boundary(diag, _NAN_GRID_NOTE)
        nan = np.full(K.size, np.nan)
        return nan, ({f: nan.copy() for f in _GREEK_FIELDS} if greeks else None), diag
    s_star = np.full(n_time, np.nan) if boundary else None
    ps = None if psor is None else _psor_settings(*psor, S, K)
    V, centre, dx = _solve(S, K, T, r, sigma, q, right, american, n_space, n_time, theta_s,
                           rannacher, half, boundary_out=s_star, psor=ps)
    i0 = n_space // 2
    px = V[i0].copy()
    if pe > 1.0:
        out, msg = _bounds_gate(S, K, T, r, q, sigma, right, american, px, half, nu, pe, bad)
        if out.any():
            bad = bad | out
            errors.append(msg)
    if ps is not None:  # a strike whose LCP did not converge is NaN, never the last iterate
        _psor_diagnostics(diag, ps, K, errors)
        bad = bad | ps["stats"]["failed"]
    if bad.any():
        px[bad] = np.nan
        diag["error"] = "; ".join(errors)
    if boundary:
        if np.isnan(px[0]):
            _no_boundary(diag, _NAN_GRID_NOTE)
        else:  # slice i = remaining time T - i dt; node spacing S* dx (first order)
            _boundary_keys(diag, S, T, np.arange(n_time) * dt, s_star, s_star * diag["dx"])
    warns: list = []
    res_msg = _resolution_warning(S, K, T, nu, w, half, dx, bad, auto, capped)
    if res_msg:
        warns.append(res_msg)
    c_msg = _courant_warning(S, K, T, nu, w, dx, dt, bad, n_space, t_auto, t_capped)
    if c_msg:
        warns.append(c_msg)
    if t_coef is not None:
        t_msg = _time_warning(t_coef, t_tol, n_time, bad, scheme, t_auto, t_capped)
        if t_msg:
            warns.append(t_msg)
    warns.extend(lm_warns)
    if warns:
        diag["warnings"] = warns
    if not greeks:
        return px, None, diag
    if bad.all():  # every strike NaN after the solve: no Greek legs (fix round E2)
        nan = np.full(K.size, np.nan)
        return px, {f: nan.copy() for f in _GREEK_FIELDS}, diag

    dVdx = (V[i0 + 1] - V[i0 - 1]) / (2 * dx)
    d2Vdx2 = (V[i0 + 1] - 2 * V[i0] + V[i0 - 1]) / dx**2
    v2, v1, v0 = centre  # tau = T - 2dt, T - dt, T
    theta = -(3.0 * v0 - 4.0 * v1 + v2) / (2.0 * dt)  # dV/dt = -dV/dtau, second order

    def leg(**kw):
        a = dict(S=S, K=K, T=T, r=r, sigma=sigma, q=q, right=right, american=american,
                 n_space=n_space, n_time=n_time, scheme=scheme, rannacher=rannacher, greeks=False,
                 half=half, psor=psor)
        a.update(kw)
        return _chain(**a)[0]

    g = dict(
        delta=dVdx / S,
        gamma=(d2Vdx2 - dVdx) / S**2,
        theta=theta,
        vega=_fd1("vega", px, leg(sigma=s_up), leg(sigma=s_dn), sigma, s_up, s_dn, warns),
        rho=_fd1("rho", px, leg(r=r_up), leg(r=r_dn), r, r_up, r_dn, warns),
    )
    if bad.any():
        g = {f: np.where(bad, np.nan, v) for f, v in g.items()}
    if warns:
        diag["warnings"] = warns
    return px, g, diag


def _psor_diagnostics(diag, ps, K, errors) -> None:
    """PSOR keys of ``diagnostics`` (M04): sweeps per step (max and mean over the steps), the
    largest final update (``psor_residual``, the stopping quantity), the natural LCP residual
    max |min(M v - f, v - g)| (``psor_lcp_residual``) and max |(M v - f)(v - g)|
    (``psor_complementarity``) over steps and the converged strikes, in price units, the
    relaxation factor(s) and the status. Strikes whose LCP did not converge at some step within
    ``psor_max_iter`` sweeps are named in an error (the caller sets them to NaN)."""
    st = ps["stats"]
    failed = st["failed"]
    ok = ~failed
    sw = st["sweeps"]
    diag.update(psor_tol=ps["tol"], psor_max_iter=ps["max_iter"], psor_omega=float(st["omega"]),
                psor_iterations_max=int(sw.max()), psor_iterations_mean=float(sw.mean()))
    if st["omega_rannacher"] is not None:
        diag["psor_omega_rannacher"] = float(st["omega_rannacher"])
    pick = ok if ok.any() else np.ones_like(ok)
    diag.update(psor_residual=float(st["delta"][pick].max()),
                psor_lcp_residual=float(st["natural"][pick].max()),
                psor_complementarity=float(st["complementarity"][pick].max()))
    if ok.all():
        diag["psor_status"] = "converged"
        return
    ks = ", ".join(f"{k:g}" for k in K[failed])
    diag["psor_status"] = (f"not converged: {int(failed.sum())} of {K.size} strike(s) "
                           f"(K = {ks})")
    errors.append(f"psor: the LCP did not converge to tol_abs = {ps['tol_abs']:.3g} "
                  f"(x min(omega, 1)) within psor_max_iter = {ps['max_iter']} sweeps at some "
                  f"time step for K = {ks} "
                  f"(largest final update {float(st['delta'].max()):.3g}); returning NaN. "
                  "Raise psor_max_iter, loosen psor_tol or set psor_omega")


def _courant_near(S, K, T, nu, w, dx, dt):
    """Strikes whose payoff kink is transported across the forward region: within
    6 w + 3 |nu| dt + 3 dx of the forward (measured: farther strikes are insensitive to the
    Crank-Nicolson phase error of a large drift Courant number)."""
    return _near_forward(S, K, nu, T, 6.0 * w + 3.0 * abs(nu) * dt + 3.0 * dx)


def _courant_warning(S, K, T, nu, w, dx, dt, bad, n_space, auto, capped) -> str | None:
    """Warning text when 1 < |nu| dt/dx <= 3 with a strike near the forward, else None."""
    c = abs(nu) * dt / dx
    if not c > 1.0:
        return None
    near = _courant_near(S, K, T, nu, w, dx, dt) & ~bad
    if not near.any():
        return None
    msg = (f"time grid under-resolves the drift near the forward ({int(near.sum())} strike(s)): "
           f"Courant number |nu| dt/dx = {c:.3g} > 1 (the payoff kink moves more than one cell "
           "per step; measured error up to ~1e-2 S sigma sqrt(T) at Courant 3). Use n_time >= "
           f"{math.ceil(abs(nu) * T / dx)} at n_space = {n_space}")
    if auto and capped:
        msg += (f"; the automatic grid stops at the cap ({_N_TIME_MAX} steps, n_space x n_time x "
                f"strikes <= {_WORK_BUDGET:.0e})")
    return msg


def _pre_gate(S, K, T, nu, w, half, dx, dt, n_space):
    """Strikes whose grid price cannot be trusted, decided before solving (drift transport and
    resolution, checks (iii) and (i) of ``_accuracy_gate``) -> (mask, messages)."""
    bad = np.zeros(K.size, dtype=bool)
    msgs = []
    courant = abs(nu) * dt / dx
    if courant > _COURANT_MAX:
        near = _courant_near(S, K, T, nu, w, dx, dt)
        if near.any():
            msgs.append(
                f"{int(near.sum())} strike(s) near the forward with drift Courant number "
                f"|nu| dt/dx = {courant:.3g} > {_COURANT_MAX:g}: the payoff kink moves "
                f"{courant:.3g} cells per step and Crank-Nicolson misprices it (measured 2-15% "
                "of the at-the-forward time value at Courant 4-12): NaN. Use n_time >= "
                f"{math.ceil(abs(nu) * T / dx)} at n_space = {n_space} (Courant <= 1), or a "
                "coarser n_space with cell Peclet <= 3")
            bad |= near
    if dx > w:
        near = np.abs(np.log(S / K) + nu * T) < 3.0 * dx
        if near.any():
            n_res = math.ceil(2.0 * half / w) + 1
            msgs.append(
                f"{int(near.sum())} strike(s) within 3 dx of the forward with dx = {dx:.3g} > "
                f"sigma sqrt(T) = {w:.3g}: the payoff kink is not resolved (time value up to "
                f"~0.4 S sigma sqrt(T) lost): NaN. Use n_space >= {n_res + 1 - n_res % 2}, or "
                "price these strikes without the far strikes that widen the shared grid")
            bad |= near
    return bad, msgs


def _bounds_gate(S, K, T, r, q, sigma, right, american, px, half, nu, pe, bad):
    """Check (ii) of ``_accuracy_gate`` (cell Peclet > 1): strikes not already ``bad`` whose
    price leaves the static no-arbitrage bounds -> (mask, message)."""
    w = sigma * math.sqrt(T)
    lo_b, hi_b = _static_bounds(S, K, T, r, q, right, american)
    tol = 1e-3 * S * math.exp(-q * T) * w + 1e-6 * np.maximum(S, K)
    out = ~bad & ((px < lo_b - tol) | (px > hi_b + tol))
    if not out.any():
        return out, ""
    worst = float(np.max(np.maximum(lo_b - px, px - hi_b)[out]))
    return out, (f"{int(out.sum())} strike(s) outside the static no-arbitrage bounds by up to "
                 f"{worst:.3g} (non-monotone central scheme, cell Peclet {pe:.3g} > 1): NaN. Use "
                 f"n_space >= {_n_space_monotone(half, nu, sigma)} (cell Peclet <= 1)")


def _accuracy_gate(S, K, T, r, q, sigma, right, american, px, half, dx, nu, pe, n_space,
                   n_time):
    """Strikes whose grid price cannot be trusted -> (mask, messages). Three checks (the solver
    runs (iii) and (i) before solving, ``_pre_gate``, and (ii) after, ``_bounds_gate``; this
    wrapper applies all three to a given price vector):

    - resolution: when dx > sigma sqrt(T) the payoff kink is not resolved; strikes within 3 dx of
      the forward, |ln(S/K) + nu T| < 3 dx, lose up to their whole time value (measured: 7% of
      S sigma sqrt(T) at dx = sigma sqrt(T), 40% at dx >> sigma sqrt(T)); farther strikes stay
      within ~0.4% of S sigma sqrt(T). Happens only in chains whose far strikes set the domain.
    - static no-arbitrage bounds (cell Peclet > 1 only, where the central scheme is not
      monotone): a price outside them by more than 0.1% of S e^{-qT} sigma sqrt(T) plus a 1e-6
      max(S, K) rounding floor. Resolved coarse grids miss the bounds by less (deep in-the-money:
      1.9e-4 below the forward intrinsic of a 24.9 call; out of the money: the -1.2e-4 put
      below), so a tighter tolerance would NaN usable coarse grids.
    - drift transport: strikes within 6 w + 3 |nu| dt + 3 dx of the forward when the drift
      Courant number |nu| dt/dx exceeds 3 (Phase 2; measured near-forward errors at T = 1,
      cell Peclet <= 1: Courant 1 -> baseline ~2e-3 S w, 3.1 -> 6e-3, 4 -> 2e-2, 6.7 -> 6e-2,
      12.5 -> 6e-2, 50 -> 0.4 S w, w = sigma sqrt(T)).
    """
    w = sigma * math.sqrt(T)
    bad, msgs = _pre_gate(S, K, T, nu, w, half, dx, T / n_time, n_space)
    if pe > 1.0:
        out, msg = _bounds_gate(S, K, T, r, q, sigma, right, american, px, half, nu, pe, bad)
        if out.any():
            msgs.append(msg)
            bad |= out
    return bad, msgs


def _static_bounds(S, K, T, r, q, right, american):
    """Model-free bounds (lower, upper) per strike. European: forward intrinsic
    max(phi (S e^{-qT} - K e^{-rT}), 0) <= V <= S e^{-qT} (call) / K e^{-rT} (put). American:
    lower = the deterministic-exercise value (>= intrinsic and >= the European lower bound),
    upper = S max(1, e^{-qT}) (call) / K max(1, e^{-rT}) (put) (ERRATA MS-28)."""
    dq, dr = math.exp(-q * T), math.exp(-r * T)
    sign = 1.0 if right == "call" else -1.0
    if american:
        lo = _zero_vol_american_value(S, K, T, r, q, right)
        hi = (np.full(K.shape, S * max(1.0, dq)) if right == "call" else K * max(1.0, dr))
    else:
        lo = np.maximum(sign * (S * dq - K * dr), 0.0)
        hi = np.full(K.shape, S * dq) if right == "call" else K * dr
    return lo, hi


def price(
    S,
    K,
    T,
    r,
    sigma,
    q=0.0,
    right: str = "call",
    style: str = "european",
    n_space: int | None = None,
    n_time: int | None = None,
    scheme: str = "crank_nicolson",
    rannacher: bool = True,
    greeks: bool = False,
    *,
    american_solver: str = "projection",
    psor_tol: float = _PSOR_TOL,
    psor_omega: float | None = None,
    psor_max_iter: int = _PSOR_MAX_ITER,
) -> PricingResult:
    """Finite-difference price of a European or American vanilla option.

    Inputs broadcast. Return shapes follow owner decision R1: Python floats when every numeric
    input is 0-d, else arrays of the broadcast shape (a one-element input stays shape (1,)).
    Greeks are raw calculus (theta = dV/dt per calendar year, vega per 1.00 sigma) and attached
    only when ``greeks=True``. ``n_space=None`` / ``n_time=None`` (defaults) size the grid per
    market (at least 401 nodes and 200 steps; dx <= sigma sqrt(T)/20, cell Peclet <= 1, drift
    Courant <= 1, and for implicit / explicit the first-order time error at the forward;
    capped at 4e7 node-steps per solve, up to five solves with greeks; see the module
    docstring); an integer fixes it (n_space is rounded up to an odd number so S sits on a
    node).
    Cells the grid cannot resolve (cell Peclet > 3, implicit / CN) are NaN with
    ``diagnostics["error"]``; an under-resolved grid (space, drift Courant, or the implicit /
    explicit time error, naming the n_space / n_time needed) is reported in
    ``diagnostics["warnings"]``;
    the explicit scheme raises unless every weight is >= 0. An auto-sized grid outside its
    validated domain (T > 10 or sigma sqrt(T) > 2) adds the ``auto_grid_long_maturity`` warning
    and flag (prices unchanged). American single-option calls add the exercise-boundary keys
    ``exercise_boundary_curve`` / ``boundary_at_valuation`` (array calls:
    ``exercise_boundary_note``). ``measure = "Q"``, ``model_id = "finite_difference:<scheme>"``.

    American exercise (M04): ``american_solver="projection"`` (default, unchanged) projects each
    step's linear solve onto the payoff; ``"psor"`` solves each step's linear complementarity
    problem by projected SOR (stop when the largest update is <= ``psor_tol`` x max(S, max K)
    x min(omega, 1);
    relaxation ``psor_omega`` in (0, 2), None = automatic; at most ``psor_max_iter`` sweeps per
    step; a strike that does not converge is NaN with ``diagnostics["error"]``). European style
    ignores these keywords (they are still validated).
    See the module docstring for equations, stability conditions, diagnostics and limitations.
    """
    check_right(right)
    check_style(style)
    if not isinstance(american_solver, str) or american_solver not in _AMERICAN_SOLVERS:
        raise ValueError(f"american_solver must be one of {list(_AMERICAN_SOLVERS)}, "
                         f"got {american_solver!r}")
    psor_tol = _check_real("psor_tol", psor_tol, 0.0, math.inf)
    if psor_omega is not None:
        psor_omega = _check_real("psor_omega", psor_omega, 0.0, 2.0)
    psor_max_iter = _check_count("psor_max_iter", psor_max_iter, 1)
    if scheme not in _SCHEMES:
        raise ValueError(f"scheme must be one of {sorted(_SCHEMES)}, got {scheme!r}")
    if n_space is not None:
        n_space = _check_count("n_space", n_space, 3)
        if n_space % 2 == 0:
            n_space += 1
    if n_time is not None:
        if greeks:
            n_time = _check_count("n_time", n_time, 3, " when greeks=True (grid-read theta uses "
                                  "the last three time slices)")
        else:
            n_time = _check_count("n_time", n_time, 1)
    scalar = all_scalar(S, K, T, r, sigma, q)
    S, K, T, r, sigma, q = _validated_inputs(S, K, T, r, sigma, q)
    american = style == "american"
    record = american and scalar  # exercise-boundary diagnostics: single-option calls only (M8)
    psor = ((psor_tol, psor_omega, psor_max_iter)
            if american and american_solver == "psor" else None)

    def chain(s, k, t, rr, sg, qq):
        return _chain(s, k, t, rr, sg, qq, right, american, n_space, n_time, scheme, rannacher,
                      greeks, boundary=record, psor=psor)

    px, gk, diag = _broadcast_price(chain, S, K, T, r, sigma, q, greeks)
    _long_maturity_scope(diag)
    _boundary_scope(diag, american, scalar)
    return _result(px, gk, diag, scalar, f"finite_difference:{scheme}")
