"""Analytical American approximations — Model 5: Barone-Adesi & Whaley (1987) and
Bjerksund & Stensland (1993, 2002).

Purpose
-------
Fast American call/put values for a lognormal underlying with a flat rate ``r`` and a continuous
yield ``q`` (carry ``b = r - q``), with the exercise boundary as a diagnostic.

``method="baw"`` — Barone-Adesi & Whaley (1987) quadratic approximation. The early-exercise
premium solves ``S^2 f'' + N S f' - (M/K(T)) f = 0`` with ``N = 2b/sigma^2``, ``M = 2r/sigma^2``,
``K(T) = 1 - e^{-rT}``; its roots are

    q_{1,2} = [-(N - 1) -/+ sqrt((N - 1)^2 + 4 M/K(T))] / 2,        q1 < 0 < q2.

The critical price S* solves value matching (call; Haug's form, rearranged without cancellation)

    S* - K = c(S*) + (1 - e^{-qT} N(d1(S*))) S*/q2
    <=>  F(S*) = (1 - 1/q2) S* (1 - e^{-qT} N(d1)) - K (1 - e^{-rT} N(d2)) = 0,

and the value is ``c(S) + A2 (S/S*)^q2``, ``A2 = (S*/q2)(1 - e^{-qT} N(d1(S*)))`` for ``S < S*``,
``S - K`` otherwise. The put mirrors this with ``q1``, ``N(-d1)``, ``S**`` and
``A1 = -(S**/q1)(1 - e^{-qT} N(-d1(S**)))``.

``method="bjs"`` — Bjerksund & Stensland (1993) flat boundary: the value of the feasible strategy
"exercise the first time S reaches the flat trigger I", hence a LOWER BOUND for any I:

    C = alpha S^beta - alpha phi(S,T,beta,I,I) + phi(S,T,1,I,I) - phi(S,T,1,K,I)
        - K phi(S,T,0,I,I) + K phi(S,T,0,K,I),          alpha = (I - K) I^{-beta},
    phi(S,T,g,H,I) = e^lam S^g [N(d) - (I/S)^kappa N(d - 2 ln(I/S)/(sigma sqrt T))],
    beta = (1/2 - b/sigma^2) + sqrt((b/sigma^2 - 1/2)^2 + 2r/sigma^2),
    B_inf = beta/(beta - 1) K,  B0 = max(K, (r/q) K),
    h(T) = -(bT + 2 sigma sqrt T) K^2/((B_inf - B0) B0),  I = B0 + (B_inf - B0)(1 - e^{h(T)}).

Puts use the put-call transformation ``P(S, K, T, r, q) = C(K, S, T, q, r)``; the put boundary in
spot units is ``S** = K S / I``.

``method="bjs2002"`` — Bjerksund & Stensland (2002) two-step flat boundary (catalog MS.C17): the
value of "exercise at the first hit of I2 on [0, t1] and of I1 on [t1, T]",
``t1 = (sqrt(5) - 1)/2 T``, again a LOWER BOUND. With ``I1 = I(t1)``, ``I2 = I(T)`` from the h(.)
trigger above (Haug's presentation), ``alpha_i = (I_i - K) I_i^{-beta}`` and
``psi(g, H) = psi(S, T, g, H, I2, I1, t1)``:

    C = alpha2 S^beta - alpha2 phi(S,t1,beta,I2,I2) + phi(S,t1,1,I2,I2) - phi(S,t1,1,I1,I2)
        - K phi(S,t1,0,I2,I2) + K phi(S,t1,0,I1,I2) + alpha1 phi(S,t1,beta,I1,I2)
        - alpha1 psi(beta,I1) + psi(1,I1) - psi(1,K) - K psi(0,I1) + K psi(0,K),
    psi(S,T,g,H,I2,I1,t1) = e^{lam T} S^g [M(-e1,-f1; rho) - (I2/S)^kappa M(-e2,-f2; rho)
        - (I1/S)^kappa M(-e3,-f3; -rho) + (I1/I2)^kappa M(-e4,-f4; -rho)],   rho = sqrt(t1/T),
    e1,3 = (ln(S/I1) +/- m t1)/(sigma sqrt t1),  e2,4 = (ln(I2^2/(S I1)) +/- m t1)/(sigma sqrt t1),
    f1 = (ln(S/H) + m T)/(sigma sqrt T),  f2 = (ln(I2^2/(S H)) + m T)/(sigma sqrt T),
    f3 = (ln(I1^2/(S H)) + m T)/(sigma sqrt T),  f4 = (ln(S I1^2/(H I2^2)) + m T)/(sigma sqrt T),

with ``m = b + (g - 1/2) sigma^2``, lam and kappa as in phi, and M the standard bivariate normal
CDF. psi is e^{-rT} E[S_T^g 1{S_T <= H, no hit of I2 on [0, t1], no hit of I1 on [t1, T]}]
(method of images in each period). Puts by the same transformation; both triggers are reported
in spot units (``exercise_boundary`` = trigger on [0, t1], ``exercise_boundary_late`` = trigger
on [t1, T]).

Numerical treatment (plan Phase 1)
----------------------------------
* r -> 0 (ERRATA MS-14): ``M/K(T) = (2/sigma^2) r/(1 - e^{-rT})`` is evaluated as
  ``r / -expm1(-rT)`` with the exact limit ``1/T`` at ``r = 0``. (The old code formed 0/0, the
  boundary became NaN and the call fell into the exercise branch: 0.0 for an ATM call worth 7.97,
  -20.0 for S = 80.)
* Exact-European gates (ERRATA ME-08, ME-26). The American call equals the European iff
  ``q <= min(r, 0)``: then ``S e^{-q tau} - K e^{-r tau} >= S - K`` for every ``S >= K`` and
  ``tau <= T``, so the European dominates intrinsic everywhere and never exercising is optimal
  (Merton 1973 Th. 2 generalised to r <= 0). The old gate ``b >= r`` (i.e. ``q <= 0``) also fired
  for ``r < 0``: S=150, K=100, T=2, sigma=.2, r=-5% returned 42.07 < intrinsic 50 (CRR 50.00).
  By put-call symmetry the put equals the European iff ``r <= min(q, 0)``; the old put gate
  ``r <= 0`` ignored ``q < 0`` (S=80, K=100, r=0, q=-5%: 17.85 < intrinsic 20).
* Band regimes are refused: for a call with ``r < q < 0`` (put: ``q < r < 0``) the exercise
  region is a bounded set contained in ``K < S < (r/q) K`` (put: ``(r/q) K < S < K``); on
  ``S >= K`` the local exercise gain ``(L - r)(S - K) = rK - qS`` is negative only there, and the
  region is in general a strict subset of that interval (CRR: T=2, S=120 is not exercised). Neither
  approximation represents it, so the result is NaN with ``status = "band_regime"`` (use a
  lattice).
* Critical price (BAW; ERRATA MS-07, MS-29): Newton on F with the phi(d1) slope from Haug's seed;
  if the seed is undefined or outside ``(K, inf)`` (put: ``(0, K)``) — including ``S*_inf``
  rounding to K at tiny sigma, where the seed would divide by zero — an iterate leaves the
  domain, or Newton does not reach ``|F| <= 1e-10 K``, Brent on ``ln S`` over a bracket that
  starts at ``[K, max(10K, 2 S*_inf)]`` and expands geometrically until F changes sign (put:
  ``(0, K]`` shrinking). In every supported regime the root is unique. When the bracket has to
  move past the point where an analytic bound on the early-exercise premium drops below
  ``1e-12 K`` the premium is dropped (``boundary_solver = "beyond_bracket"``); a bracket that
  reaches ``1e200 K`` (``1e-200 K``) without a sign change gives NaN with
  ``status = "no_boundary_root"``. A non-converged boundary is never used. (Old code: Newton from
  a seed below K went negative and raised in 55 of 1800 BAW stress cells.)
* Premium below resolution (tiny sigma sqrt(T) just above the deterministic threshold): F(K) < 0
  analytically, but it can round to >= 0 when both of its terms, ``c(K)/K`` and
  ``(1 - e^{-qT} N(d1))/q2``, are below resolution. If then ``1/q2 <= 1e-12`` (put:
  ``max(1, e^{-qT})/|q1| <= 1e-12``) the boundary is K to resolution and the premium is below
  ``1e-12 K``: the value is ``max(European, intrinsic)``, the boundary is reported as K,
  ``boundary_solver = "below_resolution"`` with a note (status ``ok``). (First-round code: NaN for
  sigma sqrt(T) in about (1.6e-10, 2.5e-9); review r4[1] / r7[5].)
* BjS: the phi terms are evaluated in log space (``log_ndtr``), which removes the
  ``inf * 0 = NaN`` of ``S**beta * I**(-beta)`` and ``(I/S)**kappa * N(.)`` at low vol (old code:
  38 of 1800 BjS stress cells NaN at sigma = 3%). ``beta = 1`` (q = 0 with -sigma^2/2 <= r < 0)
  means ``B_inf = inf`` and uses the limit ``I = B0 + (bT + 2 sigma sqrt T) K^2/B0``. When
  ``bT + 2 sigma sqrt T <= 0`` the h(T) formula would put I at or below B0 = K (the old put
  returned -16.67 and -50.0); the trigger then falls back to the perpetual boundary B_inf
  (``boundary_solver = "perpetual"``; a perpetual boundary at infinity means "never exercise").
  As sigma -> 0, B_inf -> B0 and at tiny sigma it rounds to (or below) B0, where h(T) divides by
  zero: the trigger then takes its limit I = B0 (for b > 0 this is the deterministic optimal
  exercise level (r/q) K). If the trigger rounds to K itself (beta > 1e12) the strategy value is
  ``max(European, intrinsic)`` (``below_resolution``). The value is
  ``max(C_flat(I), European, intrinsic)`` — each term is the value of a feasible strategy, so the
  lower-bound property is preserved.
* Degenerate inputs: ``T = 0`` returns the payoff; ``S = 0`` and ``sigma sqrt(T) <= 1e-10``
  return the deterministic optimal-stopping value ``max_{t in [0,T]} e^{-rt} payoff(S e^{bt})``
  (the old code returned the European, e.g. an American put worth ``K e^{-rT} - S`` below its
  intrinsic ``K - S``, and raised at S = 0).
* Math-library errors inside a strike's solve give NaN with ``status = "numerical_failure"``.
* BjS-2002 (M04): the gates, band refusal, deterministic path, degenerate-trigger cases
  (``perpetual``, ``below_resolution``, ``B_inf <= B0``) and the final
  ``max(value, European, intrinsic)`` are those of the 1993 core, applied to each trigger. Every
  term is evaluated in log space: phi with ``log_ndtr``; psi as
  ``exp(lam T + g ln S + kappa ln(I/S) + ln M)`` with ln M from the log-space quadrature behind
  :func:`bvn_cdf` (``M = int_{-inf}^{a} pdf(x) N((b - rho x)/s) dx``: concave log-integrand,
  safeguarded-Newton mode, composite Gauss-Legendre rule, erfcx-based tails), so deep-tail M
  values keep their RELATIVE accuracy (~1e-12 down to 1e-198 against adaptive quadrature) when
  multiplied by a huge ``(I/S)^kappa`` at low vol; Owen's T and the Genz/Drezner formulas lose
  that by cancellation. Two cases the paper does not cover: (a) for b < 0 and
  ``T > ~(1.12 sigma/|b|)^2`` the drift term ``b tau + 2 sigma sqrt(tau)`` decreases on
  [t1, T], so I(t1) > I(T) and the two-step formula's premise I1 <= I2 fails (its reflection
  terms need H <= I); (b) ``B_inf = inf`` with ``b T + 2 sigma sqrt T <= 0 < b t1 + ...`` (no
  finite I2). In both the flat trigger I1 is used on all of [0, T]
  (``boundary_solver = "flat_t1"``), a feasible strategy, so the value stays a lower bound
  (S=K=100, T=4.5, r=3%, q=12%, sigma=10% call: 1.8974 vs LR 1.9462, where BjS-1993 gives
  1.1880 and the raw formula with I1 > I2 1.1901). A non-finite value or one above the MS-28
  upper bound would be replaced by the 1993 flat value with I2 (``flat_fallback``; never
  triggered on the stress grids).

Inputs, shapes and labels (Phase 2): S, T, r, sigma, q must each hold one value (Python / numpy
scalar or a size-1 array); K may be any array (one root-find per strike). Return shapes follow
owner decision R1 (``dlab._util.arrays.finalize``): price and Greeks are Python floats when every
numeric input is 0-d, else arrays of the broadcast shape of all six inputs (a one-element K or S
stays shape (1,); Phase 1 collapsed a one-element K to a float). ``exercise_boundary``,
``boundary_solver`` and ``status`` follow the same rule (Python float / str for all-scalar
inputs, else arrays of the result shape). ValueError for None / non-numeric input and for +/-inf
in any of S, K, T, r, sigma, q, naming the argument (D-inf; Phase 1 returned NaN with
``status = "nonfinite_input"``, which NaN inputs still do). ``measure = "Q"``,
``model_id = "baw"`` / ``"bjs"`` (``diagnostics["model"]`` = "approx_<method>" and
``diagnostics["measure"]`` = "Q" are kept).

Units and conventions: prices in currency units of S and K. Measure label ``"Q"``. Greeks
(opt-in) are raw calculus: delta, gamma; vega per 1.00 of sigma; theta = dV/dt per calendar year
= -dV/dT; rho per 1.00 of r with q held fixed. By regime, per call (all strikes share it):

* any NaN among S, T, r, sigma, q: NaN Greeks (``status = "nonfinite_input"``); a NaN price
  (NaN strike, band regime, failed solve) gives NaN Greeks in that strike's cell only.
* ``T = 0``: the payoff limits used by the other pricers. With w = +1 call / -1 put and
  ``I = 1[w(S - K) > 0]`` (1/2 at S = K): delta = w I, gamma = vega = rho = 0, theta = the
  AMERICAN T -> 0+ limit ``min(w (q S - r K), 0) 1[w(S - K) > 0]`` off the strike (the
  European ``w (qS - rK)`` unless exercising now is optimal near expiry, where it is 0; e.g.
  call S=110, K=100, r=1%, q=5%: 0, not +4.5). At S = K theta diverges for sigma > 0 and is NaN,
  and gamma (a Dirac mass) is NaN (owner decision R2; Phase 1 reported 0), with a
  ``diagnostics["warnings"]`` entry; at sigma = 0 theta is ``min(w K (q - r), 0)``, and where
  waiting is strictly better (w(r - q) > 0) the cell is smooth: delta at S = K is the
  T -> 0+ limit w, not 1/2, and gamma is 0 (continuous with the sigma = 0 branch below; the same
  rule as black_scholes); otherwise (w(r - q) <= 0) S = K is an exercise kink: delta 1/2 w,
  gamma NaN. vega and rho stay 0 there (finite one-sided limits). The binomial and FDM engines
  give the same cells. (First round: stencil artefacts, gamma 1/h = 100 and theta -799 at
  S = K; review r7[6].)
* ``S = 0`` or ``sigma sqrt(T) <= 1e-10``: Greeks of the deterministic value by the envelope
  theorem over the candidate exercise dates {0, T, t_c} (t_c the stationary point of
  ``S e^{-qt} - K e^{-rt}``): with t* the optimal date, delta = w e^{-q t*}, theta = -g'(T) if
  t* = T else 0, rho = w t* K e^{-r t*}, gamma = w q e^{-q t*}/(S (r - q)) if t* = t_c (the
  date moves with S) else 0, vega = 0 — the sigma -> 0+ limit, since the value moves by
  O(sigma^2) — except at a forward-ATM kink (g(T) = 0 = V), where it is
  ``S e^{-qT} sqrt(T) phi(0)``. At a kink (a tie between exercise dates or with not exercising)
  delta, theta and rho average the one-sided derivatives (half convention; right derivative in
  S at S = 0) and a warning is attached; where the one-sided deltas differ (by more than 1e-12)
  and S > 0, gamma is a Dirac mass and is NaN (owner decision R2; Phase 1 reported 0), e.g. put
  S = K = 100, T = 0.5, r = 3%, q = 1%. These match the binomial engine's sigma = 0 American
  Greeks away from kinks. (First round: vega straddled the deterministic threshold, e.g. 6.3e4
  on S=100, K=90, T=30, r=10%, q=5%, where BAW's own sigma -> 0+ limit is 34.12 vs the
  deterministic 27.78; spot-kink put gamma 100 = 1/h, vega 0.092 = V(h)/h.)
* exactly-European (gated) cells: the BSM closed form for every Greek, including rho on the gate
  boundary (e.g. call r = q = 0, where the r - h leg is a non-gated price: the first round mixed
  BAW's premium into rho, 45.80 vs 46.02, or got NaN on the diagonal r = q < 0 from a band leg).
* otherwise: finite differences divided by the offsets actually taken: spot step 1e-4 S
  (non-uniform 3-point gamma), sigma step max(1e-4, 1e-3 sigma), T step
  ``h_T = min(max(1e-4, 1e-3 T), 0.01 T)`` (ERRATA MS-27: h_T <= 0.01 T keeps the near-expiry
  sqrt(T) bias at ~h_T^2/(8 T^2) <= 1.3e-5; the first round's 0.1 T cap left 1.3e-3), r step
  1e-4. A central stencil is used unless a leg leaves the regime of the base point — a NaN leg
  (an r-leg in the band regime: puts with q < 0 and 0 <= r < 1e-4; review r4[0]) or a sigma/T leg
  at or below the deterministic threshold — in which case a one-sided three-point stencil on the
  valid side is used and a note says so; a Greek left NaN next to a finite price is noted too.

Diagnostics: ``exercise_boundary`` (S*, S** or the BjS trigger in spot units; ``inf`` for a call
and ``0`` for a put that is never exercised early; NaN on the deterministic path),
``boundary_solver`` (``gate_european``, ``newton``, ``brent``, ``beyond_bracket``,
``below_resolution``, ``h_trigger``, ``perpetual``, ``deterministic``, ``none``; bjs2002 also
``flat_t1``, ``flat_fallback``), ``exercise_boundary_late`` (bjs2002 only), ``status``
(``ok``, ``band_regime``, ``no_boundary_root``, ``nonfinite_input``, ``numerical_failure``),
``notes``, ``measure``, and with ``greeks=True`` ``warnings`` (kink / T = 0 conventions) when any
apply.

Measured accuracy vs 1000-step CRR. S=100, r=6%, q=2%, sigma=25% (unchanged by this rewrite,
values identical to 1e-13): calls <= 0.35% (BAW) / <= 0.03% long-dated (BjS); puts <= 3% for
T <= 1y, degrading to ~4% (BAW, high) / ~1.7% (BjS, low) on the long-dated deep-OTM cell.
r in {0, -2%}, q in {-3%, 0, 3%}, sigma=25%, K in {90, 100, 110}, T <= 1y: BAW <= 0.7%, BjS
<= 2.1% (below). Stress grid (sigma down to 3%, q up to 12%, T = 5y) worst cells: BAW ~23%
relative on a 1.80 long-dated OTM call (q = 12%), BjS ~4%.
BjS-2002, S=100, K in 80..120, T in {0.25, 1, 3}, r in {3%, 8%}, q in {2%, 6%}, both rights:
mean |error| vs LR-1001 (sigma = 25%) 0.022 against 0.034 for BjS-1993; vs CRR-4000 (sigma in
{20%, 35%}) below 0.8 times the 1993 mean error and never above the lattice.

Sources: Barone-Adesi & Whaley (1987) J. Finance 42(2) 301-320; Bjerksund & Stensland (1993)
Scand. J. Management 9 S87-S99; Bjerksund & Stensland (2002) "Closed Form Valuation of American
Options", NHH discussion paper (two-step boundary, t1 = (sqrt 5 - 1)/2 T); Haug (2007) "The
Complete Guide to Option Pricing Formulas" 2nd ed. §3.1 (seed, phi(d1) Newton slope, BjS
trigger) and §3.2.2 (BjS-2002 call, phi, psi, triggers I1 = I(t1), I2 = I(T)); catalog MS.C16,
MS.C17; Merton (1973) Th. 2; McDonald & Schroder
(1998) put-call symmetry; specs/COMPONENT_CATALOG §3.5; ERRATA MS-07, MS-29 (seed / raise path),
MS-14, ME-08, ME-26 (exact-European gates), MS-16, MS-27 (theta step); IMPLEMENTATION_PLAN §4
Phase 2 (R1, R2, D-inf, D-measure per the Phase 2 interface contract §0, §1, §9).

Limitations:

* BAW is neither a lower nor an upper bound and degrades for long-dated, high-yield cells.
* BjS is a lower bound that collapses over a WIDE range of T before ``bT + 2 sigma sqrt T``
  reaches 0 (the h(T) trigger tends to B0 = K), not at a knife edge: S=K=100, r=3%, q=12%,
  sigma=10% call vs LR-2001: T=3.0 1.866 vs 1.924 (-3%), T=4.5 1.188 vs 1.946 (-39%), T=4.9
  0.164 vs 1.948 (-92%); at T=4.95 the perpetual fallback applies and gives 1.949. Use the
  lattice there. Theta is meaningless where the T-stencil straddles that jump (S=K=100, r=3%,
  q=25%, sigma=25%, T=5.165: theta -442).
* The stress-grid accuracy figure (BjS ~4%) refers to sigma in {3%, 25%, 80%}; see the collapse
  zone above for worse cells.
* Greeks near the exercise boundary are far less accurate than prices: S=120, K=100, T=1, r=3%,
  q=8%, sigma=20% call (BAW S* = 121.57): BAW vega 6.87 / theta -0.259 / rho 7.05 vs LR-4001
  9.54 / -0.356 / 9.43 (-28% / -27% / -25%), BjS vega 8.13 (-15%), while the BAW price is within
  0.25% (20.035 vs 20.080). This is the approximation (an independent BAW gives the same vega),
  not the stencil.
* Near a gate boundary a non-gated cell's r-stencil may straddle the gate, where the
  approximation's premium has a kink (e.g. BAW call, q = 0, r just below 0); rho there is the
  average of the one-sided slopes. Gated cells use the closed form and are unaffected.
* BAW's own sigma -> 0+ limit is not the deterministic value: S=100, K=90, T=30, r=10%, q=5%
  call: 34.117 for every sigma in (1e-10, 1e-3] vs 27.778 at sigma sqrt(T) <= 1e-10 (CRR at
  sigma = 1%: 27.80), so BAW jumps at the threshold. BjS (27.78) and the deterministic path
  agree there.
* At a sigma = 0 kink the half convention is a convention: at the spot kink of a put with r > q
  (S = K) the sigma -> 0+ limit of the true American delta is -1/e (a perpetual-type local
  problem; CRR-20000 at S=K=100, T=.5, r=3%, q=1%, sigma = 0.4% / 0.2% / 0.1%: -0.368 / -0.368 /
  -0.367), not -1/2; the binomial engine reports the one-sided 0 there.
* The fixed spot step 1e-4 S does not resolve the boundary layer of width ~sigma^2 S/(2|r - q|)
  at very low vol: in that cell BAW's delta is -0.372 / -0.434 / -0.499 at sigma = 0.4% / 0.2% /
  0.1% (the layer is 0.04 / 0.01 / 0.0025 wide vs the step 0.01), drifting to the stencil's
  -1/2.
* ``exercise_boundary`` is ill-conditioned when r and q are both near 0: the Newton stop
  ``|F| <= 1e-10 K`` is absolute and F is flat, so the boundary can be off by a few percent
  (review r4[7]: call K=43.02, T=0.002244, r=6.6e-7, q=5.7e-7, sigma=54%: Newton stops at
  about 50.1 vs the root 51.30, residual/K -6.7e-11) while the price is not affected.
* Band regimes return NaN. The h(T) trigger uses ``K^2/((B_inf - B0) B0)`` as in Haug's
  presentation; the 1993 paper's printed form (reported as ``B0/(B_inf - B0)``) has not been
  checked line by line — the two coincide when B0 = K, i.e. they differ only for calls with
  r > q > 0 (S=110, K=100, T=3, r=8%, q=4%, sigma=20%: 23.83799 vs 23.82060, CRR 23.84088).
* Scalar S, T, r, sigma, q (size-1 arrays accepted, R1 shapes); vector K (one root-find per
  strike).
* BjS-2002 follows Haug's presentation (§3.2.2): the late trigger I1 uses h(t1). The 2002 paper
  itself was not available for a line-by-line check (the catalog's primary-source item); reading
  the [t1, T] trigger as h(T - t1) is also a feasible strategy and measured slightly closer to
  CRR-2000 (mean |error| 0.018 vs 0.024 on a 240-cell grid). Either way the value is a lower
  bound. Haug's printed BjS-2002 table values were not checked (the often quoted 5.2704 for
  S=42, K=40, T=0.75, r=4%, b=-4%, sigma=35% is the 1993 value; 2002 gives 5.28686, LR-2001
  5.3090).
* BjS-2002 is not uniformly above BjS-1993: at high vol the flat I(T) strategy can be worth more
  (S=K=100, T=1, r=3%, q=2%, sigma=80% put: 29.8971 vs 29.8803, LR 30.0635; up to 0.19% on the
  stress grid at sigma=80%, T=5). In the 1993 collapse zone (q >> r, long T) the 2002 value
  collapses too unless I(t1) > I(T) (``flat_t1``), e.g. S=K=100, r=3%, q=12%, sigma=10%, T=3:
  1.86671 vs LR 1.92426.
* About 4 ms per strike (20 bivariate-normal evaluations); Greeks by finite differences cost
  about 9 more prices.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import erfcx, log_ndtr, ndtr

from .._util.arrays import all_scalar, as_float_array, finalize
from .._util.validate import check_lognormal_inputs, check_right
from ..core.result import GreekVector, PricingResult

_SQRT2PI = math.sqrt(2.0 * math.pi)
_MAXIT = 100           # Newton iterations before the bracketed Brent fallback
_FTOL = 1e-10          # |value-matching residual| / K accepted as converged
_CAP_HI = 1e200        # call bracket expanded up to S*/K = 1e200
_CAP_LO = 1e-200       # put bracket shrunk down to S**/K = 1e-200
_NEGLIGIBLE = 1e-12    # analytic premium bound (relative to K) below which it is dropped
_DET_TOL = 1e-10       # sigma*sqrt(T) at or below which the deterministic limit is used
_BETA_EPS = 1e-12      # beta <= 1 + eps => B_inf = inf (BjS)
_EXP_MAX = 700.0       # guard for math.exp in Haug's seed


def _N(x: float) -> float:
    return float(ndtr(x))


def _pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / _SQRT2PI


def _logN(x: float) -> float:
    return float(log_ndtr(x))


# ---------------------------------------------------------------------------
# shared pieces
# ---------------------------------------------------------------------------

def _bsm(S, K, T, r, q, sigma, call):
    """Generalized BSM European value (scalar; S, K, T, sigma > 0)."""
    s = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / s
    d2 = d1 - s
    if call:
        return S * math.exp(-q * T) * _N(d1) - K * math.exp(-r * T) * _N(d2)
    return K * math.exp(-r * T) * _N(-d2) - S * math.exp(-q * T) * _N(-d1)


def _deterministic(S, K, T, r, q, call):
    """sigma -> 0 (also S = 0, T = 0) American value:
    max over t in [0, T] of +/-(S e^{-qt} - K e^{-rt}), floored at 0."""
    sign = 1.0 if call else -1.0
    cands = [0.0, T]
    if S > 0.0 and r != q and r * q > 0.0:
        t = math.log((r * K) / (q * S)) / (r - q)   # stationary point of S e^{-qt} - K e^{-rt}
        if 0.0 < t < T:
            cands.append(t)
    return max(0.0, max(sign * (S * math.exp(-q * t) - K * math.exp(-r * t)) for t in cands))


def _call_gate(r, q):
    """American call == European exactly iff q <= min(r, 0) (put: swap r and q)."""
    return q <= min(r, 0.0)


def _call_band(r, q):
    """Call exercise region is a bounded band iff r < q < 0 (put: swap r and q)."""
    return r < q < 0.0


def _r_over_KT(r, T):
    """r / (1 - e^{-rT}) evaluated stably; exact limit 1/T at r = 0 (MS-14)."""
    x = r * T
    if x == 0.0:
        return 1.0 / T
    return r / (-math.expm1(-x))


def _quad_roots(a, h):
    """Real roots (lo, hi) of x^2 + a x - h = 0 without cancellation; None if complex."""
    disc2 = a * a + 4.0 * h
    if not disc2 >= 0.0:
        return None
    disc = math.sqrt(disc2)
    big = -(a + disc) / 2.0 if a >= 0.0 else (disc - a) / 2.0   # root of larger magnitude
    small = (-h / big) if big != 0.0 else 0.0                    # product of roots = -h
    return min(big, small), max(big, small)


# ---------------------------------------------------------------------------
# Barone-Adesi & Whaley (1987)
# ---------------------------------------------------------------------------

def _haug_call_seed(K, s_inf, drift_term):
    """Haug: S0 = K + (S*_inf - K)(1 - e^{h2}), h2 = -(bT + 2 sigma sqrt T) K/(S*_inf - K)."""
    h2 = -drift_term * K / (s_inf - K)
    if not h2 < _EXP_MAX:
        return math.nan
    return K + (s_inf - K) * (-math.expm1(h2))


def _haug_put_seed(K, s_inf, drift_term):
    """Haug: S0 = S**_inf + (K - S**_inf) e^{h1}, h1 = (bT - 2 sigma sqrt T) K/(K - S**_inf)."""
    h1 = drift_term * K / (K - s_inf)
    if not h1 < _EXP_MAX:
        return math.nan
    return s_inf + (K - s_inf) * math.exp(h1)


def _newton(f, df, x, inside):
    """Plain Newton from x; returns the root or NaN (left the domain / no convergence)."""
    if not (math.isfinite(x) and inside(x)):
        return math.nan
    for _ in range(_MAXIT):
        fx = f(x)
        if abs(fx) <= _FTOL:
            return x
        x = x - fx / df(x)
        if not (math.isfinite(x) and inside(x)):
            return math.nan
    return math.nan


def _brent_log(f, K, lo, hi):
    y = brentq(lambda y: f(K * math.exp(y)), math.log(lo / K), math.log(hi / K),
               xtol=1e-14, rtol=4.0 * np.finfo(float).eps, maxiter=500)
    return K * math.exp(y)


def _baw_call_core(S, K, T, r, q, sigma):
    """(value, S*, solver, status) for S, T, sigma > 0."""
    if _call_gate(r, q):
        return _bsm(S, K, T, r, q, sigma, True), math.inf, "gate_european", "ok"
    if _call_band(r, q):
        return math.nan, math.nan, "none", "band_regime"
    s2 = sigma * sigma
    s = sigma * math.sqrt(T)
    b = r - q
    a = 2.0 * b / s2 - 1.0
    q2 = _quad_roots(a, (2.0 / s2) * _r_over_KT(r, T))[1]
    if not q2 > 1.0:  # cannot happen for q >= 0, i.e. for every supported non-gated call
        return math.nan, math.nan, "none", "no_boundary_root"
    c1 = 1.0 - 1.0 / q2
    e1, eq = -math.expm1(-q * T), math.exp(-q * T)
    r1, er = -math.expm1(-r * T), math.exp(-r * T)
    drift = (b + 0.5 * s2) * T

    def F(x):  # value-matching residual / K
        d1 = (math.log(x / K) + drift) / s
        return (c1 * x * (e1 + eq * _N(-d1)) - K * (r1 + er * _N(s - d1))) / K

    def dF(x):
        d1 = (math.log(x / K) + drift) / s
        return (c1 * (e1 + eq * _N(-d1)) + eq * _pdf(d1) / (q2 * s)) / K

    seed, s_inf = math.nan, math.nan
    if r >= 0.0:  # Haug's infinite-horizon seed needs M >= 0
        q2u = _quad_roots(a, 2.0 * r / s2)[1]
        if q2u > 1.0:
            s_inf = K / (1.0 - 1.0 / q2u)
            if s_inf > K:  # rounds to K once q2u > 2^53 (tiny sigma): no seed, bracket instead
                seed = _haug_call_seed(K, s_inf, b * T + 2.0 * s)
    root = _newton(F, dF, seed, lambda x: x > K)
    solver = "newton"
    if math.isnan(root):
        solver = "brent"
        lo = K
        if not F(lo) < 0.0:
            # Analytically F(K) = -c(K)/K - (1 - e^{-qT} N(d1(K)))/q2 < 0; it rounds to >= 0 only
            # when both terms are below resolution. If 1/q2 is negligible, S* = K(1 + O(1/q2))
            # and the premium below S* is at most S/q2: value max(European, intrinsic).
            if 1.0 / q2 <= _NEGLIGIBLE:
                v = max(_bsm(S, K, T, r, q, sigma, True), S - K)
                return v, K, "below_resolution", "ok"
            return math.nan, math.nan, "none", "no_boundary_root"
        hi = max(10.0 * K, 2.0 * s_inf) if s_inf > K else 10.0 * K
        while F(hi) <= 0.0:
            # S* > hi. For q >= 0 the premium at S is at most
            # (S/q2)(1 - e^{-qT} N(d1(hi))) (S/hi)^(q2 - 1): drop it once negligible.
            d1c = (math.log(hi / K) + drift) / s
            bound = (S / q2) * (e1 + eq * _N(-d1c)) * math.exp((q2 - 1.0) * math.log(S / hi))
            if bound <= _NEGLIGIBLE * K:
                return _bsm(S, K, T, r, q, sigma, True), math.inf, "beyond_bracket", "ok"
            if hi >= _CAP_HI * K:
                return math.nan, math.nan, "none", "no_boundary_root"
            lo, hi = hi, hi * (2.0 if hi < 1e3 * K else 10.0)
        root = _brent_log(F, K, lo, hi)

    eu = _bsm(S, K, T, r, q, sigma, True)
    if S >= root:
        return S - K, root, solver, "ok"
    d1s = (math.log(root / K) + drift) / s
    A2 = (root / q2) * (e1 + eq * _N(-d1s))
    v = eu + A2 * math.exp(q2 * math.log(S / root))
    return max(v, eu, S - K), root, solver, "ok"


def _baw_put_core(S, K, T, r, q, sigma):
    """(value, S**, solver, status) for S, T, sigma > 0."""
    if _call_gate(q, r):          # put gate: r <= min(q, 0)
        return _bsm(S, K, T, r, q, sigma, False), 0.0, "gate_european", "ok"
    if _call_band(q, r):          # put band: q < r < 0
        return math.nan, math.nan, "none", "band_regime"
    s2 = sigma * sigma
    s = sigma * math.sqrt(T)
    b = r - q
    a = 2.0 * b / s2 - 1.0
    q1 = _quad_roots(a, (2.0 / s2) * _r_over_KT(r, T))[0]
    if not q1 < 0.0:  # M/K(T) > 0 always, so q1 < 0; defensive
        return math.nan, math.nan, "none", "no_boundary_root"
    c1 = 1.0 - 1.0 / q1
    e1, eq = -math.expm1(-q * T), math.exp(-q * T)
    r1, er = -math.expm1(-r * T), math.exp(-r * T)
    drift = (b + 0.5 * s2) * T

    def G(x):  # value-matching residual / K
        d1 = (math.log(x / K) + drift) / s
        return (K * (r1 + er * _N(d1 - s)) - c1 * x * (e1 + eq * _N(d1))) / K

    def dG(x):
        d1 = (math.log(x / K) + drift) / s
        return (-c1 * (e1 + eq * _N(d1)) + eq * _pdf(d1) / (q1 * s)) / K

    seed, s_inf = math.nan, math.nan
    if r >= 0.0:
        q1u = _quad_roots(a, 2.0 * r / s2)[0]
        if q1u < 0.0:
            s_inf = K / (1.0 - 1.0 / q1u)
            if s_inf < K:  # rounds to K once |q1u| > 2^53 (tiny sigma): no seed
                seed = _haug_put_seed(K, s_inf, b * T - 2.0 * s)
    root = _newton(G, dG, seed, lambda x: 0.0 < x < K)
    solver = "newton"
    if math.isnan(root):
        solver = "brent"
        hi = K
        if not G(hi) < 0.0:
            # mirror of the call: S** = K(1 - O(1/|q1|)), premium <= K max(1, e^{-qT})/|q1|
            if max(1.0, eq) / abs(q1) <= _NEGLIGIBLE:
                v = max(_bsm(S, K, T, r, q, sigma, False), K - S)
                return v, K, "below_resolution", "ok"
            return math.nan, math.nan, "none", "no_boundary_root"
        lo = min(0.1 * K, 0.5 * s_inf) if 0.0 < s_inf < K else 0.1 * K
        while G(lo) <= 0.0:
            # S** < lo; premium(S) = A1 (S/S**)^q1 <= A1 <= S** max(1, e^{-qT}) / |q1|
            if lo * max(1.0, eq) / abs(q1) <= _NEGLIGIBLE * K:
                return _bsm(S, K, T, r, q, sigma, False), 0.0, "beyond_bracket", "ok"
            if lo <= _CAP_LO * K:
                return math.nan, math.nan, "none", "no_boundary_root"
            hi, lo = lo, lo * (0.5 if lo > 1e-3 * K else 0.1)
        root = _brent_log(G, K, lo, hi)

    eu = _bsm(S, K, T, r, q, sigma, False)
    if S <= root:
        return K - S, root, solver, "ok"
    d1s = (math.log(root / K) + drift) / s
    A1 = -(root / q1) * (e1 + eq * _N(d1s))
    v = eu + A1 * math.exp(q1 * math.log(S / root))
    return max(v, eu, K - S), root, solver, "ok"


# ---------------------------------------------------------------------------
# Bjerksund & Stensland (1993, flat boundary) — closed-form lower bound
# ---------------------------------------------------------------------------

def _bjs_flat_value(S, K, T, r, b, sigma, I, beta):
    """Value of "exercise at the first hit of the flat trigger I" (S < I, K < I), log space."""
    s2 = sigma * sigma
    s = sigma * math.sqrt(T)
    lnS = math.log(S)
    lnIS = math.log(I / S)        # > 0

    def pieces(g, H):
        lam = (-r + g * b + 0.5 * g * (g - 1.0) * s2) * T
        kap = 2.0 * b / s2 + (2.0 * g - 1.0)
        d = -(math.log(S / H) + (b + (g - 0.5) * s2) * T) / s
        return lam, kap, d, d - 2.0 * lnIS / s

    # alpha S^beta - alpha phi(beta, I, I) = (I-K)(S/I)^beta [1 - e^lam (N(d) - (I/S)^kap N(dd))]
    # (lam_beta ~ 0 because beta is a root of the characteristic equation)
    lam, kap, d, dd = pieces(beta, I)
    t_beta = (I - K) * (
        math.exp(-beta * lnIS) * (-math.expm1(lam) + math.exp(lam) * _N(-d))
        + math.exp(lam + (kap - beta) * lnIS + _logN(dd))
    )

    def phi(g, H, ln_pre):  # ln_pre = g ln S for g in {0, 1}
        lam, kap, d, dd = pieces(g, H)
        return (math.exp(lam + ln_pre + _logN(d))
                - math.exp(lam + ln_pre + kap * lnIS + _logN(dd)))

    return (t_beta + phi(1.0, I, lnS) - phi(1.0, K, lnS)
            - K * phi(0.0, I, 0.0) + K * phi(0.0, K, 0.0))


def _bjs_call_core(S, K, T, r, q, sigma):
    """(value, trigger I, solver, status) for S, T, sigma > 0."""
    if _call_gate(r, q):
        return _bsm(S, K, T, r, q, sigma, True), math.inf, "gate_european", "ok"
    if _call_band(r, q):
        return math.nan, math.nan, "none", "band_regime"
    b = r - q
    s2 = sigma * sigma
    s = sigma * math.sqrt(T)
    a = 0.5 - b / s2
    c = 2.0 * r / s2
    disc2 = a * a + c
    if not disc2 >= 0.0:  # cannot happen for q >= 0, i.e. for every supported non-gated call
        return math.nan, math.nan, "none", "no_boundary_root"
    disc = math.sqrt(disc2)
    beta = a + disc if a >= 0.0 else c / (disc - a)
    b_inf = beta / (beta - 1.0) * K if beta > 1.0 + _BETA_EPS else math.inf
    b0 = max(K, (r / q) * K) if q > 0.0 else K
    drift_term = b * T + 2.0 * s
    eu = _bsm(S, K, T, r, q, sigma, True)
    if not b_inf > b0:
        # B_inf -> B0 as sigma -> 0 (beta -> r/b for b > 0; beta -> inf for b <= 0) and at tiny
        # sigma it rounds to (or just below) B0, where h(T) divides by zero. The h(T) trigger
        # lies in [B0, B_inf], so its limit is I = B0.
        solver, trig = "h_trigger", b0
    elif drift_term > 0.0:
        solver = "h_trigger"
        if math.isinf(b_inf):   # limit of (B_inf - B0)(1 - e^{h(T)}) as B_inf -> inf
            trig = b0 + drift_term * K * K / b0
        else:
            h_t = -drift_term * K * K / ((b_inf - b0) * b0)
            trig = b0 + (b_inf - b0) * (-math.expm1(h_t))
    else:                       # h(T) >= 0 would put the trigger at or below B0 = K
        solver, trig = "perpetual", b_inf
    if trig == math.inf:        # perpetual boundary at infinity: never exercise early
        return max(eu, S - K), math.inf, solver, "ok"
    if not (math.isfinite(trig) and trig > K):
        # B_inf = K beta/(beta - 1) rounds to K once beta > 2^53 (tiny sigma, b <= 0): the
        # trigger is K to resolution, "exercise at the first hit of K" is worth max(EU, S - K)
        # and the true premium is O(sigma^2 T) K, below resolution.
        if beta >= 1.0 + 1.0 / _NEGLIGIBLE:
            return max(eu, S - K), K, "below_resolution", "ok"
        return math.nan, math.nan, "none", "no_boundary_root"
    if S >= trig:
        return max(S - K, eu), trig, solver, "ok"
    v = _bjs_flat_value(S, K, T, r, b, sigma, trig, beta)
    return max(v, eu, S - K), trig, solver, "ok"


def _bjs_put_core(S, K, T, r, q, sigma):
    """P(S, K, T, r, q) = C(K, S, T, q, r); the call trigger I maps to S** = K S / I."""
    v, trig, solver, status = _bjs_call_core(K, S, T, q, r, sigma)
    if math.isnan(trig):
        bnd = math.nan
    elif math.isinf(trig):
        bnd = 0.0
    else:
        bnd = K * S / trig
    return v, bnd, solver, status


# ---------------------------------------------------------------------------
# Bjerksund & Stensland (2002, two-step flat boundary) — closed-form lower bound
# ---------------------------------------------------------------------------

_T1_FRACTION = 0.5 * (math.sqrt(5.0) - 1.0)    # t1 = (sqrt(5) - 1)/2 T (golden-ratio split)
_RHO_T1 = math.sqrt(_T1_FRACTION)              # corr(W_t1, W_T) = sqrt(t1/T)
_LOG_SQRT2PI = 0.5 * math.log(2.0 * math.pi)
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_SQRT2 = math.sqrt(2.0)
_GL_X, _GL_W = np.polynomial.legendre.leggauss(24)   # composite rule: 8 panels x 24 nodes
_N_PANEL = 8
_WIN = 13.0          # half-window around an interior mode: integrand <= e^{-84.5} beyond it
_WIN_SLOPE = 45.0    # window at a boundary mode with slope -m: e^{-m t} <= e^{-45} beyond 45/m


def _mills(y):
    """Inverse Mills ratio pdf(y)/N(y), elementwise; erfcx form for y < 0 (no underflow)."""
    neg = y < 0.0
    yn = np.where(neg, y, 0.0)
    yp = np.where(neg, 0.0, y)
    lam_neg = _SQRT_2_OVER_PI / erfcx(-yn / _SQRT2)
    lam_pos = np.exp(-0.5 * yp * yp - _LOG_SQRT2PI - log_ndtr(yp))
    return np.where(neg, lam_neg, lam_pos)


def _log_ndtr_shift(y, dlt):
    """log N(y + dlt) - log N(y) elementwise, without cancelling two huge negatives: for
    y, y + dlt < 0, log N(z) = -z^2/2 + log(erfcx(-z/sqrt 2)/2) and the quadratic parts are
    differenced analytically."""
    y1 = y + dlt
    both = (y < 0.0) & (y1 < 0.0)
    yb, y1b = np.where(both, y, -1.0), np.where(both, y1, -1.0)
    tail = (-(yb * dlt + 0.5 * dlt * dlt)
            + np.log(erfcx(-y1b / _SQRT2)) - np.log(erfcx(-yb / _SQRT2)))
    yo, y1o = np.where(both, 0.0, y), np.where(both, 0.0, y1)
    return np.where(both, tail, log_ndtr(y1o) - log_ndtr(yo))


def _log_bvn_lower(a, b, rho):
    """log M(a, b; rho) for arrays with a <= b and a < 0.

    M = int_{-inf}^{a} pdf(x) N((b - rho x)/s) dx, s = sqrt(1 - rho^2). With x = a - t the
    log-integrand is g(a) + G(t), G(t) = a t - t^2/2 + log N(y_a + c t) - log N(y_a),
    y_a = (b - rho a)/s, c = rho/s. G is concave with G'' in [-1 - c^2, -1]; its mode t* on
    [0, inf) comes from a safeguarded Newton iteration on G' (bracket [0, G'(0)]), and the
    integral is a composite Gauss-Legendre rule on [max(0, t* - 13), t* + 13] (interior mode)
    or [0, min(13, 45/m)] (mode at t = 0 with G'(0) = -m), summed in log space."""
    s = math.sqrt(1.0 - rho * rho)
    c = rho / s
    ya = (b - rho * a) / s
    g0 = -0.5 * a * a - _LOG_SQRT2PI + log_ndtr(ya)

    def dG(t):
        return a - t + c * _mills(ya + c * t)

    def d2G(t):
        y = ya + c * t
        lam = _mills(y)
        return -1.0 - c * c * lam * (y + lam)

    d0 = dG(np.zeros_like(a))
    interior = d0 > 0.0
    t = np.zeros_like(a)
    if np.any(interior):
        lo = np.zeros_like(a)
        hi = np.where(interior, d0, 0.0)     # G'' <= -1 gives G'(G'(0)) <= 0
        t = 0.5 * hi
        for _ in range(100):
            gp = dG(t)
            lo = np.where(gp > 0.0, t, lo)
            hi = np.where(gp > 0.0, hi, t)
            tn = t - gp / d2G(t)
            tn = np.where((tn > lo) & (tn < hi), tn, 0.5 * (lo + hi))
            done = np.all(np.abs(tn - t) <= 1e-13 * (1.0 + np.abs(t)))
            t = tn
            if done:
                break
        t = np.where(interior, t, 0.0)
    m = np.maximum(-d0, 0.0)
    edge = np.where(m > _WIN_SLOPE / _WIN, _WIN_SLOPE / np.maximum(m, 1e-300), _WIN)
    lo_t = np.where(interior, np.maximum(0.0, t - _WIN), 0.0)
    hi_t = np.where(interior, t + _WIN, edge)
    width = (hi_t - lo_t) / _N_PANEL
    centers = lo_t[:, None] + (np.arange(_N_PANEL) + 0.5) * width[:, None]       # (n, P)
    half = 0.5 * width[:, None, None]
    nodes = (centers[:, :, None] + half * _GL_X).reshape(a.size, -1)
    wts = np.broadcast_to(half * _GL_W, (a.size, _N_PANEL, _GL_X.size)).reshape(a.size, -1)
    G = a[:, None] * nodes - 0.5 * nodes * nodes + _log_ndtr_shift(ya[:, None], c * nodes)
    gmax = np.max(G, axis=1)
    return g0 + gmax + np.log(np.sum(wts * np.exp(G - gmax[:, None]), axis=1))


def _log_bvn(a, b, rho):
    """log of the standard bivariate normal CDF M(a, b; rho) over 1-d arrays of finite a, b
    (scalar |rho| < 1). Anchored log-space quadrature on the smaller argument; when both are
    >= 0, M >= 1/4 + asin(rho)/(2 pi) and the complement 1 - N(-a) - N(-b) + M(-a, -b; rho) is
    accurate in absolute (hence relative) terms."""
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    pos = lo >= 0.0
    out = np.empty(lo.shape)
    if np.any(~pos):
        out[~pos] = _log_bvn_lower(lo[~pos], hi[~pos], rho)
    if np.any(pos):
        lp, hp = lo[pos], hi[pos]
        comp = np.exp(_log_bvn_lower(-hp, -lp, rho))
        out[pos] = np.log1p(comp - (ndtr(-lp) + ndtr(-hp)))
    return out


def bvn_cdf(a, b, rho):
    """Standard bivariate normal CDF P(X <= a, Y <= b) with corr(X, Y) = rho, elementwise.

    Finite a, b (broadcast together) and |rho| <= 0.95 (the BjS-2002 psi function needs
    rho = +/- sqrt(t1/T) = +/- 0.786; rho a scalar or size-1 array); ValueError otherwise, also
    for None or non-numeric input (D-inf input policy). Evaluated in log space by a
    Gauss-Legendre rule on the conditional representation, so deep-tail values keep their
    relative accuracy (validated against scipy.stats.multivariate_normal and Owen's T)."""
    rho_arr = as_float_array(rho, "rho")
    if rho_arr.size != 1:
        raise ValueError(f"rho must be a scalar (or a size-1 array), got shape {rho_arr.shape}")
    rho = float(rho_arr.reshape(()))
    if not abs(rho) <= 0.95:
        raise ValueError(f"rho must satisfy |rho| <= 0.95, got {rho!r}")
    a, b = np.broadcast_arrays(as_float_array(a, "a"), as_float_array(b, "b"))
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("a and b must be finite")
    out = np.exp(_log_bvn(a.ravel(), b.ravel(), rho)).reshape(a.shape)
    return float(out) if out.ndim == 0 else out


def _bjs_trigger(K, tau, b, sigma, b_inf, b0):
    """Flat trigger I(tau) = B0 + (B_inf - B0)(1 - e^{h(tau)}),
    h(tau) = -(b tau + 2 sigma sqrt(tau)) K^2/((B_inf - B0) B0), with the 1993 core's degenerate
    cases: B_inf <= B0 (tiny sigma) -> B0; B_inf = inf -> B0 + (b tau + 2 sigma sqrt tau) K^2/B0;
    b tau + 2 sigma sqrt(tau) <= 0 -> perpetual B_inf. Returns (trigger, solver)."""
    drift_term = b * tau + 2.0 * (sigma * math.sqrt(tau))   # rounded as in the 1993 core
    if not b_inf > b0:
        return b0, "h_trigger"
    if drift_term > 0.0:
        if math.isinf(b_inf):
            return b0 + drift_term * K * K / b0, "h_trigger"
        h_t = -drift_term * K * K / ((b_inf - b0) * b0)
        return b0 + (b_inf - b0) * (-math.expm1(h_t)), "h_trigger"
    return b_inf, "perpetual"


def _bjs2002_value(S, K, T, r, b, sigma, I1, I2, beta):
    """Value of "exercise at the first hit of I2 on [0, t1], of I1 on [t1, T]" (K <= I1 <= I2,
    S < I2), Bjerksund & Stensland (2002) / Haug §3.2.2, every term in log space."""
    s2 = sigma * sigma
    t1 = _T1_FRACTION * T
    s1, sT = sigma * math.sqrt(t1), sigma * math.sqrt(T)
    lnS = math.log(S)
    l2s = math.log(I2 / S)            # > 0
    l1s = math.log(I1 / S)            # <= 0 when I1 <= S < I2
    l12 = math.log(I1 / I2)           # <= 0

    def lam_kap(g):
        return -r + g * b + 0.5 * g * (g - 1.0) * s2, 2.0 * b / s2 + (2.0 * g - 1.0)

    def phi_t1(g, H, ln_pre):
        """coef * phi(S, t1, g, H, I2), with ln_pre = ln(coef) + g ln S."""
        lam, kap = lam_kap(g)
        d = -(math.log(S / H) + (b + (g - 0.5) * s2) * t1) / s1
        dd = d - 2.0 * l2s / s1
        return (math.exp(lam * t1 + ln_pre + _logN(d))
                - math.exp(lam * t1 + ln_pre + kap * l2s + _logN(dd)))

    # alpha2 S^beta - alpha2 phi(S, t1, beta, I2, I2), alpha2 = (I2 - K) I2^-beta
    # = (I2 - K)(S/I2)^beta [1 - e^lam (N(d) - (I2/S)^kap N(dd))]; lam_beta ~ 0
    lam_b, kap_b = lam_kap(beta)
    d = -(-l2s + (b + (beta - 0.5) * s2) * t1) / s1
    dd = d - 2.0 * l2s / s1
    v = (I2 - K) * (math.exp(-beta * l2s) * (-math.expm1(lam_b * t1)
                                            + math.exp(lam_b * t1) * _N(-d))
                    + math.exp(lam_b * t1 + (kap_b - beta) * l2s + _logN(dd)))
    v += phi_t1(1.0, I2, lnS) - phi_t1(1.0, I1, lnS)
    v += K * (phi_t1(0.0, I1, 0.0) - phi_t1(0.0, I2, 0.0))

    # psi(S, T, g, H, I2, I1, t1) terms: (gamma, H, coefficient sign, ln(|coef|) + gamma ln S)
    psi_terms = [(1.0, I1, 1.0, lnS), (1.0, K, -1.0, lnS),
                 (0.0, I1, -K, 0.0), (0.0, K, K, 0.0)]
    if I1 > K:                                      # alpha1 = 0 when I1 = K
        ln_a1 = math.log(I1 - K) - beta * l1s       # ln(alpha1 S^beta)
        v += phi_t1(beta, I1, ln_a1)
        psi_terms.append((beta, I1, -1.0, ln_a1))
    y2 = l2s - l12                                  # ln(I2^2/(S I1))
    rows_a, rows_b, meta = [], [], []
    for g, H, coef, ln_pre in psi_terms:
        lam, kap = lam_kap(g)
        mu = b + (g - 0.5) * s2
        lsh = math.log(S / H)
        rows_a.extend(((l1s - mu * t1) / s1, -(y2 + mu * t1) / s1,
                       (l1s + mu * t1) / s1, -(y2 - mu * t1) / s1))           # -e1..-e4
        rows_b.extend((-(lsh + mu * T) / sT, -(2.0 * l2s + lsh + mu * T) / sT,
                       -(2.0 * l1s + lsh + mu * T) / sT, -(lsh + 2.0 * l12 + mu * T) / sT))
        meta.append((coef, lam * T + ln_pre, (0.0, kap * l2s, kap * l1s, kap * l12)))
    a_arr, b_arr = np.array(rows_a), np.array(rows_b)
    plus = np.tile([True, True, False, False], len(meta))    # +rho for terms 1-2, -rho for 3-4
    lm = np.empty(a_arr.size)
    lm[plus] = _log_bvn(a_arr[plus], b_arr[plus], _RHO_T1)
    lm[~plus] = _log_bvn(a_arr[~plus], b_arr[~plus], -_RHO_T1)
    signs = (1.0, -1.0, -1.0, 1.0)
    for j, (coef, base, pref) in enumerate(meta):
        v += coef * sum(signs[i] * math.exp(base + pref[i] + float(lm[4 * j + i]))
                        for i in range(4))
    return v


def _bjs2002_call_core(S, K, T, r, q, sigma):
    """(value, trigger on [0, t1], solver, status, trigger on [t1, T]) for S, T, sigma > 0."""
    if _call_gate(r, q):
        return _bsm(S, K, T, r, q, sigma, True), math.inf, "gate_european", "ok", math.inf
    if _call_band(r, q):
        return math.nan, math.nan, "none", "band_regime", math.nan
    b = r - q
    s2 = sigma * sigma
    a = 0.5 - b / s2
    c = 2.0 * r / s2
    disc2 = a * a + c
    if not disc2 >= 0.0:  # cannot happen for q >= 0, i.e. for every supported non-gated call
        return math.nan, math.nan, "none", "no_boundary_root", math.nan
    disc = math.sqrt(disc2)
    beta = a + disc if a >= 0.0 else c / (disc - a)
    b_inf = beta / (beta - 1.0) * K if beta > 1.0 + _BETA_EPS else math.inf
    b0 = max(K, (r / q) * K) if q > 0.0 else K
    eu = _bsm(S, K, T, r, q, sigma, True)
    trig2, solver = _bjs_trigger(K, T, b, sigma, b_inf, b0)
    trig1, _ = _bjs_trigger(K, _T1_FRACTION * T, b, sigma, b_inf, b0)
    if math.isinf(trig1):           # B_inf = inf and both drift terms <= 0: never exercise early
        return max(eu, S - K), math.inf, solver, "ok", math.inf
    if math.isinf(trig2) or trig1 > trig2:
        # (a) beta = 1 (B_inf = inf) and b T + 2 sigma sqrt T <= 0 < b t1 + 2 sigma sqrt t1: no
        #     finite trigger on [0, t1];
        # (b) b < 0 and T > ~(1.12 sigma/b)^2: b tau + 2 sigma sqrt(tau) decreases on [t1, T], so
        #     I(t1) > I(T) and the two-step formula's premise I1 <= I2 fails (its reflection terms
        #     need H <= I). Use the flat trigger I1 on all of [0, T]: a feasible strategy, so still
        #     a lower bound (S=K=100, T=4.5, r=3%, q=12%, sigma=10% call: 1.8974 vs LR 1.9462;
        #     flat I2, i.e. BjS-1993, 1.1880; the raw formula with I1 > I2, 1.1901).
        trig2, solver = trig1, "flat_t1"
    if not (math.isfinite(trig2) and trig2 > K):
        # trigger rounds to K (beta > 2^53, tiny sigma): see the 1993 core
        if beta >= 1.0 + 1.0 / _NEGLIGIBLE:
            return max(eu, S - K), K, "below_resolution", "ok", K
        return math.nan, math.nan, "none", "no_boundary_root", math.nan
    trig1 = max(trig1, K)
    if S >= trig2:
        return max(S - K, eu), trig2, solver, "ok", trig1
    if trig1 == trig2:              # one flat trigger: the two-step value reduces to 1993's
        v = _bjs_flat_value(S, K, T, r, b, sigma, trig2, beta)
    else:
        v = _bjs2002_value(S, K, T, r, b, sigma, trig1, trig2, beta)
    if not (math.isfinite(v) and v <= S * max(1.0, math.exp(-q * T)) * (1.0 + 1e-12)):
        # not resolvable in floating point (not seen on the stress grids): the flat trigger I2
        # is also a feasible strategy, so the fallback keeps the lower-bound property
        v = _bjs_flat_value(S, K, T, r, b, sigma, trig2, beta)
        solver = "flat_fallback"
    return max(v, eu, S - K), trig2, solver, "ok", trig1


def _bjs2002_put_core(S, K, T, r, q, sigma):
    """P(S, K, T, r, q) = C(K, S, T, q, r); each call trigger I maps to S** = K S / I."""
    v, trig2, solver, status, trig1 = _bjs2002_call_core(K, S, T, q, r, sigma)

    def to_spot(trig):
        if math.isnan(trig):
            return math.nan
        return 0.0 if math.isinf(trig) else K * S / trig
    return v, to_spot(trig2), solver, status, to_spot(trig1)


_CORES = {
    ("baw", "call"): _baw_call_core,
    ("baw", "put"): _baw_put_core,
    ("bjs", "call"): _bjs_call_core,
    ("bjs", "put"): _bjs_put_core,
    ("bjs2002", "call"): _bjs2002_call_core,
    ("bjs2002", "put"): _bjs2002_put_core,
}
_METHODS = ("baw", "bjs", "bjs2002")


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

def _as_scalar(x, name):
    a = as_float_array(x, name)
    if a.size != 1:
        raise ValueError(f"{name} must be a scalar (only K may be an array)")
    return float(a.reshape(()))


def _price_flat(S, K, T, r, sigma, q, right, method):
    call = right == "call"
    n = K.size
    px = np.full(n, np.nan)
    bnd = np.full(n, np.nan)
    late = np.full(n, np.nan)      # bjs2002: trigger in force on [t1, T] (spot units)
    solver = np.full(n, "none", dtype=object)
    status = np.full(n, "ok", dtype=object)
    if not all(math.isfinite(x) for x in (S, T, r, sigma, q)):
        status[:] = "nonfinite_input"
        return px, bnd, solver, status, late
    core = _CORES[(method, right)]
    det = T == 0.0 or S == 0.0 or sigma * math.sqrt(T) <= _DET_TOL
    for i, k in enumerate(K):
        k = float(k)
        if not math.isfinite(k):
            status[i] = "nonfinite_input"
        elif det:
            px[i], solver[i] = _deterministic(S, k, T, r, q, call), "deterministic"
        else:
            try:
                out = core(S, k, T, r, q, sigma)
                px[i], bnd[i], solver[i], status[i] = out[:4]
                if len(out) > 4:
                    late[i] = out[4]
            except (ArithmeticError, ValueError, RuntimeError):
                px[i], bnd[i] = math.nan, math.nan
                solver[i], status[i] = "none", "numerical_failure"
    return px, bnd, solver, status, late


def price(
    S,
    K,
    T,
    r,
    sigma,
    q=0.0,
    right: str = "call",
    method: str = "baw",
    greeks: bool = False,
) -> PricingResult:
    """American option approximation; ``method`` is ``'baw'``, ``'bjs'`` (1993 flat boundary) or
    ``'bjs2002'`` (two-step flat boundary, Bjerksund & Stensland 2002).

    Scalar S, T, r, sigma, q; scalar or array K. Raises ValueError for an unknown ``right`` /
    ``method``, for S < 0, K <= 0, T < 0, sigma < 0, for None / non-numeric input and for +/-inf
    in any numeric input (naming the argument). NaN inputs give NaN prices and, with
    ``greeks=True``, NaN Greeks (``status = "nonfinite_input"``), without raising or warning.
    Return shapes follow owner decision R1 (floats for all-0-d inputs, else arrays of the
    broadcast shape); ``measure = "Q"``, ``model_id = method``. Greeks (opt-in): payoff limits
    at T = 0, envelope-theorem Greeks on the deterministic path (S = 0, sigma sqrt(T) <= 1e-10), the BSM closed form in exactly-European
    cells, finite differences otherwise (one-sided where a leg leaves the regime); see the module
    docstring for steps, units and conventions. ``method='bjs2002'`` adds
    ``diagnostics["exercise_boundary_late"]``, the trigger in force on [t1, T] (spot units);
    ``exercise_boundary`` is then the trigger in force on [0, t1].
    """
    check_right(right)
    if method not in _METHODS:
        raise ValueError(f"method must be 'baw', 'bjs' or 'bjs2002', got {method!r}")
    scalar = all_scalar(S, K, T, r, sigma, q)
    shape = np.broadcast_shapes(*(np.shape(x) for x in (S, K, T, r, sigma, q)))
    K = np.atleast_1d(as_float_array(K, "K"))
    S, T, r, sigma, q = (_as_scalar(x, n) for x, n in
                         ((S, "S"), (T, "T"), (r, "r"), (sigma, "sigma"), (q, "q")))
    check_lognormal_inputs(S=S, K=K, T=T, sigma=sigma, r=r, q=q)

    px, bnd, solver, status, late = _price_flat(S, K.ravel(), T, r, sigma, q, right, method)
    px = px.reshape(K.shape)

    gv, g_notes, g_warns = (_greeks(S, K, T, r, sigma, q, right, method, px) if greeks
                            else (None, [], []))

    notes = []
    if np.any(status == "band_regime"):
        notes.append("band regime (call r < q < 0 / put q < r < 0): the exercise region is a "
                     "bounded set inside K < S < (r/q) K (put: (r/q) K < S < K) that the "
                     "approximation cannot represent; use a lattice")
    if np.any(status == "no_boundary_root"):
        notes.append("no sign change of the value-matching residual in the expanded bracket")
    if np.any(status == "numerical_failure"):
        notes.append("floating-point failure inside the boundary solve")
    if np.any(solver == "below_resolution"):
        notes.append("early-exercise premium below resolution (tiny sigma*sqrt(T)): value = "
                     "max(European, intrinsic), boundary reported at K")
    notes.extend(g_notes)
    diag = {
        "model": f"approx_{method}",
        "measure": "Q",
        "exercise_boundary": _cells(bnd.reshape(K.shape), shape),
        "boundary_solver": _cells(solver.reshape(K.shape).astype(str), shape),
        "status": _cells(status.reshape(K.shape).astype(str), shape),
        "notes": notes,
    }
    if method == "bjs2002":
        diag["exercise_boundary_late"] = _cells(late.reshape(K.shape), shape)
        if np.any(solver == "flat_fallback"):
            notes.append("bjs2002: two-step value not resolvable in floating point; the 1993 "
                         "flat-trigger value (also a lower bound) is used")
    if g_warns:
        diag["warnings"] = g_warns
    res = PricingResult(px, gv, diagnostics=diag, measure="Q", model_id=method)
    return finalize(res, scalar, shape=shape,
                    diagnostics_keys=("exercise_boundary", "boundary_solver", "status",
                                      "exercise_boundary_late"))


def _cells(a: np.ndarray, shape: tuple) -> np.ndarray:
    """A per-strike diagnostics array broadcast (as an independent copy) to the result shape
    (array mode); left as is for all-scalar inputs (``finalize`` turns it into a scalar)."""
    if shape == () or a.shape == shape:
        return a
    return np.array(np.broadcast_to(a, shape))


# ---------------------------------------------------------------------------
# Greeks
# ---------------------------------------------------------------------------

_GREEK_NAMES = ("delta", "gamma", "vega", "theta", "rho")
_PHI0 = 1.0 / _SQRT2PI
_TIE_REL = 8.0 * float(np.finfo(float).eps)   # relative tie tolerance between exercise dates
_KINK_SLOPE = 1e-12   # delta jump below which a tie is not reported as a Dirac gamma


def _payoff_greeks(S, K, r, q, sigma, call):
    """T = 0: payoff limits (arrays over finite K). theta is the American T -> 0+ limit:
    min(w (q S - r K), 0) in the money (0 when exercising now beats the European drift), 0 out
    of the money; at S = K it diverges for sigma > 0 (NaN) and is min(w K (q - r), 0) at
    sigma = 0. Returns (greeks dict, at-the-strike mask)."""
    w = 1.0 if call else -1.0
    at = S == K
    itm = (w * (S - K) > 0.0).astype(float)
    theta = np.minimum(w * (q * S - r * K), 0.0) * itm
    theta = np.where(at, np.nan if sigma > 0.0 else np.minimum(w * K * (q - r), 0.0), theta)
    # On the strike: 1/2 (a kink) unless sigma = 0 and waiting is strictly better than exercising
    # now (w (r - q) > 0), where the T -> 0+ limit of the deterministic delta w e^{-qT} is w.
    at_ind = 1.0 if (sigma == 0.0 and w * (r - q) > 0.0) else 0.5
    zero = np.zeros_like(K)
    kink = at & (at_ind == 0.5)                  # S = K is a genuine kink: Dirac gamma (R2)
    g = dict(delta=w * np.where(at, at_ind, itm) + 0.0, gamma=np.where(kink, np.nan, zero),
             vega=zero.copy(), theta=theta + 0.0, rho=zero.copy())
    return g, kink


def _det_greeks_one(S, K, T, r, q, call):
    """Greeks of the deterministic value V = max(0, max_{t in [0,T]} g(t)),
    g(t) = w (S e^{-qt} - K e^{-rt}) (sigma -> 0, and S = 0), by the envelope theorem.

    At a tie between active pieces (a kink in S, r or T) delta, theta and rho are the average of
    the one-sided derivatives (the half convention; at S = 0 the right derivative in S). gamma is
    w q e^{-q t*}/(S (r - q)) when the optimum is the interior stationary date t* = t_c(S) (it
    moves with S: dt_c/dS = -1/(S (r - q))), 0 at t* in {0, T} and at a kink (a Dirac mass);
    vega is the sigma -> 0+ limit: S e^{-qT} sqrt(T) phi(0) at a forward-ATM kink
    (g(T) = 0 = V), else 0. Returns (delta, gamma, vega, theta, rho, kink)."""
    w = 1.0 if call else -1.0
    cands = [0.0, T]
    if S > 0.0 and r != q and r * q > 0.0:
        t = math.log((r * K) / (q * S)) / (r - q)   # stationary point of S e^{-qt} - K e^{-rt}
        if 0.0 < t < T:
            cands.append(t)
    eq = [math.exp(-q * t) for t in cands]
    er = [math.exp(-r * t) for t in cands]
    g = [w * (S * a - K * c) for a, c in zip(eq, er)]
    f = max(0.0, max(g))
    tol = _TIE_REL * (S * max(1.0, eq[1]) + K * max(1.0, er[1]))
    act = [i for i, gi in enumerate(g) if f - gi <= tol]
    zero_act = f <= tol
    d_s = [w * eq[i] for i in act] + ([0.0] if zero_act else [])
    d_r = [w * cands[i] * K * er[i] for i in act] + ([0.0] if zero_act else [])
    n_act = len(d_s)
    delta = max(d_s) if S == 0.0 else 0.5 * (max(d_s) + min(d_s))
    rho = 0.5 * (max(d_r) + min(d_r))
    if 1 in act:                                     # t = T is an optimal exercise date
        g_t = w * (-q * S * eq[1] + r * K * er[1])   # dg/dT
        right_t, left_t = max(g_t, 0.0), (g_t if n_act == 1 else 0.0)
        theta = -0.5 * (right_t + left_t)            # theta = -dV/dT
    else:
        theta = 0.0
    vega = S * eq[1] * math.sqrt(T) * _PHI0 if (zero_act and 1 in act) else 0.0
    gamma = w * q * eq[2] / (S * (r - q)) if (n_act == 1 and act == [2]) else 0.0
    if S > 0.0 and max(d_s) - min(d_s) > _KINK_SLOPE:
        gamma = math.nan                             # delta jumps at a kink in S: Dirac (R2)
    return delta + 0.0, gamma + 0.0, vega, theta + 0.0, rho + 0.0, n_act > 1


def _bsm_greeks(S, K, T, r, q, sigma, call):
    """Generalized BSM Greeks over an array of finite K (S, T, sigma > 0)."""
    w = 1.0 if call else -1.0
    sq = math.sqrt(T)
    v = sigma * sq
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / v
    d2 = d1 - v
    eq, er = math.exp(-q * T), math.exp(-r * T)
    nd1, nd2 = ndtr(w * d1), ndtr(w * d2)
    pdf = np.exp(-0.5 * d1 * d1) * _PHI0
    return dict(
        delta=w * eq * nd1,
        gamma=eq * pdf / (S * v),
        vega=S * eq * pdf * sq,
        theta=-S * eq * pdf * sigma / (2.0 * sq) + w * (q * S * eq * nd1 - r * K * er * nd2),
        rho=w * K * T * er * nd2,
    )


def _stencil(f, x, h, f0, valid):
    """First and second derivative of f (array-valued) at x, step h, divided by the offsets
    actually taken. Central where both legs are valid and finite; elsewhere a one-sided
    three-point stencil on whichever side is (forward first). ``valid(y)`` says whether a leg at
    y stays in the regime of x (e.g. above the deterministic threshold). Returns
    (d1, d2, one_sided mask)."""
    nan = np.full(f0.shape, np.nan)
    xu, xd = x + h, x - h
    fu = f(xu)
    fd = f(xd) if valid(xd) else nan
    hu, hd = xu - x, x - xd
    with np.errstate(invalid="ignore"):
        d1 = (fu - fd) / (xu - xd)
        d2 = 2.0 * (hd * fu - (hu + hd) * f0 + hu * fd) / (hu * hd * (hu + hd))
    need = np.isfinite(f0) & ~(np.isfinite(d1) & np.isfinite(d2))
    one = np.zeros(f0.shape, dtype=bool)
    for sgn, f1 in ((1.0, fu), (-1.0, fd)):
        if not need.any():
            break
        x1, x2 = x + sgn * h, x + sgn * 2.0 * h
        if not (valid(x1) and valid(x2)):
            continue
        f2 = f(x2)
        a, b = x1 - x, x2 - x     # signed offsets; parabola through (0, f0), (a, f1), (b, f2)
        with np.errstate(invalid="ignore"):
            o1 = -(a + b) / (a * b) * f0 + b / (a * (b - a)) * f1 - a / (b * (b - a)) * f2
            o2 = 2.0 * (f0 / (a * b) - f1 / (a * (b - a)) + f2 / (b * (b - a)))
        ok = need & np.isfinite(o1) & np.isfinite(o2)
        d1, d2 = np.where(ok, o1, d1), np.where(ok, o2, d2)
        one |= ok
        need &= ~ok
    return d1, d2, one


def _greeks(S, K, T, r, sigma, q, right, method, px):
    """(GreekVector shaped like K, notes, warnings). See the module docstring, "Greeks"."""
    call = right == "call"
    shape = K.shape
    kf = K.ravel()
    p0 = np.asarray(px, dtype=float).ravel()
    out = {g: np.full(kf.size, np.nan) for g in _GREEK_NAMES}
    notes: list = []
    warns: list = []

    def done():
        return GreekVector(**{g: out[g].reshape(shape) for g in _GREEK_NAMES}), notes, warns

    if not all(math.isfinite(x) for x in (S, T, r, sigma, q)):
        return done()                                # status "nonfinite_input": NaN Greeks
    ok = np.isfinite(kf) & np.isfinite(p0)           # NaN price (band, failure, bad K): NaN
    if not ok.any():
        return done()
    k_ok = kf[ok]

    if T == 0.0:
        g, at = _payoff_greeks(S, k_ok, r, q, sigma, call)
        for name in _GREEK_NAMES:
            out[name][ok] = g[name]
        if np.any(at):
            warns.append("T=0 at S=K: delta uses the half convention, gamma (a Dirac mass) is "
                         "NaN, theta diverges and is NaN (finite T->0+ limit "
                         "min(w K (q - r), 0) when sigma = 0)")
        return done()

    if S == 0.0 or sigma * math.sqrt(T) <= _DET_TOL:
        kink = False
        rows = []
        for k in k_ok:
            try:
                rows.append(_det_greeks_one(S, float(k), T, r, q, call))
            except (ArithmeticError, ValueError):
                rows.append((math.nan,) * 5 + (False,))
        arr = np.array([row[:5] for row in rows], dtype=float).reshape(-1, 5)
        for j, name in enumerate(_GREEK_NAMES):
            out[name][ok] = arr[:, j]
        kink = any(row[5] for row in rows)
        if kink:
            warns.append("deterministic limit (sigma*sqrt(T) <= 1e-10 or S = 0) at a kink (a tie "
                         "between exercise dates or with not exercising): delta/theta/rho use the "
                         "half convention; gamma is NaN where the one-sided deltas differ (a "
                         "Dirac mass in S), else the one-sided value")
        return done()

    if (_call_gate(r, q) if call else _call_gate(q, r)):
        g = _bsm_greeks(S, k_ok, T, r, q, sigma, call)  # exactly European: closed form
        for name in _GREEK_NAMES:
            out[name][ok] = g[name]
        return done()

    def rev(S_=S, T_=T, r_=r, sig_=sigma):
        res = price(S_, K, T_, r_, sig_, q, right, method)
        return np.asarray(res.price, dtype=float).reshape(-1)

    sqt = math.sqrt(T)
    delta, gamma, one_s = _stencil(lambda y: rev(S_=y), S, 1e-4 * S, p0, lambda y: y > 0.0)
    vega, _, one_v = _stencil(lambda y: rev(sig_=y), sigma, max(1e-4, 1e-3 * sigma), p0,
                              lambda y: y > 0.0 and y * sqt > _DET_TOL)
    h_t = min(max(1e-4, 1e-3 * T), 0.01 * T)        # ERRATA MS-27: h_T <= 0.01 T, central
    dvdt, _, one_t = _stencil(lambda y: rev(T_=y), T, h_t, p0,
                              lambda y: y > 0.0 and sigma * math.sqrt(y) > _DET_TOL)
    rho, _, one_r = _stencil(lambda y: rev(r_=y), r, 1e-4, p0, lambda y: True)
    vals = dict(delta=delta, gamma=gamma, vega=vega, theta=-dvdt, rho=rho)  # theta = -dV/dT
    for name in _GREEK_NAMES:
        out[name][ok] = vals[name][ok]
    used = [n for n, m in (("delta/gamma", one_s), ("vega", one_v), ("theta", one_t),
                           ("rho", one_r)) if np.any(m[ok])]
    if used:
        notes.append("greeks: one-sided three-point stencil for " + ", ".join(used) + " where a "
                     "central bump leg left the supported region (band regime, sigma*sqrt(T) <= "
                     "1e-10 or a failed solve)")
    if any(np.any(~np.isfinite(out[n][ok])) for n in _GREEK_NAMES):
        notes.append("greeks: NaN where no valid stencil exists around a finite price")
    return done()
