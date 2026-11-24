"""Internal utilities shared across dlab (not public API).

compat    — version-stable numerics and lazy optional-dependency imports.
validate  — input policy (domain, None, D-inf) and the clipped central-difference bump helper.
arrays    — the R1 return-shape rule (all_scalar, as_float_array, to_output, finalize).
rng       — seeded generators for stochastic functions (R3: DEFAULT_SEED, make_rng).
"""
