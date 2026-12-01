from . import (
    approximations,
    binomial,
    black_scholes,
    finite_difference,
    heston,
    merton,
    monte_carlo,
)
# Phase 5 (contract §11, gate G10): appended after the Phase 1-4 engines, never reordered.
from . import paths, perpetuals, barriers, exercise  # noqa: E402,I001
# Phase 8 (contract §1.2, gate G0): the Bachelier normal-model pricer, imported last (module name only;
# its price / price_forward stay namespaced).
from . import bachelier  # noqa: E402,I001
# Milestone M04 (plan docs/milestones/M04_engines/PLAN.md): Longstaff-Schwartz LSM and the Bates SVJ pricer, appended
# after bachelier, never reordered.
from . import lsm, bates  # noqa: E402,I001

__all__ = [
    "black_scholes", "binomial", "monte_carlo", "finite_difference",
    "approximations", "merton", "heston",
    "paths", "perpetuals", "barriers", "exercise",
    "bachelier",
    "lsm", "bates",
]
