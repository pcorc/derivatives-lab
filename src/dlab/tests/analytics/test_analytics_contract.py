"""Contract of dlab.analytics: labels, units, records, import direction and hygiene (M02 WP3).

* every public result type is ``@dataclass(frozen=True, kw_only=True, eq=False)`` with exactly one of
  ``measure`` / ``measures``, a ``units`` entry for every numeric field, and a ``to_record()`` that is plain
  JSON with ``allow_nan=False``;
* ``import dlab`` does not import ``dlab.analytics``; ``dlab.analytics`` is not in ``dlab.__all__``; it never
  imports ``dlab.viz``, ``dlab.tests``, matplotlib or pandas;
* the Phase 8 token scan (no unit literals 365 / 360 / 252 / 1e4, no ``*100`` / ``*0.01``, no ``nansum``,
  no ``factorial``) applies to every analytics module.

Sources: docs/conventions.md sections 4 and 14; AGENTS.md hard rules; M02 plan WP3.
"""
from __future__ import annotations

import dataclasses
import json
import subprocess
import sys

import numpy as np

import dlab
from dlab import analytics
from dlab.analytics import performance as P, quality as Q, risk as K
from dlab.core.result import validate_measure
from dlab.tests.bachelier.test_bachelier_hygiene import ROOT, assert_landed, p8_scan

MODULES = ["__init__.py", "_result.py", "performance.py", "risk.py", "quality.py"]
PATHS = [ROOT / "analytics" / m for m in MODULES]


def _samples():
    x = np.random.default_rng(0).standard_normal(300) * 0.01
    return [
        P.return_stats(x, periods_per_year=252, risk_free=0.0, target=0.0),
        P.drawdown_path(x),
        P.pnl_drawdown(x * 1e6),
        P.turnover([[0.5, 0.5], [0.4, 0.6]], periods_per_year=12),
        K.historical_var_es(x),
        K.parametric_var_es(x, method="cornish-fisher", n_boot=50),
        Q.pricing_error_table([1.0, 2.0], [1.0, 2.1], measure="Q"),
        Q.convergence_order([0.1, 0.05], [0.01, 0.0025], measure="Q"),
    ]


def test_every_public_type_is_sealed_labelled_and_documented():
    types = {type(s) for s in _samples()}
    assert types <= {getattr(analytics, n) for n in analytics.__all__}
    for obj in _samples():
        cls = type(obj)
        params = cls.__dataclass_params__
        assert params.frozen and not params.eq and cls.__dataclass_fields__ and cls.__doc__
        assert all(f.kw_only for f in dataclasses.fields(cls))
        has_m, has_ms = hasattr(obj, "measure"), hasattr(obj, "measures")
        assert has_m != has_ms, cls.__name__
        for label in ([obj.measure] if has_m else list(obj.measures)):
            validate_measure(label)
        numeric = [f.name for f in dataclasses.fields(cls)
                   if isinstance(getattr(obj, f.name), (float, int, np.ndarray)) and not isinstance(getattr(obj, f.name), bool)
                   and f.name not in ("n", "n_nan")]
        missing = [n for n in numeric if n not in obj.units]
        assert not missing, (cls.__name__, missing)
        rec = obj.to_record()
        json.dumps(rec, allow_nan=False)
        assert rec.get("measure") or rec.get("measures")


def test_import_direction_and_facade():
    assert "analytics" not in dlab.__all__
    code = ("import sys, dlab; assert 'dlab.analytics' not in sys.modules; import dlab.analytics; "
            "bad = [m for m in sys.modules if m.split('.')[0] in ('matplotlib', 'pandas') "
            "or m.startswith(('dlab.viz', 'dlab.tests'))]; print(bad)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "[]"


def test_analytics_modules_exist_and_pass_the_phase8_token_scan():
    assert_landed(PATHS)
    files, findings = p8_scan(PATHS, banned_anywhere=("factorial",))
    assert sorted(files) == sorted(f"analytics/{m}" for m in MODULES)
    assert not findings, "\n".join(findings)
