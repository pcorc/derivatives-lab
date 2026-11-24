"""Tests for ``dlab.attribution._schema`` (Phase 3 interface contract §9.1, wave 0 / gate G0).

The shared constants are pinned to the contract text verbatim (order matters: FLAGS order fixes the
bit layout of every stored uint32 mask, FACTORS order fixes the subset-matrix columns of the Shapley /
step-wise cores). The flag helpers are checked on scalars and arrays, and on every invalid input
they must refuse (no silent failure).

Sources: Phase 3 interface contract §0.4 (Flags), §7 (FACTORS, FACTOR_COMPONENT), §6 (TAYLOR_LEVELS,
GREEK_EVAL), §9.1 (ROLES, COMPONENTS, FLAGS, helpers), §12.1 (import rules); AGENTS.md hard rules.
"""
from __future__ import annotations

import ast
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from dlab.attribution import _schema as S

# --------------------------------------------------------------------------------------------- #
# The contract §9.1 literals, copied from the contract text (never from the module under test)
# --------------------------------------------------------------------------------------------- #
CONTRACT_TAYLOR_LEVELS = ("A", "B", "B+")
CONTRACT_GREEK_EVAL = ("t0", "avg")
CONTRACT_FACTORS = ("t", "S", "sigma", "r", "q")
CONTRACT_FACTOR_COMPONENT = {"t": "time", "S": "spot", "sigma": "vol", "r": "rate", "q": "div"}
CONTRACT_ROLES = ("explain", "residual", "actual", "info", "event", "cash")
CONTRACT_COMPONENTS = {
    "explain": ("delta", "gamma", "vega", "theta", "rho", "epsilon", "vanna", "volga", "charm", "veta",
                "theta_tt", "time", "spot", "vol", "rate", "div", "other", "spot_delta",
                "spot_gamma_higher"),
    "residual": ("residual",),
    "actual": ("actual",),
    "info": ("delta_convexity", "gamma_theta_net", "carry", "mark_model_gap", "model_revaluation"),
    "event": ("new_trade", "closed_trade", "intraperiod_trading", "fees", "expiry"),
    "cash": ("financing", "dividend"),
}
CONTRACT_FLAGS = (
    "short_dated", "iv_failed", "expired_in_period", "missing_settlement", "greek_missing", "dirac_cell",
    "financing_not_supplied", "dividends_not_supplied", "unlisted_factor_moved", "uses_t1_information",
    "iv_not_self_consistent", "monte_carlo", "marks_fallback",
    "engine_error", "iv_from_mark", "iv_ill_posed", "model_state_frozen",
)


# --------------------------------------------------------------------------------------------- #
# constants
# --------------------------------------------------------------------------------------------- #
def test_constants_match_contract_verbatim():
    assert S.TAYLOR_LEVELS == CONTRACT_TAYLOR_LEVELS
    assert S.GREEK_EVAL == CONTRACT_GREEK_EVAL
    assert S.FACTORS == CONTRACT_FACTORS
    assert dict(S.FACTOR_COMPONENT) == CONTRACT_FACTOR_COMPONENT
    assert tuple(S.FACTOR_COMPONENT) == CONTRACT_FACTORS  # iteration order = FACTORS order
    assert S.ROLES == CONTRACT_ROLES
    assert {k: tuple(v) for k, v in S.COMPONENTS.items()} == CONTRACT_COMPONENTS
    assert tuple(S.COMPONENTS) == CONTRACT_ROLES  # role order
    assert S.FLAGS == CONTRACT_FLAGS


def test_constant_types_are_immutable():
    for name in ("TAYLOR_LEVELS", "GREEK_EVAL", "FACTORS", "ROLES", "FLAGS"):
        assert isinstance(getattr(S, name), tuple), name
    for role, comps in S.COMPONENTS.items():
        assert isinstance(comps, tuple), role
    with pytest.raises(TypeError):
        S.COMPONENTS["explain"] = ()  # type: ignore[index]
    with pytest.raises(TypeError):
        S.FACTOR_COMPONENT["t"] = "x"  # type: ignore[index]
    with pytest.raises(TypeError):
        S.COMPONENT_ROLE["delta"] = "x"  # type: ignore[index]


def test_flag_layout_fits_uint32_and_new_flags_are_appended():
    assert len(S.FLAGS) == 17
    assert len(set(S.FLAGS)) == len(S.FLAGS)
    assert len(S.FLAGS) <= 32
    # the four Revision-2 flags come last, so the 13 original bits keep their positions
    assert S.FLAGS[-4:] == ("engine_error", "iv_from_mark", "iv_ill_posed", "model_state_frozen")
    assert S.FLAG_DTYPE is np.uint32


def test_component_names_unique_across_roles_and_inverse_map():
    names = [c for comps in S.COMPONENTS.values() for c in comps]
    assert len(names) == len(set(names)), "a component name appears under two roles"
    assert set(S.COMPONENT_ROLE) == set(names)
    for role, comps in S.COMPONENTS.items():
        for c in comps:
            assert S.COMPONENT_ROLE[c] == role
    # no component shares a name with a role (pivot columns and role filters stay unambiguous),
    # except the single-component roles whose component is the role itself
    for role in S.ROLES:
        if role in names:
            assert S.COMPONENTS[role] == (role,)


def test_factor_components_and_taylor_terms_are_explain_components():
    explain = set(S.COMPONENTS["explain"])
    assert set(S.FACTOR_COMPONENT.values()) <= explain
    # every Taylor component of contract §6 (levels A, B, B+, avg) is an explain component
    taylor = {"delta", "gamma", "vega", "theta", "rho", "epsilon", "vanna", "volga", "charm", "veta",
              "theta_tt"}
    assert taylor <= explain
    # the revaluation extras (§7) too
    assert {"other", "spot_delta", "spot_gamma_higher"} <= explain
    # avg-mode delta_convexity is informational, never summed (§6)
    assert S.COMPONENT_ROLE["delta_convexity"] == "info"


# --------------------------------------------------------------------------------------------- #
# flag helpers
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("i, name", list(enumerate(CONTRACT_FLAGS)))
def test_flag_bit_is_one_shift_index(i, name):
    b = S.flag_bit(name)
    assert type(b) is int
    assert b == 1 << i


def test_flag_bit_unknown_name_raises_naming_it():
    with pytest.raises(ValueError, match="no_such_flag"):
        S.flag_bit("no_such_flag")
    with pytest.raises(ValueError):
        S.flag_bit(3)  # type: ignore[arg-type]


def test_flags_of_combines_bits_as_uint32():
    z = S.flags_of()
    assert isinstance(z, np.uint32) and int(z) == 0
    m = S.flags_of("short_dated", "model_state_frozen")
    assert isinstance(m, np.uint32)
    assert int(m) == (1 << 0) | (1 << 16)
    assert int(S.flags_of("iv_failed", "iv_failed")) == 1 << 1  # idempotent
    every = S.flags_of(*CONTRACT_FLAGS)
    assert int(every) == (1 << 17) - 1
    with pytest.raises(ValueError, match="bogus"):
        S.flags_of("iv_failed", "bogus")


def test_has_flag_on_arrays_preserves_shape():
    a = np.array([S.flags_of(), S.flags_of("engine_error"), S.flags_of("engine_error", "iv_failed"),
                  S.flags_of("iv_failed")], dtype=np.uint32)
    got = S.has_flag(a, "engine_error")
    assert isinstance(got, np.ndarray) and got.dtype == bool and got.shape == (4,)
    assert got.tolist() == [False, True, True, False]
    assert S.has_flag(a, "iv_failed").tolist() == [False, False, True, True]
    assert not S.has_flag(a, "dirac_cell").any()
    two_d = a.reshape(2, 2)
    assert S.has_flag(two_d, "engine_error").shape == (2, 2)


def test_has_flag_scalar_inputs_and_int_dtypes():
    m = S.flags_of("marks_fallback")
    r = S.has_flag(m, "marks_fallback")
    assert isinstance(r, np.ndarray) and r.shape == () and bool(r)
    assert not bool(S.has_flag(int(m), "iv_failed"))
    # other non-negative integer dtypes are accepted
    assert S.has_flag(np.array([int(m)], dtype=np.int64), "marks_fallback").tolist() == [True]
    assert S.has_flag(np.array([int(m)], dtype=np.uint64), "marks_fallback").tolist() == [True]
    # empty arrays are fine
    assert S.has_flag(np.zeros(0, dtype=np.uint32), "iv_failed").shape == (0,)


@pytest.mark.parametrize("bad", [
    np.array([1.0, 0.0]),          # float mask
    np.array([True, False]),       # bool mask
    np.array([-1], dtype=np.int64),
    np.array([1 << 32], dtype=np.int64),
    np.array([1 << 20], dtype=np.uint32),  # bit 20 is not a FLAGS bit
    "1",
    None,
])
def test_has_flag_rejects_invalid_masks(bad):
    with pytest.raises(ValueError):
        S.has_flag(bad, "iv_failed")


def test_has_flag_unknown_name_raises():
    with pytest.raises(ValueError, match="nope"):
        S.has_flag(np.uint32(0), "nope")


def test_flag_names_decodes_in_flags_order():
    m = S.flags_of("model_state_frozen", "short_dated", "engine_error")
    assert S.flag_names(m) == ("short_dated", "engine_error", "model_state_frozen")
    assert S.flag_names(0) == ()
    assert S.flag_names(S.flags_of(*CONTRACT_FLAGS)) == CONTRACT_FLAGS
    with pytest.raises(ValueError):
        S.flag_names(1 << 25)
    with pytest.raises(ValueError):
        S.flag_names(np.array([1, 2], dtype=np.uint32))  # one mask only
    with pytest.raises(ValueError):
        S.flag_names(-1)


def test_round_trip_every_subset_of_a_few_flags():
    names = ("iv_failed", "dirac_cell", "monte_carlo", "iv_ill_posed")
    for k in range(1 << len(names)):
        chosen = tuple(n for j, n in enumerate(names) if k >> j & 1)
        m = S.flags_of(*chosen)
        assert set(S.flag_names(m)) == set(chosen)
        for n in names:
            assert bool(S.has_flag(m, n)) == (n in chosen)


# --------------------------------------------------------------------------------------------- #
# import discipline (§9.1: _schema imports only numpy; it is the cycle breaker)
# --------------------------------------------------------------------------------------------- #
def test_schema_imports_only_numpy_and_stdlib():
    src = pathlib.Path(S.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "no relative imports in _schema"
            mods.add((node.module or "").split(".")[0])
    assert mods <= {"__future__", "numpy", "types", "typing", "collections"}, mods


def test_schema_imports_first_in_a_fresh_interpreter():
    # Since integration, ``import dlab`` loads dlab.attribution and with it result/states, so the
    # "_schema loads nothing else" property is checked by executing _schema.py on its own first
    # (no dlab module may appear), then through the package as usual.
    code = ("import importlib.util as u, sys; "
            f"spec = u.spec_from_file_location('_schema_alone', {str(S.__file__)!r}); "
            "m = u.module_from_spec(spec); spec.loader.exec_module(m); "
            "assert not [k for k in sys.modules if k == 'dlab' or k.startswith('dlab.')]; "
            "assert m.flag_bit('model_state_frozen') == 1 << 16; "
            "import dlab.attribution._schema as s; "
            "assert s.flag_bit('model_state_frozen') == 1 << 16; "
            "assert s.FLAGS == m.FLAGS and s.COMPONENTS == m.COMPONENTS; print('ok')")
    # This checkout's src first on the path, as infra/test_p3_imports._run does: a venv without
    # dlab installed (the numpy-1.26 floor run) otherwise cannot import dlab in the child.
    src_root = pathlib.Path(S.__file__).resolve().parents[2]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(src_root), env.get("PYTHONPATH", "")) if p)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                         env=env)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "ok"
