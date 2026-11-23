"""Shared pytest fixtures. Tolerance/MC helpers live in dlab.tests._helpers."""
from __future__ import annotations

import numpy as np
import pytest

from dlab.tests._helpers import BASE_SEED


@pytest.fixture
def rng() -> np.random.Generator:
    """A fresh, reproducible generator per test (DESIGN principle 4: determinism)."""
    return np.random.default_rng(BASE_SEED)
