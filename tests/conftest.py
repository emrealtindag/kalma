"""shared pytest fixtures."""

import numpy as np
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    """deterministic random number generator for numerical tests."""
    return np.random.default_rng(42)
