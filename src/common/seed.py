"""Seeded randomness."""

from __future__ import annotations

import random
from typing import Final

import numpy as np

__all__ = ["DEFAULT_SEED", "derive_seed", "numpy_rng", "seeded_rng"]

DEFAULT_SEED: Final[int] = 42


def derive_seed(seed: int, *labels: str) -> int:
    """Derive a stable sub-seed for a labelled component."""
    import hashlib

    material = "|".join((str(seed), *labels)).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(material, digest_size=8).digest(), "big")


def seeded_rng(seed: int, *labels: str) -> random.Random:
    """Independent, reproducible :class:`random.Random` for one component."""
    return random.Random(derive_seed(seed, *labels))


def numpy_rng(seed: int, *labels: str) -> np.random.Generator:
    """Independent, reproducible numpy generator for one component."""
    return np.random.default_rng(derive_seed(seed, *labels))
