"""State masking and opponent scheduling primitives for Oracle-Guided self-play."""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from mjlab.full_policy import (
    ORACLE_HAND_SIZE,
    ORACLE_OBSERVATION_SIZE,
    ORACLE_WALL_COUNTS_SIZE,
)


@dataclass(frozen=True, slots=True)
class OracleKeepRates:
    """Probability of retaining each privileged feature group for one sample."""

    opponent_hands: float
    wall_counts: float
    wall_order: float

    def __post_init__(self) -> None:
        for name, value in (
            ("opponent_hands", self.opponent_hands),
            ("wall_counts", self.wall_counts),
            ("wall_order", self.wall_order),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} keep rate must be in [0, 1]")


def mask_oracle_features(
    features: np.ndarray,
    keep: OracleKeepRates,
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray]:
    """Drop whole semantic groups and return features plus a 3-value presence mask."""

    if features.shape != (ORACLE_OBSERVATION_SIZE,):
        raise ValueError(f"unexpected Oracle feature shape: {features.shape}")
    boundaries = (
        0,
        ORACLE_HAND_SIZE,
        ORACLE_HAND_SIZE + ORACLE_WALL_COUNTS_SIZE,
        ORACLE_OBSERVATION_SIZE,
    )
    rates = (keep.opponent_hands, keep.wall_counts, keep.wall_order)
    masked = features.copy()
    presence = np.zeros(3, dtype=np.float32)
    for group, rate in enumerate(rates):
        retained = rng.random() < rate
        presence[group] = float(retained)
        if not retained:
            masked[boundaries[group] : boundaries[group + 1]] = 0.0
    return masked, presence


@dataclass(frozen=True, slots=True)
class LeagueLineup:
    """Seat assignment labels; model loading is intentionally kept outside the sampler."""

    seats: tuple[str, str, str, str]


class LeagueSampler:
    """Two latest seats, one recent seat and one diverse opponent, with seat shuffling."""

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)

    def sample(self, *, has_recent: bool, diverse_sources: tuple[str, ...]) -> LeagueLineup:
        recent = "recent" if has_recent else "latest"
        diverse = self.rng.choice(diverse_sources) if diverse_sources else recent
        seats = ["latest", "latest", recent, diverse]
        self.rng.shuffle(seats)
        return LeagueLineup(tuple(seats))  # type: ignore[arg-type]
