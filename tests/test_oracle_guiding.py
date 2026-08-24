import random

import numpy as np
import pytest

from mjlab.full_policy import ORACLE_OBSERVATION_SIZE
from mjlab.oracle_guiding import LeagueSampler, OracleKeepRates, mask_oracle_features


def test_oracle_features_can_be_fully_enabled_or_removed():
    features = np.ones(ORACLE_OBSERVATION_SIZE, dtype=np.float32)
    kept, kept_presence = mask_oracle_features(
        features, OracleKeepRates(1.0, 1.0, 1.0), random.Random(1)
    )
    removed, removed_presence = mask_oracle_features(
        features, OracleKeepRates(0.0, 0.0, 0.0), random.Random(1)
    )
    np.testing.assert_array_equal(kept, features)
    np.testing.assert_array_equal(kept_presence, np.ones(3, dtype=np.float32))
    assert not removed.any()
    assert not removed_presence.any()


def test_oracle_keep_rates_are_validated():
    with pytest.raises(ValueError):
        OracleKeepRates(1.1, 1.0, 1.0)


def test_league_uses_two_latest_and_randomizes_their_seats():
    sampler = LeagueSampler(7)
    lineups = [
        sampler.sample(has_recent=True, diverse_sources=("champion", "seed-branch"))
        for _ in range(20)
    ]
    assert all(lineup.seats.count("latest") == 2 for lineup in lineups)
    assert all("recent" in lineup.seats for lineup in lineups)
    assert all(set(lineup.seats) & {"champion", "seed-branch"} for lineup in lineups)
    latest_positions = {
        position
        for lineup in lineups
        for position, source in enumerate(lineup.seats)
        if source == "latest"
    }
    assert latest_positions == {0, 1, 2, 3}
