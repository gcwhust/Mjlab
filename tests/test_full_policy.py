from copy import deepcopy

import numpy as np

from mjlab.actions import Action, ActionKind
from mjlab.full_policy import (
    ACTION_SIZE,
    OBSERVATION_SIZE,
    ORACLE_OBSERVATION_SIZE,
    action_index,
    encode_oracle_state,
    encode_public_state,
    legal_mask,
)
from mjlab.game import RoundEngine


def test_full_observation_contains_private_and_public_context():
    engine = RoundEngine(12, dealer=0)
    engine.deal()
    encoded = encode_public_state(engine.state, 0)
    assert encoded.shape == (OBSERVATION_SIZE,)
    assert encoded[:27].sum() == 3.5


def test_public_observation_cannot_see_opponent_hand_or_wall_order():
    engine = RoundEngine(12, dealer=0)
    engine.deal()
    original = deepcopy(engine.state)
    changed = deepcopy(engine.state)

    hand_index = next(
        index
        for index, hand_tile in enumerate(changed.hands[1])
        if any((hand_tile // 4) != (wall_tile // 4) for wall_tile in changed.wall)
    )
    wall_index = next(
        index
        for index, wall_tile in enumerate(changed.wall)
        if (wall_tile // 4) != (changed.hands[1][hand_index] // 4)
    )
    changed.hands[1][hand_index], changed.wall[wall_index] = (
        changed.wall[wall_index],
        changed.hands[1][hand_index],
    )
    changed.audit_tiles()

    np.testing.assert_array_equal(
        encode_public_state(original, 0), encode_public_state(changed, 0)
    )
    assert not np.array_equal(
        encode_oracle_state(original, 0), encode_oracle_state(changed, 0)
    )

    reordered = deepcopy(original)
    reordered.wall[0], reordered.wall[-1] = reordered.wall[-1], reordered.wall[0]
    np.testing.assert_array_equal(
        encode_public_state(original, 0), encode_public_state(reordered, 0)
    )
    assert not np.array_equal(
        encode_oracle_state(original, 0), encode_oracle_state(reordered, 0)
    )


def test_oracle_observation_has_stable_shape():
    engine = RoundEngine(31, dealer=2)
    engine.deal()
    assert encode_oracle_state(engine.state, 2).shape == (ORACLE_OBSERVATION_SIZE,)


def test_full_action_indices_are_unique_for_legal_action_families():
    actions = [Action(ActionKind.DISCARD, tile) for tile in range(27)]
    actions += [Action(ActionKind.PENG, tile, source="discard") for tile in range(27)]
    actions += [Action(ActionKind.GANG, tile, source="concealed") for tile in range(27)]
    indices = [action_index(action) for action in actions]
    assert len(indices) == len(set(indices))
    assert all(0 <= index < ACTION_SIZE for index in indices)
    assert legal_mask(tuple(actions)).sum() == len(actions)
