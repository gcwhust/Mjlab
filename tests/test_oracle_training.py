import pytest

from mjlab.full_policy import (
    ACTION_SIZE,
    MAX_WALL_TILES,
    PUBLIC_OBSERVATION_SIZE,
)
from mjlab.oracle_model import make_oracle_model
from mjlab.oracle_training import oracle_rates


def test_oracle_actor_critic_shapes():
    torch = pytest.importorskip("torch")
    model = make_oracle_model(64, torch.device("cpu"))
    logits, values = model(
        torch.zeros((3, PUBLIC_OBSERVATION_SIZE)),
        torch.zeros((3, 3, 27), dtype=torch.uint8),
        torch.zeros((3, 27), dtype=torch.uint8),
        torch.full((3, MAX_WALL_TILES), 27, dtype=torch.uint8),
        torch.zeros((3, 3)),
    )
    assert logits.shape == (3, ACTION_SIZE)
    assert values.shape == (3,)


def test_oracle_schedule_transitions_to_public_information():
    assert oracle_rates(1, 100, True).wall_order == 1.0
    middle = oracle_rates(63, 100, True)
    assert middle.opponent_hands == 1.0
    assert middle.wall_counts < 1.0
    assert middle.wall_order == 0.0
    final = oracle_rates(100, 100, True)
    assert final.opponent_hands == 0.0
    assert final.wall_counts == 0.0
    assert final.wall_order == 0.0


def test_schedule_can_be_held_at_full_oracle_for_bootstrap():
    rates = oracle_rates(100, 100, False)
    assert rates.opponent_hands == rates.wall_counts == rates.wall_order == 1.0
