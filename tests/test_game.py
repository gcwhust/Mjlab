from mjlab.actions import Action, ActionKind
from mjlab.game import MatchEngine, RandomLegalPolicy, RoundEngine
from mjlab.rules.hands import HandResult


def test_round_is_deterministic_and_conserves_every_tile():
    first = RoundEngine(20260820)
    first.play()
    second = RoundEngine(20260820)
    second.play()
    assert [event.as_dict() for event in first.events] == [event.as_dict() for event in second.events]
    first.state.audit_tiles()
    assert first.events[-1].kind == "round_end"
    assert sum(first.state.scores) == 0


def test_different_seeds_change_deal():
    first = RoundEngine(1)
    first.deal()
    second = RoundEngine(2)
    second.deal()
    assert first.state.hands != second.state.hands


def test_eight_round_match_is_deterministic_and_zero_sum():
    first = MatchEngine(99).play()
    second = MatchEngine(99).play()
    assert len(first.rounds) == 8
    assert first.scores == second.scores
    assert first.dealers == second.dealers
    assert sum(first.scores) == 0


def test_event_hash_chain_is_contiguous():
    engine = RoundEngine(123)
    engine.play()
    for previous, current in zip(engine.events, engine.events[1:], strict=False):
        assert previous.state_after == current.state_before


def test_event_debug_snapshots_do_not_change_after_later_actions():
    engine = RoundEngine(321)
    engine.deal()
    deal_snapshot = engine.events[0].payload["debug_state"]
    original_discards = [list(pile) for pile in deal_snapshot["discards"]]
    tile = engine.legal_actions(engine.state.dealer, drawn=True)[-1].tile
    engine._discard(engine.state.dealer, tile)
    assert deal_snapshot["discards"] == original_discards
    assert all(not pile for pile in deal_snapshot["discards"])


def test_every_event_snapshot_has_unique_visible_physical_tiles():
    engine = RoundEngine(249)
    engine.play()
    for event in engine.events:
        snapshot = event.payload["debug_state"]
        visible = [tile for hand in snapshot["hands"] for tile in hand]
        visible += [tile for pile in snapshot["discards"] for tile in pile]
        visible += [
            tile
            for seat_melds in snapshot["melds"]
            for meld in seat_melds
            for tile in meld
        ]
        visible += snapshot["birds"]
        visible += snapshot["open_gang_tiles"]
        visible += snapshot["invalid_tiles"]
        assert len(visible) == len(set(visible)), f"duplicate tile in event {event.index}"


class PassEveryWinPolicy(RandomLegalPolicy):
    def accept_discard_win(self, state, seat, result, rng):
        return False


def test_drawing_clears_passed_win_categories():
    engine = RoundEngine(7, dealer=0)
    engine.deal()
    engine.state.passed_win_categories[1].add("小胡")
    engine._draw(1)
    assert engine.state.passed_win_categories[1] == set()


def test_haidi_context_adds_one_big_hand():
    engine_result = HandResult(True, ("小胡",), 0)
    result = RoundEngine._with_context(engine_result, "海底捞月")
    assert engine_result.big_count == 0
    assert result.big_count == 1
    assert "海底捞月" in result.categories


def test_fixed_seed_covers_open_gang_and_keeps_hash_chain_and_tiles():
    engine = RoundEngine(407)
    engine.play()
    kinds = [event.kind for event in engine.events]
    assert "gang" in kinds
    assert "open_gang_draw" in kinds
    assert "open_gang_invalid" in kinds
    engine.state.audit_tiles()
    for previous, current in zip(engine.events, engine.events[1:], strict=False):
        assert previous.state_after == current.state_before


def _configure_physical_state(engine, hand_types, meld_types):
    pools = {tile: list(range(tile * 4, tile * 4 + 4)) for tile in range(27)}
    engine.state.hands = [[], [], [], []]
    engine.state.melds = [[], [], [], []]
    for seat, tiles in enumerate(hand_types):
        engine.state.hands[seat] = [pools[tile].pop() for tile in tiles]
    for seat, melds in enumerate(meld_types):
        engine.state.melds[seat] = [
            [pools[tile].pop() for tile in meld]
            for meld in melds
        ]
    engine.state.wall = [tile_id for values in pools.values() for tile_id in values]
    engine.state.discards = [[], [], [], []]
    engine.state.physical_birds = []
    engine.state.invalid_tiles = []
    engine.state.open_gang_tiles = []
    engine.state.active_displays = [set(), set(), set(), set()]
    engine.state.audit_tiles()


def test_added_gang_can_be_robbed_and_scores_as_big_hand():
    engine = RoundEngine(88, dealer=0)
    waiting_hand = [1, 2, 9, 9, 9, 18, 18, 18, 3, 3, 3, 4, 4]
    _configure_physical_state(
        engine,
        [[0], waiting_hand, [], []],
        [[(0, 0, 0)], [], [], []],
    )
    outcome = engine._declare_self_quad(0, Action(ActionKind.GANG, 0, source="added"))
    assert outcome is None
    hu = next(event for event in engine.events if event.kind == "hu")
    assert "抢杠胡" in hu.payload["categories"]
    assert hu.payload["big_count"] >= 1
    assert len(engine.state.melds[0][0]) == 3
    assert len(engine.state.invalid_tiles) == 1
    engine.state.audit_tiles()


def test_player_observation_hides_other_hands_and_future_wall():
    engine = RoundEngine(1234)
    engine.deal()
    observation = engine.state.observation(2, engine.legal_actions(2, drawn=False))
    assert observation.hand == tuple(sorted(tile_id // 4 for tile_id in engine.state.hands[2]))
    assert not hasattr(observation, "hands")
    assert not hasattr(observation, "wall")
    assert observation.hand_sizes == tuple(len(hand) for hand in engine.state.hands)


def test_self_action_list_includes_mid_four_and_quad_choice():
    engine = RoundEngine(12, dealer=0)
    _configure_physical_state(
        engine,
        [[0, 0, 0, 0, 1, 2, 9, 9, 9, 18, 18, 18, 4, 4], [], [], []],
        [[], [], [], []],
    )
    actions = engine.legal_actions(0, drawn=True)
    assert Action(ActionKind.DECLARE_MID_FOUR, 0) in actions
    assert any(action.kind is ActionKind.BUZHANG and action.tile == 0 for action in actions)
    assert all(action.tile is not None for action in actions if action.kind is ActionKind.DISCARD)


class FixedDice:
    def __init__(self, values):
        self.values = iter(values)

    def randint(self, low, high):
        assert (low, high) == (1, 6)
        return next(self.values)


def test_dice_birds_map_relative_to_declarer():
    engine = RoundEngine(1)
    engine.rng = FixedDice([1, 3])
    dice, birds = engine._dice_birds(2)
    assert dice == [1, 3]
    assert birds == (2, 1, 0, 1)


def test_physical_birds_differ_for_self_draw_and_discard_win():
    engine = RoundEngine(1)
    engine.state.physical_birds = [0, 4]  # rank 1 lands winner; rank 2 lands next seat
    assert engine._bird_counts(0, None) == (0, 2, 1, 1)
    assert engine._bird_counts(0, 1) == (0, 2, 0, 0)


def test_single_discard_win_can_be_passed_and_category_is_recorded():
    engine = RoundEngine(5, dealer=0)
    waiting = [1, 2, 9, 9, 9, 18, 18, 18, 3, 3, 3, 4, 4]
    _configure_physical_state(engine, [[0], waiting, [], []], [[], [], [], []])
    discarded = engine._discard(0, 0)
    assert not engine._check_discard_hu(PassEveryWinPolicy(), 0, discarded)
    assert "小胡" in engine.state.passed_win_categories[1]
    assert engine.events[-1].kind == "pass"


def test_multi_discard_win_is_forced_even_when_policy_would_pass():
    engine = RoundEngine(6, dealer=0)
    waiting_one = [1, 2, 9, 9, 9, 18, 18, 18, 3, 3, 3, 4, 4]
    waiting_two = [1, 2, 10, 10, 10, 19, 19, 19, 5, 5, 5, 7, 7]
    _configure_physical_state(
        engine,
        [[0], waiting_one, waiting_two, []],
        [[], [], [], []],
    )
    discarded = engine._discard(0, 0)
    assert engine._check_discard_hu(PassEveryWinPolicy(), 0, discarded)
    assert sum(event.kind == "hu" for event in engine.events) == 2
    assert engine.state.end_reason == "multi_discard_hu"
    assert sum(engine.state.scores) == 0


def test_four_tile_display_is_hidden_after_players_next_discard_but_history_remains():
    engine = RoundEngine(10, dealer=0)
    _configure_physical_state(engine, [[0, 0, 0, 0, 1], [], [], []], [[], [], [], []])
    engine.state.reported_fours[0].add(0)
    engine.state.active_displays[0].add(0)
    engine._discard(0, 1)
    assert engine.state.active_displays[0] == set()
    assert engine.state.reported_fours[0] == {0}
    assert engine.events[-1].kind == "hide_display"


def test_open_gang_tile_can_force_gang_discard_win():
    engine = RoundEngine(11, dealer=0)
    waiting = [1, 2, 9, 9, 9, 18, 18, 18, 3, 3, 3, 4, 4]
    _configure_physical_state(
        engine,
        [[], waiting, [], []],
        [[(6, 6, 6, 6)], [], [], []],
    )
    engine.rng = FixedDice([1, 1])
    target_index = len(engine.state.wall) - 4
    type_zero_index = next(
        index for index, tile_id in enumerate(engine.state.wall) if tile_id // 4 == 0
    )
    engine.state.wall[target_index], engine.state.wall[type_zero_index] = (
        engine.state.wall[type_zero_index],
        engine.state.wall[target_index],
    )
    outcome = engine._open_gang(0)
    assert outcome is None
    hu = next(event for event in engine.events if event.kind == "hu")
    assert hu.actor == 1
    assert "杠上炮" in hu.payload["categories"]
    assert hu.payload["big_count"] >= 1
    assert engine.state.open_gang_tiles == []
    engine.state.audit_tiles()


def test_match_rounds_receive_cumulative_scores():
    result = MatchEngine(20260824, rounds=3).play(RandomLegalPolicy())
    running = [0, 0, 0, 0]
    for state in result.rounds:
        assert state.match_scores == running
        running = [value + delta for value, delta in zip(running, state.scores, strict=True)]
    assert running == result.scores
