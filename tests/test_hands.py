from mjlab.rules.hands import evaluate_hand, start_wins, waiting_tiles


def test_small_win_requires_258_pair():
    assert evaluate_hand([0, 1, 2, 9, 9, 9, 18, 18, 18, 4, 4, 4, 6, 6]).is_win is False
    result = evaluate_hand([0, 1, 2, 9, 10, 11, 18, 19, 20, 3, 3, 3, 1, 1])
    assert result.is_win and result.categories == ("小胡",)


def test_luxury_seven_pairs():
    result = evaluate_hand([0, 0, 0, 0, 1, 1, 2, 2, 9, 9, 10, 10, 18, 18])
    assert result.is_win and "豪华七小对" in result.categories and result.big_count >= 2


def test_start_wins_stack():
    wins = start_wins([0, 0, 0, 0, 4, 4, 4, 4, 6, 6, 6, 7, 7, 7])
    assert wins.count("起手四喜") == 2
    assert "六六顺" in wins
    assert "缺一色" in wins


def test_waiting_tiles_respect_258_pair_rule():
    hand = [0, 1, 2, 9, 10, 11, 18, 19, 20, 3, 4, 5, 1]
    waits = waiting_tiles(hand)
    assert 1 in waits


def test_pong_pong_allows_any_pair_and_stacks_with_heavenly_win():
    hand = [0, 0, 0, 9, 9, 9, 18, 18, 18, 3, 3, 3, 6, 6]
    result = evaluate_hand(hand, dealer_first_hand=True)
    assert result.is_win
    assert "碰碰胡" in result.categories
    assert "天胡" in result.categories
    assert result.big_count == 2


def test_all_258_does_not_require_standard_shape():
    result = evaluate_hand([1, 1, 1, 4, 4, 4, 7, 7, 10, 10, 13, 13, 16, 16])
    assert result.is_win
    assert "将将胡" in result.categories


def test_pure_suit_stacks_with_luxury_seven_pairs():
    result = evaluate_hand([0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
    assert result.is_win
    assert "豪华七小对" in result.categories
    assert "清一色" in result.categories
    assert result.big_count == 3


def test_super_luxury_seven_pairs_counts_three_big_hands():
    result = evaluate_hand([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4])
    assert result.is_win
    assert "超豪华七小对" in result.categories
    assert result.big_count >= 3


def test_all_request_with_four_open_melds():
    melds = [[0, 1, 2], [9, 10, 11], [18, 18, 18], [20, 20, 20, 20]]
    result = evaluate_hand([6, 6], open_melds=melds)
    assert result.is_win
    assert "全求人" in result.categories
