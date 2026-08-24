from mjlab.rules.scoring import normal_score, special_score


def test_special_birds_are_additive_and_zero_sum():
    delta = special_score(0, [0, 1, 2, 1])
    assert delta == (7, -2, -3, -2)
    assert sum(delta) == 0


def test_big_self_draw_applies_each_payers_birds():
    delta = normal_score(2, big_count=2, bird_counts=[0, 1, 0, 2])
    assert delta == (-14, -28, 84, -42)


def test_discard_only_charges_discarder():
    delta = normal_score(1, big_count=1, bird_counts=[0, 0, 0, 2], discarder=3)
    assert delta == (0, 21, 0, -21)
