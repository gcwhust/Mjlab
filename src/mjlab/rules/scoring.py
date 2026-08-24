"""Zero-sum score transfer functions."""

from __future__ import annotations

from collections.abc import Sequence


def _checked(delta: list[int]) -> tuple[int, int, int, int]:
    if len(delta) != 4 or sum(delta) != 0:
        raise AssertionError(f"invalid score transfer: {delta}")
    return tuple(delta)  # type: ignore[return-value]


def special_score(winner: int, bird_counts: Sequence[int]) -> tuple[int, int, int, int]:
    if len(bird_counts) != 4 or bird_counts[winner] != 0:
        raise ValueError("bird counts must contain four seats and winner must be zero")
    delta = [0, 0, 0, 0]
    for payer in range(4):
        if payer != winner:
            payment = 1 + bird_counts[payer]
            if payment not in (1, 2, 3):
                raise ValueError("each opponent can have zero to two birds")
            delta[payer] -= payment
            delta[winner] += payment
    return _checked(delta)


def normal_score(
    winner: int,
    *,
    big_count: int,
    bird_counts: Sequence[int],
    discarder: int | None = None,
) -> tuple[int, int, int, int]:
    if len(bird_counts) != 4:
        raise ValueError("bird counts must contain four seats")
    base = 7 * big_count if big_count else 1
    payers = [discarder] if discarder is not None else [seat for seat in range(4) if seat != winner]
    delta = [0, 0, 0, 0]
    for payer in payers:
        if payer is None or payer == winner:
            raise ValueError("invalid payer")
        multiplier = 1 + bird_counts[payer]
        if multiplier not in (1, 2, 3):
            raise ValueError("each payer can have zero to two birds")
        payment = base * multiplier
        delta[payer] -= payment
        delta[winner] += payment
    return _checked(delta)
