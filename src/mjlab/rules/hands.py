"""Pure hand-pattern evaluation according to rules v1.0."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from mjlab.tiles import counts, rank, suit


@dataclass(frozen=True, slots=True)
class HandResult:
    is_win: bool
    categories: tuple[str, ...] = ()
    big_count: int = 0


@lru_cache(maxsize=100_000)
def _meldable(state: tuple[int, ...], melds_needed: int, allow_sequences: bool) -> bool:
    if melds_needed == 0:
        return not any(state)
    try:
        tile = next(i for i, value in enumerate(state) if value)
    except StopIteration:
        return False
    mutable = list(state)
    if mutable[tile] >= 3:
        mutable[tile] -= 3
        if _meldable(tuple(mutable), melds_needed - 1, allow_sequences):
            return True
        mutable[tile] += 3
    if (
        allow_sequences
        and rank(tile) <= 7
        and mutable[tile + 1]
        and mutable[tile + 2]
        and suit(tile) == suit(tile + 2)
    ):
        mutable[tile] -= 1
        mutable[tile + 1] -= 1
        mutable[tile + 2] -= 1
        if _meldable(tuple(mutable), melds_needed - 1, allow_sequences):
            return True
    return False


def _standard_shape(hand_counts: Sequence[int], open_melds: int, any_pair: bool, sequences: bool) -> bool:
    melds_needed = 4 - open_melds
    if sum(hand_counts) != melds_needed * 3 + 2:
        return False
    for pair, amount in enumerate(hand_counts):
        if amount >= 2 and (any_pair or rank(pair) in (2, 5, 8)):
            rest = list(hand_counts)
            rest[pair] -= 2
            if _meldable(tuple(rest), melds_needed, sequences):
                return True
    return False


def evaluate_hand(
    concealed: Sequence[int],
    *,
    open_melds: Sequence[Sequence[int]] = (),
    dealer_first_hand: bool = False,
) -> HandResult:
    hand_counts = counts(concealed)
    exposed = tuple(tile for meld in open_melds for tile in meld)
    all_tiles = tuple(concealed) + exposed
    categories: list[str] = []
    big_count = 0

    seven_pairs = not open_melds and len(concealed) == 14 and sum(v // 2 for v in hand_counts) == 7
    quads = sum(v == 4 for v in hand_counts)
    if seven_pairs:
        if quads >= 2:
            categories.append("超豪华七小对")
            big_count += 3
        elif quads == 1:
            categories.append("豪华七小对")
            big_count += 2
        else:
            categories.append("七小对")
            big_count += 1

    all_258 = bool(all_tiles) and all(rank(tile) in (2, 5, 8) for tile in all_tiles)
    if all_258:
        categories.append("将将胡")
        big_count += 1

    same_suit = bool(all_tiles) and len({suit(tile) for tile in all_tiles}) == 1
    broad_shape = _standard_shape(hand_counts, len(open_melds), True, True)
    if same_suit and broad_shape:
        categories.append("清一色")
        big_count += 1

    pong_shape = _standard_shape(hand_counts, len(open_melds), True, False)
    if pong_shape and all(len(set(meld)) == 1 for meld in open_melds):
        categories.append("碰碰胡")
        big_count += 1

    all_request = len(concealed) == 2 and len(open_melds) == 4 and concealed[0] == concealed[1]
    if all_request:
        categories.append("全求人")
        big_count += 1

    small = _standard_shape(hand_counts, len(open_melds), False, True)
    special_shape = (same_suit and broad_shape) or pong_shape
    structurally_winning = small or special_shape or seven_pairs or all_258 or all_request
    if dealer_first_hand and structurally_winning:
        categories.append("天胡")
        big_count += 1
    if structurally_winning and not big_count:
        categories.append("小胡")
    return HandResult(structurally_winning, tuple(categories), big_count)


def start_wins(concealed: Sequence[int]) -> tuple[str, ...]:
    hand_counts = counts(concealed)
    result: list[str] = []
    result.extend("起手四喜" for amount in hand_counts if amount == 4)
    if not any(rank(tile) in (2, 5, 8) for tile in concealed):
        result.append("板板胡")
    if len({suit(tile) for tile in concealed}) < 3:
        result.append("缺一色")
    if sum(amount >= 3 for amount in hand_counts) >= 2:
        result.append("六六顺")
    return tuple(result)


def waiting_tiles(
    concealed: Sequence[int], *, open_melds: Sequence[Sequence[int]] = ()
) -> tuple[int, ...]:
    """Return tile types that make the current concealed hand win."""
    expected = (4 - len(open_melds)) * 3 + 1
    if len(concealed) != expected:
        return ()
    hand_counts = counts(concealed)
    return tuple(
        tile
        for tile in range(27)
        if hand_counts[tile] < 4
        and evaluate_hand((*concealed, tile), open_melds=open_melds).is_win
    )
