"""Tile encoding and conservation helpers for the 108-tile game."""

from __future__ import annotations

from collections.abc import Iterable

SUIT_NAMES = ("万", "筒", "索")
TILE_TYPES = 27
COPIES_PER_TYPE = 4
TILE_COUNT = TILE_TYPES * COPIES_PER_TYPE


def tile_type(tile_id: int) -> int:
    if not 0 <= tile_id < TILE_COUNT:
        raise ValueError(f"invalid tile id: {tile_id}")
    return tile_id // COPIES_PER_TYPE


def suit(tile: int) -> int:
    if not 0 <= tile < TILE_TYPES:
        raise ValueError(f"invalid tile type: {tile}")
    return tile // 9


def rank(tile: int) -> int:
    if not 0 <= tile < TILE_TYPES:
        raise ValueError(f"invalid tile type: {tile}")
    return tile % 9 + 1


def tile_name(tile: int) -> str:
    return f"{rank(tile)}{SUIT_NAMES[suit(tile)]}"


def counts(tiles: Iterable[int]) -> tuple[int, ...]:
    result = [0] * TILE_TYPES
    for tile in tiles:
        if not 0 <= tile < TILE_TYPES:
            raise ValueError(f"invalid tile type: {tile}")
        result[tile] += 1
        if result[tile] > COPIES_PER_TYPE:
            raise ValueError(f"too many copies of {tile_name(tile)}")
    return tuple(result)


def fresh_wall() -> list[int]:
    """Return physical tile IDs; each ID is unique and maps to one tile type."""
    return list(range(TILE_COUNT))
