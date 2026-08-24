"""Public/privileged state encoding and the global legal action vocabulary."""

from __future__ import annotations

import numpy as np

from mjlab.actions import Action, ActionKind
from mjlab.game import RoundState
from mjlab.tiles import TILE_TYPES, tile_type

OBSERVATION_SIZE = 372
PUBLIC_OBSERVATION_SIZE = OBSERVATION_SIZE
MAX_WALL_TILES = 55
ORACLE_HAND_SIZE = 3 * TILE_TYPES
ORACLE_WALL_COUNTS_SIZE = TILE_TYPES
ORACLE_WALL_ORDER_SIZE = MAX_WALL_TILES * TILE_TYPES
ORACLE_OBSERVATION_SIZE = (
    ORACLE_HAND_SIZE + ORACLE_WALL_COUNTS_SIZE + ORACLE_WALL_ORDER_SIZE
)
# Compact transport layout.  Counts are physical tile counts (0..4), while
# wall_order contains tile types and uses 27 as the padding value.  Keeping
# this representation uint8 removes the 1,593-float IPC payload.
ORACLE_WALL_PADDING = TILE_TYPES
ACTION_SIZE = 309
_CHI_STARTS = tuple(start for suit in range(3) for start in range(suit * 9, suit * 9 + 7))
_CHI_KEYS = tuple((claimed, start) for start in _CHI_STARTS for claimed in range(start, start + 3))
_SOURCES = ("discard", "concealed", "added")


def encode_public_state(state: RoundState, seat: int) -> np.ndarray:
    """Encode private hand plus public rivers, melds, scores and round context."""
    parts: list[np.ndarray] = []

    def counts(values) -> np.ndarray:
        return np.bincount([tile_type(value) for value in values], minlength=TILE_TYPES).astype(np.float32)

    parts.append(counts(state.hands[seat]) / 4.0)
    for offset in range(4):
        parts.append(counts(state.discards[(seat + offset) % 4]) / 4.0)
    for offset in range(4):
        other = (seat + offset) % 4
        parts.append(counts(tile for meld in state.melds[other] for tile in meld) / 4.0)
    public = [tile for pile in state.discards for tile in pile]
    public += [tile for melds in state.melds for meld in melds for tile in meld]
    public += state.physical_birds + state.invalid_tiles
    parts.append((counts(state.hands[seat]) + counts(public)) / 4.0)
    parts.append(np.asarray([len(state.hands[(seat + i) % 4]) / 14.0 for i in range(4)], dtype=np.float32))
    parts.append(
        np.asarray(
            [
                (state.match_scores[(seat + i) % 4] + state.scores[(seat + i) % 4])
                / 100.0
                for i in range(4)
            ],
            dtype=np.float32,
        )
    )
    for value in (seat, state.dealer, state.current):
        one_hot = np.zeros(4, dtype=np.float32)
        one_hot[value] = 1.0
        parts.append(one_hot)
    parts.append(np.asarray([len(state.wall) / 55.0], dtype=np.float32))
    last = np.zeros(TILE_TYPES, dtype=np.float32)
    if state.last_drawn[seat] is not None:
        last[tile_type(state.last_drawn[seat])] = 1.0
    parts.append(last)
    reported = np.zeros(TILE_TYPES, dtype=np.float32)
    reported[list(state.reported_fours[seat])] = 1.0
    parts.append(reported)
    active = np.zeros(TILE_TYPES, dtype=np.float32)
    active[list(state.active_displays[seat])] = 1.0
    parts.append(active)
    encoded = np.concatenate(parts)
    if encoded.shape != (OBSERVATION_SIZE,):
        raise AssertionError(f"observation shape mismatch: {encoded.shape}")
    return encoded


def encode_oracle_state(state: RoundState, seat: int) -> np.ndarray:
    """Encode privileged information that must never be available at deployment.

    The three groups are deliberately contiguous so Oracle Guiding can drop the
    opponent hands, wall composition and wall order on independent schedules.
    """

    def counts(values) -> np.ndarray:
        return np.bincount(
            [tile_type(value) for value in values], minlength=TILE_TYPES
        ).astype(np.float32) / 4.0

    opponent_hands = np.concatenate(
        [counts(state.hands[(seat + offset) % 4]) for offset in range(1, 4)]
    )
    wall_counts = counts(state.wall)
    wall_order = np.zeros((MAX_WALL_TILES, TILE_TYPES), dtype=np.float32)
    if len(state.wall) > MAX_WALL_TILES:
        raise AssertionError(f"wall exceeds encoded maximum: {len(state.wall)}")
    for position, tile in enumerate(state.wall):
        wall_order[position, tile_type(tile)] = 1.0
    encoded = np.concatenate((opponent_hands, wall_counts, wall_order.reshape(-1)))
    if encoded.shape != (ORACLE_OBSERVATION_SIZE,):
        raise AssertionError(f"oracle observation shape mismatch: {encoded.shape}")
    return encoded


def encode_oracle_compact(state: RoundState, seat: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return privileged features in their compact, shared-memory form."""

    def counts(values) -> np.ndarray:
        return np.bincount([tile_type(value) for value in values], minlength=TILE_TYPES).astype(np.uint8)

    opponents = np.stack([counts(state.hands[(seat + offset) % 4]) for offset in range(1, 4)])
    wall_counts = counts(state.wall)
    wall_order = np.full(MAX_WALL_TILES, ORACLE_WALL_PADDING, dtype=np.uint8)
    if len(state.wall) > MAX_WALL_TILES:
        raise AssertionError(f"wall exceeds encoded maximum: {len(state.wall)}")
    wall_order[: len(state.wall)] = [tile_type(tile) for tile in state.wall]
    return opponents, wall_counts, wall_order


def action_index(action: Action) -> int:
    if action.kind is ActionKind.DISCARD:
        return int(action.tile)
    if action.kind is ActionKind.CHI:
        return 27 + _CHI_KEYS.index((int(action.tile), int(action.sequence[0])))  # type: ignore[index]
    offset = 27 + len(_CHI_KEYS)
    if action.kind is ActionKind.PENG:
        return offset + int(action.tile)
    offset += 27
    if action.kind in (ActionKind.GANG, ActionKind.BUZHANG):
        kind_offset = 0 if action.kind is ActionKind.GANG else 81
        source_offset = _SOURCES.index(str(action.source)) * 27
        return offset + kind_offset + source_offset + int(action.tile)
    offset += 162
    if action.kind is ActionKind.DECLARE_MID_FOUR:
        return offset + int(action.tile)
    offset += 27
    terminals = {
        ActionKind.PASS: offset,
        ActionKind.TAKE_HAIDI: offset + 1,
        ActionKind.PASS_HAIDI: offset + 2,
    }
    return terminals[action.kind]


def legal_mask(actions: tuple[Action, ...]) -> np.ndarray:
    mask = np.zeros(ACTION_SIZE, dtype=np.bool_)
    for action in actions:
        mask[action_index(action)] = True
    return mask
