"""Player-scoped observations that never expose hidden hands or future wall order."""

from __future__ import annotations

from dataclasses import dataclass

from mjlab.actions import Action


@dataclass(frozen=True, slots=True)
class PlayerObservation:
    seat: int
    hand: tuple[int, ...]
    hand_sizes: tuple[int, int, int, int]
    discards: tuple[tuple[int, ...], ...]
    melds: tuple[tuple[tuple[int, ...], ...], ...]
    reported_fours: tuple[tuple[int, ...], ...]
    active_displays: tuple[tuple[int, ...], ...]
    scores: tuple[int, int, int, int]
    dealer: int
    current: int
    wall_remaining: int
    legal_actions: tuple[Action, ...]
