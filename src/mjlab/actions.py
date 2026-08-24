"""Typed game actions used by policies and legal-action masks."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class ActionKind(StrEnum):
    DISCARD = "discard"
    CHI = "chi"
    PENG = "peng"
    GANG = "gang"
    BUZHANG = "buzhang"
    HU = "hu"
    PASS = "pass"
    TAKE_HAIDI = "take_haidi"
    PASS_HAIDI = "pass_haidi"
    DECLARE_MID_FOUR = "declare_mid_four"


@dataclass(frozen=True, slots=True)
class Action:
    kind: ActionKind
    tile: int | None = None
    sequence: tuple[int, int, int] | None = None
    source: str | None = None

    def label(self) -> str:
        suffix = "" if self.tile is None else f":{self.tile}"
        return f"{self.kind.value}{suffix}"
