"""Serializable, hash-linked event records."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class Event:
    index: int
    kind: str
    actor: int | None
    payload: dict[str, Any] = field(default_factory=dict)
    state_before: str = ""
    state_after: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def state_hash(value: object) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]
