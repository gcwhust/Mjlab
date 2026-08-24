"""Deterministic multi-process match rollout for CPU Mahjong environments."""

from __future__ import annotations

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from mjlab.game import MatchEngine, RandomLegalPolicy
from mjlab.oracle_model import OracleCheckpointPolicy
from mjlab.policies import SeatMixturePolicy

PolicyKind = Literal["random", "oracle"]
_POLICY_CACHE: dict[tuple[PolicyKind, str | None], object] = {}


@dataclass(frozen=True, slots=True)
class PolicySpec:
    """Serializable description of one seat policy."""

    kind: PolicyKind
    checkpoint: str | None = None
    policy_id: str | None = None

    def __post_init__(self) -> None:
        if self.kind == "oracle" and self.checkpoint is None:
            raise ValueError("oracle policy requires a checkpoint")
        if self.kind != "oracle" and self.checkpoint is not None:
            raise ValueError(f"{self.kind} policy does not accept a checkpoint")


@dataclass(frozen=True, slots=True)
class MatchTask:
    seed: int
    lineup: tuple[PolicySpec, PolicySpec, PolicySpec, PolicySpec]


@dataclass(frozen=True, slots=True)
class MatchSummary:
    seed: int
    scores: tuple[int, int, int, int]
    dealers: tuple[int, ...]
    end_reasons: tuple[str, ...]
    event_count: int
    policy_ids: tuple[str, str, str, str]


def _make_policy(spec: PolicySpec):
    key = (spec.kind, spec.checkpoint)
    cached = _POLICY_CACHE.get(key)
    if cached is not None:
        return cached
    if spec.kind == "random":
        policy = RandomLegalPolicy()
    else:
        policy = OracleCheckpointPolicy(Path(spec.checkpoint or ""), oracle=False)
    _POLICY_CACHE[key] = policy
    return policy


def _play_task(task: MatchTask) -> MatchSummary:
    policies = tuple(_make_policy(spec) for spec in task.lineup)
    engine = MatchEngine(task.seed)
    result = engine.play(SeatMixturePolicy(policies))
    return MatchSummary(
        seed=task.seed,
        scores=tuple(result.scores),  # type: ignore[arg-type]
        dealers=tuple(result.dealers),
        end_reasons=tuple(state.end_reason or "unknown" for state in result.rounds),
        event_count=sum(len(round_engine.events) for round_engine in engine.engines),
        policy_ids=tuple(
            spec.policy_id or spec.kind for spec in task.lineup
        ),  # type: ignore[arg-type]
    )


def run_matches(
    tasks: list[MatchTask],
    *,
    workers: int,
    chunksize: int = 1,
) -> list[MatchSummary]:
    """Run tasks in input order; workers=1 is the deterministic reference path."""

    if workers <= 0:
        raise ValueError("workers must be positive")
    if chunksize <= 0:
        raise ValueError("chunksize must be positive")
    if workers == 1:
        return [_play_task(task) for task in tasks]
    context = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
        return list(executor.map(_play_task, tasks, chunksize=chunksize))
