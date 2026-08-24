"""Batch rule validation and durable acceptance reports."""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from mjlab.game import RoundEngine


@dataclass(slots=True)
class ValidationReport:
    seed_start: int
    games: int
    events: int
    elapsed_seconds: float
    games_per_second: float
    illegal_actions: int
    tile_conservation_failures: int
    score_conservation_failures: int
    hash_chain_failures: int
    deterministic_replay_failures: int
    event_counts: dict[str, int]
    end_reasons: dict[str, int]

    @property
    def passed(self) -> bool:
        return not any(
            (
                self.illegal_actions,
                self.tile_conservation_failures,
                self.score_conservation_failures,
                self.hash_chain_failures,
                self.deterministic_replay_failures,
            )
        )


def validate(seed_start: int, games: int) -> ValidationReport:
    started = time.monotonic()
    event_counts: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    illegal_failures = tile_failures = score_failures = hash_failures = deterministic_failures = 0
    for seed in range(seed_start, seed_start + games):
        engine = RoundEngine(seed)
        try:
            state = engine.play()
            state.audit_tiles()
        except AssertionError as error:
            message = str(error)
            if "policy selected illegal action" in message:
                illegal_failures += 1
            elif "tile conservation" in message:
                tile_failures += 1
            elif "score conservation" in message:
                score_failures += 1
            else:
                raise
            continue
        event_counts.update(event.kind for event in engine.events)
        reasons.update([state.end_reason or "unknown"])
        if any(
            previous.state_after != current.state_before
            for previous, current in zip(engine.events, engine.events[1:], strict=False)
        ):
            hash_failures += 1
        if seed < seed_start + min(20, games):
            replay = RoundEngine(seed)
            replay.play()
            if [event.as_dict() for event in engine.events] != [event.as_dict() for event in replay.events]:
                deterministic_failures += 1
    elapsed = time.monotonic() - started
    return ValidationReport(
        seed_start=seed_start,
        games=games,
        events=sum(event_counts.values()),
        elapsed_seconds=elapsed,
        games_per_second=games / elapsed,
        illegal_actions=illegal_failures,
        tile_conservation_failures=tile_failures,
        score_conservation_failures=score_failures,
        hash_chain_failures=hash_failures,
        deterministic_replay_failures=deterministic_failures,
        event_counts=dict(event_counts),
        end_reasons=dict(reasons),
    )


def write_report(report: ValidationReport, output: Path) -> tuple[Path, Path]:
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "rule-validation.json"
    markdown_path = output / "rule-validation.md"
    data = {**asdict(report), "passed": report.passed}
    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    checks = {
        "非法动作": report.illegal_actions,
        "牌张守恒失败": report.tile_conservation_failures,
        "分数守恒失败": report.score_conservation_failures,
        "事件哈希链失败": report.hash_chain_failures,
        "固定种子复现失败": report.deterministic_replay_failures,
    }
    lines = [
        "# Mjlab 规则批量验收报告",
        "",
        f"- 结论：{'通过' if report.passed else '失败'}",
        f"- 完整牌局：{report.games}",
        f"- 总事件：{report.events}",
        f"- 吞吐量：{report.games_per_second:.2f} 局/秒",
        "",
        "## 强制检查",
        "",
        "| 检查 | 失败数 |",
        "|---|---:|",
        *(f"| {name} | {count} |" for name, count in checks.items()),
        "",
        "## 事件覆盖",
        "",
        "| 事件 | 次数 |",
        "|---|---:|",
        *(f"| `{name}` | {count} |" for name, count in sorted(report.event_counts.items())),
        "",
        "## 终局原因",
        "",
        *(f"- `{name}`：{count}" for name, count in sorted(report.end_reasons.items())),
        "",
        "> 本报告证明所运行路径的守恒、合法性、哈希连续性与确定性；罕见规则另由定向单元测试覆盖。",
    ]
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, markdown_path
