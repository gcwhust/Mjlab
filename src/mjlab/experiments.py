"""Chronological experiment layout and durable artifact index."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ExperimentLayout:
    experiment_id: str
    root: Path
    logs: Path
    checkpoints: Path
    evaluation: Path
    replays: Path
    curves: Path

    @classmethod
    def create(cls, base: Path, name: str, *, now: datetime | None = None) -> ExperimentLayout:
        timestamp = (now or datetime.now(UTC).astimezone()).strftime("%Y%m%d-%H%M%S")
        normalized = name.lower().replace("_", "-").replace(" ", "-")
        safe_name = "-".join(part for part in normalized.split("-") if part)
        experiment_id = f"{timestamp}_{safe_name}"
        root = base / experiment_id
        paths = [root / value for value in ("logs", "checkpoints", "evaluation", "replays", "curves")]
        for path in paths:
            path.mkdir(parents=True, exist_ok=True)
        layout = cls(experiment_id, root, *paths)
        (root / "experiment.json").write_text(
            json.dumps({key: str(value) for key, value in asdict(layout).items()}, indent=2),
            encoding="utf-8",
        )
        return layout


def _category(path: Path) -> str:
    if path.suffix.lower() in {".mp4", ".html", ".jsonl", ".png"} and "replays" in path.parts:
        return "replays"
    if path.suffix.lower() in {".pt", ".pth"}:
        return "checkpoints"
    if path.name.startswith("events.out.tfevents") or path.suffix.lower() in {".log", ".txt"}:
        return "logs"
    if path.suffix.lower() == ".png":
        return "curves"
    return "evaluation"


def build_chronological_index(
    workspace: Path,
    *,
    sources: tuple[Path, ...] = (Path("runs"), Path("artifacts"), Path("experiments")),
    output: Path = Path("history"),
) -> Path:
    """Index existing artifacts by mtime using non-destructive relative symlinks."""
    history = workspace / output
    history.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, str | int]] = []
    candidates: list[Path] = []
    for source in sources:
        root = workspace / source
        if root.exists():
            candidates.extend(path for path in root.rglob("*") if path.is_file())
    for path in sorted(candidates, key=lambda value: (value.stat().st_mtime_ns, str(value))):
        stat = path.stat()
        timestamp = datetime.fromtimestamp(stat.st_mtime, UTC).astimezone().strftime(
            "%Y%m%d-%H%M%S"
        )
        category = _category(path)
        relative = path.relative_to(workspace)
        link_dir = history / timestamp / category
        link_dir.mkdir(parents=True, exist_ok=True)
        link = link_dir / f"{relative.parent.name}__{path.name}"
        if not link.exists():
            link.symlink_to(os.path.relpath(path, link_dir))
        entries.append(
            {
                "timestamp": timestamp,
                "category": category,
                "source": str(relative),
                "link": str(link.relative_to(workspace)),
                "size": stat.st_size,
            }
        )
    manifest = history / "index.json"
    manifest.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown = ["# Mjlab 实验与回放时间线", ""]
    for entry in entries:
        markdown.append(
            f"- `{entry['timestamp']}` [{entry['category']}] "
            f"[{entry['source']}](../{entry['link']})"
        )
    (history / "README.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    return manifest
