"""Benchmark deterministic match rollout with one or more CPU worker counts."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from mjlab.parallel_rollout import MatchTask, PolicySpec, run_matches


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matches", type=int, default=64)
    parser.add_argument("--workers", default="1,2,4,8")
    parser.add_argument("--seed-start", type=int, default=900_000)
    parser.add_argument("--chunksize", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.matches <= 0:
        raise SystemExit("--matches must be positive")
    lineup = (PolicySpec("random"),) * 4
    tasks = [MatchTask(args.seed_start + offset, lineup) for offset in range(args.matches)]
    report: dict[str, object] = {
        "matches": args.matches,
        "rounds": args.matches * 8,
        "seed_start": args.seed_start,
        "policy": "random_legal",
        "results": [],
    }
    reference = None
    for workers in (int(value) for value in args.workers.split(",")):
        started = time.perf_counter()
        summaries = run_matches(tasks, workers=workers, chunksize=args.chunksize)
        elapsed = time.perf_counter() - started
        signature = [(item.seed, item.scores, item.end_reasons) for item in summaries]
        if reference is None:
            reference = signature
        elif signature != reference:
            raise AssertionError(f"workers={workers} changed deterministic results")
        result = {
            "workers": workers,
            "elapsed_seconds": elapsed,
            "rounds_per_second": args.matches * 8 / elapsed,
            "events_per_second": sum(item.event_count for item in summaries) / elapsed,
        }
        report["results"].append(result)  # type: ignore[union-attr]
        print(
            f"workers={workers} elapsed={elapsed:.3f}s "
            f"rounds/s={result['rounds_per_second']:.3f} "
            f"events/s={result['events_per_second']:.1f}"
        )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"output={args.output}")


if __name__ == "__main__":
    main()
