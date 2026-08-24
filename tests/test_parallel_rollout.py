import pytest

from mjlab.parallel_rollout import MatchTask, PolicySpec, run_matches


def test_parallel_matches_equal_single_process_results():
    lineup = tuple(
        PolicySpec("random", policy_id=f"snapshot-{seat}") for seat in range(4)
    )
    tasks = [MatchTask(seed, lineup) for seed in range(51_000, 51_004)]
    sequential = run_matches(tasks, workers=1)
    parallel = run_matches(tasks, workers=2)
    assert parallel == sequential
    assert all(sum(result.scores) == 0 for result in parallel)
    assert parallel[0].policy_ids == (
        "snapshot-0",
        "snapshot-1",
        "snapshot-2",
        "snapshot-3",
    )


def test_policy_specs_and_worker_count_are_validated():
    with pytest.raises(ValueError):
        PolicySpec("oracle")
    with pytest.raises(ValueError):
        PolicySpec("random", checkpoint="unused.pt")
    with pytest.raises(ValueError):
        run_matches([], workers=0)
