"""Mjlab command-line interface."""

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from mjlab.experiments import ExperimentLayout, build_chronological_index
from mjlab.game import RoundEngine
from mjlab.oracle_model import OracleCheckpointPolicy
from mjlab.oracle_training import OracleTrainingConfig, train_oracle
from mjlab.replay import write_html, write_video
from mjlab.reporting import export_training_curve
from mjlab.validation import validate, write_report

app = typer.Typer(no_args_is_help=True)
console = Console()
DEFAULT_REPLAY_OUTPUT = Path("artifacts/replays/seed-20260820")


@app.callback()
def main() -> None:
    """Deterministic Changsha Mahjong simulation and training tools."""


@app.command()
def simulate(
    seed: Annotated[int, typer.Option()] = 20260820,
    output: Annotated[Path, typer.Option()] = DEFAULT_REPLAY_OUTPUT,
    video: Annotated[bool, typer.Option(help="Render an MP4 in addition to HTML and JSONL.")] = True,
) -> None:
    """Generate and audit one deterministic complete round."""
    engine = RoundEngine(seed)
    state = engine.play()
    state.audit_tiles()
    engine.write_jsonl(output.with_suffix(".jsonl"))
    write_html(engine.events, output.with_suffix(".html"))
    if video:
        write_video(engine.events, output.with_suffix(".mp4"))
    console.print(
        f"[green]valid round[/green] seed={seed} events={len(engine.events)} "
        f"reason={state.end_reason} scores={state.scores}"
    )


@app.command()
def simulate_oracle_policy(
    checkpoint: Annotated[Path, typer.Option()],
    seed: Annotated[int, typer.Option()] = 20260824,
    output: Annotated[Path, typer.Option()] = Path("artifacts/replays/oracle-policy"),
    device: Annotated[str, typer.Option()] = "cpu",
    oracle: Annotated[bool, typer.Option(help="Expose privileged training information.")] = False,
    video: Annotated[bool, typer.Option()] = True,
) -> None:
    """Replay one complete round controlled by a new Oracle Learning checkpoint."""
    policy = OracleCheckpointPolicy(checkpoint, device=device, oracle=oracle)
    engine = RoundEngine(seed)
    state = engine.play(policy)
    state.audit_tiles()
    engine.write_jsonl(output.with_suffix(".jsonl"))
    write_html(engine.events, output.with_suffix(".html"))
    if video:
        write_video(engine.events, output.with_suffix(".mp4"))
    console.print(
        f"[green]Oracle-policy round complete[/green] seed={seed} events={len(engine.events)} "
        f"reason={state.end_reason} scores={state.scores}"
    )


@app.command()
def train_oracle_learning(
    updates: Annotated[int, typer.Option(min=1)] = 10,
    matches_per_update: Annotated[int, typer.Option(min=1)] = 16,
    workers: Annotated[int, typer.Option(min=1)] = 16,
    environments_per_worker: Annotated[int, typer.Option(min=1, max=4)] = 2,
    rounds_per_match: Annotated[int, typer.Option(min=1, help="Number of Mahjong rounds in one rollout match.")] = 8,
    hidden_size: Annotated[int, typer.Option(min=64)] = 256,
    device: Annotated[str, typer.Option()] = "cuda:0",
    oracle_schedule: Annotated[bool, typer.Option()] = False,
    wall_encoder: Annotated[str, typer.Option(help="Oracle wall encoder: gru or conv.")] = "gru",
    training_fast: Annotated[bool, typer.Option(help="Disable event traces during training.")] = True,
    freeze_policy_per_rollout: Annotated[bool, typer.Option(help="Keep one policy version for every environment in a rollout batch.")] = True,
    historical_checkpoint: Annotated[Path | None, typer.Option(help="Frozen league opponent checkpoint.")] = None,
    mixed_league_probability: Annotated[float, typer.Option(min=0.0, max=1.0, help="Probability of two-new-versus-two-historical lineup.")] = 0.5,
    name: Annotated[str, typer.Option()] = "oracle-learning-v1",
    experiment_root: Annotated[Path, typer.Option()] = Path("experiments"),
    resume_checkpoint: Annotated[Path | None, typer.Option()] = None,
    max_training_hours: Annotated[float | None, typer.Option(min=0.001)] = None,
) -> None:
    """Train a randomly initialized shared policy with pure self-play PPO."""
    layout = ExperimentLayout.create(experiment_root, name)
    checkpoint = train_oracle(
        OracleTrainingConfig(
            updates=updates,
            matches_per_update=matches_per_update,
            workers=workers,
            environments_per_worker=environments_per_worker,
            rounds_per_match=rounds_per_match,
            hidden_size=hidden_size,
            device=device,
            oracle_schedule=oracle_schedule,
            wall_encoder=wall_encoder,
            training_fast=training_fast,
            freeze_policy_per_rollout=freeze_policy_per_rollout,
            historical_checkpoint=str(historical_checkpoint) if historical_checkpoint else None,
            mixed_league_probability=mixed_league_probability,
            max_training_hours=max_training_hours,
        ),
        layout,
        resume_checkpoint=resume_checkpoint,
    )
    console.print(
        f"[green]Oracle Learning complete[/green] experiment={layout.experiment_id} "
        f"checkpoint={checkpoint}"
    )


@app.command()
def archive_history(
    workspace: Annotated[Path, typer.Option()] = Path("."),
) -> None:
    """Build a non-destructive chronological index of all logs, evaluations and replays."""
    manifest = build_chronological_index(workspace.resolve())
    console.print(f"[green]history indexed[/green] {manifest}")


@app.command()
def export_curves(
    run_dir: Annotated[Path, typer.Option()] = Path("runs/curriculum-v1-20260820"),
    output: Annotated[Path, typer.Option()] = Path("artifacts/training/curriculum-v1.png"),
) -> None:
    """Export TensorBoard scalars to a reviewable PNG."""
    export_training_curve(run_dir, output)
    console.print(f"[green]curve exported[/green] {output}")


@app.command()
def validate_rules(
    games: Annotated[int, typer.Option(min=1)] = 1000,
    seed_start: Annotated[int, typer.Option()] = 0,
    output: Annotated[Path, typer.Option()] = Path("artifacts/validation"),
) -> None:
    """Stress complete rounds and write a rule acceptance report."""
    report = validate(seed_start, games)
    json_path, markdown_path = write_report(report, output)
    style = "green" if report.passed else "red"
    console.print(
        f"[{style}]{'passed' if report.passed else 'failed'}[/{style}] "
        f"games={report.games} events={report.events} report={markdown_path} json={json_path}"
    )
    if not report.passed:
        raise typer.Exit(1)

if __name__ == "__main__":
    app()
