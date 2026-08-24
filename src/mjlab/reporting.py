"""Small dependency-free training curve exporter for durable review artifacts."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from mjlab.replay import _font


def export_training_curve(run_dir: Path, output: Path) -> None:
    accumulator = EventAccumulator(str(run_dir))
    accumulator.Reload()
    series = {
        "Rollout decisions": accumulator.Scalars("rollout/decisions"),
        "Value loss": accumulator.Scalars("loss/value"),
        "Policy entropy": accumulator.Scalars("policy/entropy"),
    }
    heading = "Mjlab pure Oracle Learning PPO — training curves"
    image = Image.new("RGB", (1400, 900), (250, 250, 248))
    draw = ImageDraw.Draw(image)
    draw.text((50, 25), heading, fill=(22, 45, 40), font=_font(34))
    colors = ((29, 120, 90), (190, 74, 57), (58, 92, 165))
    for panel, ((title, values), color) in enumerate(zip(series.items(), colors, strict=True)):
        left, top, right, bottom = 90, 100 + panel * 255, 1340, 300 + panel * 255
        draw.rectangle((left, top, right, bottom), outline=(120, 125, 120), width=2)
        draw.text((left, top - 34), title, fill=(30, 35, 32), font=_font(24))
        points = [(value.step, value.value) for value in values]
        if not points:
            continue
        min_x, max_x = points[0][0], points[-1][0]
        min_y, max_y = min(value for _, value in points), max(value for _, value in points)
        span_x, span_y = max(1, max_x - min_x), max(1e-9, max_y - min_y)
        plotted = [
            (
                left + (step - min_x) / span_x * (right - left),
                bottom - (value - min_y) / span_y * (bottom - top),
            )
            for step, value in points
        ]
        if len(plotted) > 1:
            draw.line(plotted, fill=color, width=4, joint="curve")
        draw.text(
            (right - 440, top + 12),
            f"first {points[0][1]:.4f}    last {points[-1][1]:.4f}    steps {max_x}",
            fill=color,
            font=_font(20),
        )
        draw.text((20, top), f"{max_y:.3f}", fill=(80, 80, 80), font=_font(16))
        draw.text((20, bottom - 18), f"{min_y:.3f}", fill=(80, 80, 80), font=_font(16))
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)
