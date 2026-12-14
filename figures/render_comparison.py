"""Draw the two figures that compare the teacher and the students in the README."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lusnar_images import read_image

DATA = Path(__file__).resolve().parent / "data"
MODELS = ["teacher", "3.37M", "1M", "973K", "758K"]
NAMES = ["WARG teacher\n304.7M", "Student\n3.37M", "Student\n1M", "Student\n973K", "Student\n758K"]
TEACHER_COLOR, STUDENT_COLOR, INK = "#eb6834", "#2a78d6", "#222222"

# Same values as the results table in the README (Moon_8, 1,346 test pairs).
MEASUREMENTS = [
    ("Parameters (millions)", [304.7, 3.37, 1.01, 0.973, 0.758], "{:.4g}"),
    ("Compute (GMAC)", [2608, 141.3, 53.6, 53.1, 43.0], "{:,.0f}"),
    ("GPU latency (ms)", [271, 79, 64, 65, 65], "{:.0f}"),
    ("Median error (m)", [0.28, 0.37, 0.31, 0.24, 0.27], "{:.2f}"),
    ("Mean error (m)", [0.74, 1.57, 1.15, 0.83, 1.92], "{:.2f}"),
]


def draw_measurements(output):
    figure, panels = plt.subplots(1, len(MEASUREMENTS), figsize=(13, 3.1), sharey=True, constrained_layout=True)
    colors = [TEACHER_COLOR] + [STUDENT_COLOR] * 4
    positions = np.arange(len(MODELS))
    for panel, (title, values, number_format) in zip(panels, MEASUREMENTS):
        panel.barh(positions, values, height=0.55, color=colors)
        for position, value in zip(positions, values):
            panel.text(value + 0.03 * max(values), position, number_format.format(value),
                       va="center", fontsize=11, color=INK)
        panel.set_title(title, fontsize=12, color=INK, loc="left", weight="bold")
        panel.set_xlim(0, 1.28 * max(values))
        panel.set_xticks([])
        panel.tick_params(length=0)
        for side in ("top", "right", "bottom"):
            panel.spines[side].set_visible(False)
        panel.spines["left"].set_color("#bbbbbb")
    panels[0].set_yticks(positions, ["WARG teacher", "Student 3.37M", "Student 1M", "Student 973K", "Student 758K"],
                         fontsize=11.5, color=INK)
    panels[0].invert_yaxis()
    figure.savefig(output / "model-comparison.png", dpi=150, facecolor="white")


def draw_score_maps(lusnar_root, output):
    example = json.loads((DATA / "teacher-moon8-1104.json").read_text())
    predictions = json.loads((DATA / "comparison-moon8-1104.json").read_text())
    scores = np.load(DATA / "comparison-moon8-1104.npz")
    radius = example["max_init_offset_m"]
    center, true_position = np.array(example["centre"]), np.array(example["true"])
    true_offset = true_position - center

    figure, panels = plt.subplots(1, 6, figsize=(14, 2.9), constrained_layout=True)
    panels[0].imshow(read_image(lusnar_root / example["rover"]))
    panels[0].set_title("Rover image", fontsize=12, weight="bold")
    for panel, model, name in zip(panels[1:], MODELS, NAMES):
        prediction = np.array(predictions[model])
        offset = prediction - center
        error = np.linalg.norm(prediction - true_position)
        # The orbital image has world y to the right and world x upwards.
        panel.imshow(scores[model].astype(float).T, origin="lower", cmap="magma",
                     extent=(-radius, radius, -radius, radius))
        panel.plot(true_offset[1], true_offset[0], "o", mfc="none", mec="#00e5ff", ms=15, mew=2)
        panel.plot(offset[1], offset[0], "x", color="#76ff03", ms=9, mew=2)
        panel.plot(0, 0, "+", color="#ffeb3b", ms=11, mew=2)
        panel.set_title(name, fontsize=12, weight="bold")
        panel.set_xlabel(f"error {error:.2f} m", fontsize=12)
    for panel in panels:
        panel.set_xticks([])
        panel.set_yticks([])
    figure.savefig(output / "score-maps.png", dpi=130, facecolor="white")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lusnar-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    draw_measurements(args.out)
    draw_score_maps(args.lusnar_root, args.out)
