"""Render TinyMoon Figure 2 from the archived WARG prediction."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image

from lusnar_images import SKY, read_depth

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--lusnar-root", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

example = json.loads((SCRIPT_DIRECTORY / "data/teacher-moon8-1104.json").read_text())
for key in ("rover", "depth", "satellite"):
    example[key] = args.lusnar_root / example[key]
with np.load(SCRIPT_DIRECTORY / "data/teacher-moon8-1104.npz") as archive:
    scores = archive["score"]


def format_number(value, decimals=1):
    return f"{value:.{decimals}f}".replace("-", "−")


def project_to_tile(pose):
    intrinsics, satellite_rotation = np.array(example['K_sat']), np.array(example['R_sat2world'])
    projected_point = (np.array(pose) - np.array(example['t_sat2world'])) @ (satellite_rotation @ intrinsics.T)
    return projected_point[:2] / projected_point[2]


search_radius = example['max_init_offset_m']; search_center = np.array(example['centre'])
pixels_per_meter = np.linalg.norm(project_to_tile(search_center + [0, search_radius, 0]) - project_to_tile(search_center)) / search_radius                 # Tile pixels per meter.
satellite_image = np.asarray(Image.open(example['satellite']).convert('L')); image_height, image_width = satellite_image.shape
center_x, center_y = project_to_tile(search_center)
image_extent = (-center_x / pixels_per_meter, (image_width - center_x) / pixels_per_meter, -(image_height - center_y) / pixels_per_meter, center_y / pixels_per_meter)
true_offset = (np.array(example['true']) - search_center)[:2]
best_index = int(scores.argmax())
candidate_offsets = np.linspace(-1, 1, 256) * search_radius
predicted_offset = (example['prediction'] - search_center)[:2]
assert np.allclose([candidate_offsets[best_index % 256], candidate_offsets[best_index // 256]], predicted_offset, atol=1e-3)
error_m = float(example['error_m']); assert abs(error_m - np.linalg.norm(predicted_offset - true_offset)) < 1e-2
# Camera azimuth and elevation from the optical axis.
rover_rotation, intrinsics = np.array(example['R_left2world']), np.array(example['K_left'])
optical_axis = rover_rotation[:, 2]
azimuth, elevation = np.degrees(np.arctan2(optical_axis[1], optical_axis[0])), np.degrees(np.arcsin(optical_axis[2]))

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 6, 'axes.titlesize': 6.4, 'axes.titleweight': 'bold',
                     'pdf.fonttype': 42, 'axes.linewidth': 0.5})
FIGURE_WIDTH, FIGURE_HEIGHT = 5.5, 1.2
figure = plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))
INK = '#222'


def axis_at(x, y, width, height):  # Position in inches.
    return figure.add_axes([x / FIGURE_WIDTH, y / FIGURE_HEIGHT, width / FIGURE_WIDTH, height / FIGURE_HEIGHT])


def frame(x, y, width, height, title):
    figure.patches.append(FancyBboxPatch((x / FIGURE_WIDTH, y / FIGURE_HEIGHT), width / FIGURE_WIDTH, height / FIGURE_HEIGHT, boxstyle='round,pad=0,rounding_size=0.01',
                                      transform=figure.transFigure, fc='none', ec=INK, lw=0.8))
    figure.text((x + 0.05) / FIGURE_WIDTH, (y + height - 0.03) / FIGURE_HEIGHT, title, fontsize=6.6, weight='bold', color=INK, va='top')


def scale_bar(axes, x0, y0, length, text):  # Scale bar in data coordinates (meters).
    axes.plot([x0, x0 + length], [y0, y0], color='white', lw=1.4, solid_capstyle='butt')
    axes.text(x0 + length / 2, y0 + 3, text, color='white', ha='center', va='bottom', fontsize=5.4, weight='bold')


PANEL_SIZE, PANEL_BASELINE = 0.8, 0.05                       # Panel side and baseline.
ROVER_X, DEPTH_X, TILE_X, CAMERA_X, SCORES_X = 0.07, 0.95, 2.10, 3.03, 4.63
FRAME_TOP = PANEL_BASELINE + PANEL_SIZE + 0.29                      # Top of the frames.

frame(0.01, 0.01, 4.21, FRAME_TOP - 0.01, 'Inputs')
frame(4.30, 0.01, FIGURE_WIDTH - 4.31, FRAME_TOP - 0.01, 'Output')
axes = axis_at(ROVER_X, PANEL_BASELINE, PANEL_SIZE, PANEL_SIZE); axes.imshow(Image.open(example['rover']).convert('RGB')); axes.axis('off')
axes.set_title('(a) rover image', pad=2)
axes = axis_at(DEPTH_X, PANEL_BASELINE, PANEL_SIZE, PANEL_SIZE); depth_values = read_depth(example['depth']); masked_depth = np.ma.masked_where(depth_values >= SKY, depth_values)
depth_colormap = plt.get_cmap('viridis').copy(); depth_colormap.set_bad('#e4e4e4')
depth_image = axes.imshow(masked_depth, cmap=depth_colormap, vmin=0, vmax=30); axes.axis('off'); axes.set_title('(b) depth', pad=2)
colorbar = figure.colorbar(depth_image, cax=axis_at(DEPTH_X + PANEL_SIZE + 0.03, PANEL_BASELINE, 0.05, PANEL_SIZE), extend='max', ticks=[0, 10, 20, 30])
colorbar.ax.tick_params(labelsize=5.0, width=0.4, length=1.5, pad=1); colorbar.outline.set_linewidth(0.4)
colorbar.set_label('m (grey: sky)', fontsize=5.0, labelpad=1.5)

axes = axis_at(TILE_X, PANEL_BASELINE, PANEL_SIZE, PANEL_SIZE); axes.set_facecolor('#d0d0d0')
axes.imshow(satellite_image, cmap='gray', extent=image_extent)
axes.add_patch(Rectangle((-search_radius, -search_radius), 2 * search_radius, 2 * search_radius, fc='none', ec='white', lw=0.8, ls='--'))
axes.plot(0, 0, '+', color='#ffeb3b', ms=6, mew=1.3)
axes.set_xlim(image_extent[0], image_extent[1]); axes.set_ylim(image_extent[2], image_extent[3]); axes.set_aspect('equal'); axes.set_xticks([]); axes.set_yticks([])
scale_bar(axes, image_extent[0] + 8, image_extent[2] + 8, 50, '50 m')
axes.set_title('(c) orbital tile', pad=2)

camera_labels = [f'azimuth: {format_number(azimuth)}° (+x to +y)',
          f'elevation: {format_number(elevation)}°',
          f'focal length: {intrinsics[0, 0]:.0f} px',
          f'principal point: ({intrinsics[0, 2]:.0f}, {intrinsics[1, 2]:.0f}) px',
          f'prior: ({format_number(search_center[0])}, {format_number(search_center[1])}) m',
          f'window: ±{search_radius:.0f} m (dashed)']
figure.text(CAMERA_X / FIGURE_WIDTH, (PANEL_BASELINE + PANEL_SIZE + 0.02) / FIGURE_HEIGHT, '(d) camera, prior', fontsize=6.4, weight='bold',
         va='bottom', color=INK)
figure.text(CAMERA_X / FIGURE_WIDTH, (PANEL_BASELINE + PANEL_SIZE - 0.04) / FIGURE_HEIGHT, '\n'.join(camera_labels), fontsize=5.4, va='top', color=INK, linespacing=1.35)

axes = axis_at(SCORES_X, PANEL_BASELINE, PANEL_SIZE, PANEL_SIZE); axes.set_facecolor('#d0d0d0')
axes.imshow(satellite_image, cmap='gray', extent=image_extent)
axes.imshow(np.ma.masked_where(scores.T == 0, scores.T), origin='lower', extent=(-search_radius, search_radius, -search_radius, search_radius), cmap='magma', alpha=0.8)
axes.plot(true_offset[1], true_offset[0], 'o', mfc='none', mec='#00e5ff', ms=6.5, mew=1.3)
axes.plot(predicted_offset[1], predicted_offset[0], 'x', color='#76ff03', ms=5, mew=1.5)
axes.plot(0, 0, '+', color='#ffeb3b', ms=6, mew=1.2)
axes.set_xlim(-search_radius, search_radius); axes.set_ylim(-search_radius, search_radius); axes.set_aspect('equal'); axes.set_xticks([]); axes.set_yticks([])
scale_bar(axes, -search_radius + 5, -search_radius + 5, 20, '20 m')
axes.set_title('(e) score map', pad=2)

# WARG arrow between input and output frames.
ya = PANEL_BASELINE + PANEL_SIZE / 2
figure.patches.append(FancyArrowPatch((4.22 / FIGURE_WIDTH, ya / FIGURE_HEIGHT), (4.61 / FIGURE_WIDTH, ya / FIGURE_HEIGHT), transform=figure.transFigure,
                   arrowstyle='-|>', mutation_scale=7, lw=0.9, color=INK, shrinkA=0, shrinkB=0))
figure.text(4.465 / FIGURE_WIDTH, (ya + 0.04) / FIGURE_HEIGHT, 'WARG', ha='center', fontsize=5.6, weight='bold', color=INK)

args.out.mkdir(parents=True, exist_ok=True)
for extension in ("pdf", "png"):
    figure.savefig(args.out / f"warg_inputs_output_en.{extension}", dpi=300,
                facecolor="white", bbox_inches="tight", pad_inches=0.02)
print(f"Moon_8 pair 1104: error {error_m:.2f} m, search spacing {2 * search_radius / 255:.2f} m")
