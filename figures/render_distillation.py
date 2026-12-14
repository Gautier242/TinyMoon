"""Render the English WARG distillation schematic from Figure 3."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np

from lusnar_images import read_image


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--lusnar-root', type=Path, required=True, help='Directory containing the Moon_8 scene.')
parser.add_argument('--out', type=Path, required=True, help='Output directory for PNG and PDF.')
args = parser.parse_args()
metadata = Path(__file__).with_name('data') / 'teacher-moon8-1104.json'
example = json.loads(metadata.read_text())

# Output channels and side lengths of the eight student encoder blocks.
ENCODER_SHAPES = [(24, 512, 512), (32, 256, 256), (96, 128, 128)] + [(192, 64, 64)] * 5

INK, GREY = '#222', '#555'
GREEN, BLUE, LILAC, ORANGE, GRAY = '#a8e0c8', '#9fd0f0', '#d4c4f2', '#f9c98b', '#c9ced6'
TEACHER_COLOR, STUDENT_COLOR, LOSS_COLOR = '#2f5fa7', '#c0392b', '#d35400'
FIGURE_WIDTH, FIGURE_HEIGHT = 5.5, 2.72
plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
figure = plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))
axes = figure.add_axes([0, 0, 1, 1]); axes.set_xlim(0, FIGURE_WIDTH); axes.set_ylim(0, FIGURE_HEIGHT); axes.set_aspect('equal'); axes.axis('off')
LABEL_FONT_SIZE, SMALL_FONT_SIZE = 6.6, 5.9


def shade(color, factor):
    r, g, b, _ = to_rgba(color); return (r * factor, g * factor, b * factor)


def cube(x, y, width, h, depth, color, hatch=None, lw=0.5):
    style = dict(ec=INK, lw=lw, zorder=5, joinstyle='round')
    axes.add_patch(Polygon([(x, y + h), (x + depth, y + h + depth), (x + width + depth, y + h + depth), (x + width, y + h)], fc=color, **style))
    axes.add_patch(Polygon([(x + width, y), (x + width + depth, y + depth), (x + width + depth, y + h + depth), (x + width, y + h)], fc=shade(color, .82), **style))
    axes.add_patch(Rectangle((x, y), width, h, fc=shade(color, .95), hatch=hatch, **style))


def arrow(start, end, color=INK, lw=0.7, ms=6, ls='-'):
    axes.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=ms, lw=lw, color=color, ls=ls, zorder=7,
                                 shrinkA=0, shrinkB=0))


def line(block_x, block_top, color=INK, lw=0.7, ls='-'):
    axes.plot(block_x, block_top, color=color, lw=lw, ls=ls, zorder=4, solid_capstyle='butt')


def label_box(x, y, width, h, text, fc, ec, fs=6.5):
    axes.add_patch(FancyBboxPatch((x, y), width, h, boxstyle='round,pad=0.02,rounding_size=0.05', fc=fc, ec=ec, lw=1.0, zorder=8))
    axes.text(x + width / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, weight='bold', color=INK, zorder=9,
            linespacing=1.15)


def section_frame(y0, y1, color, background, title, align_right=False):
    axes.add_patch(FancyBboxPatch((0.03, y0), 4.37, y1 - y0, boxstyle='round,pad=0,rounding_size=0.06', fc=background, ec=color,
                                lw=1.0, zorder=1))
    axes.text(4.34 if align_right else 0.09, y1 - 0.09, title, fontsize=7.0, weight='bold', color=color, va='center',
            ha='right' if align_right else 'left')


def input_thumbnails(center_y):
    for i, p in enumerate((example['rover'], example['satellite'])):
        image = read_image(args.lusnar_root / p)
        y = center_y + 0.02 if i == 0 else center_y - 0.30
        axes.imshow(image, extent=(0.1, 0.38, y, y + 0.28), zorder=5)
    arrow((0.41, center_y), (0.5, center_y))


def decoder_and_heads(center_y, title_y, subtitle, color=BLUE, head_color=LILAC, hatch=None):
    cube(2.7, center_y - 0.23, 0.2, 0.42, 0.09, color, hatch=hatch)
    axes.text(2.84, title_y, 'DPT decoder', ha='center', fontsize=LABEL_FONT_SIZE, weight='bold', color=INK)
    align_left = subtitle.startswith('64')
    axes.text(2.7 if align_left else 2.84, center_y - 0.28, subtitle, ha='left' if align_left else 'center', va='top', fontsize=SMALL_FONT_SIZE,
            color=GREY, linespacing=1.1)
    arrow((3.02, center_y), (3.22, center_y + 0.11)); arrow((3.02, center_y), (3.22, center_y - 0.11))
    cube(3.24, center_y + 0.05, 0.04, 0.12, 0.035, head_color, hatch=hatch); cube(3.24, center_y - 0.17, 0.08, 0.12, 0.035, head_color, hatch=hatch)
    axes.text(3.38, center_y + 0.11, 'reliability 1×1024²', fontsize=5.6, va='center', color=INK)
    axes.text(3.38, center_y - 0.11, 'descriptor 8×1024²', fontsize=5.6, va='center', color=INK)
    axes.text(3.24, title_y, 'two heads', fontsize=LABEL_FONT_SIZE, weight='bold', color=INK)



TEACHER_Y = 2.0
section_frame(1.62, 2.66, TEACHER_COLOR, '#f3f7fd', 'WARG (teacher), 304.7M params: frozen during distillation')
input_thumbnails(TEACHER_Y)
ENCODER_X, LAYER_SPACING, FEATURE_LAYERS = 0.55, 0.086, (4, 11, 17, 23)
for i in range(24):
    tap = i in FEATURE_LAYERS
    cube(ENCODER_X + i * LAYER_SPACING, TEACHER_Y - 0.2, 0.045, 0.38, 0.03, '#9aa6b8' if tap else GRAY, hatch=None if tap else '/////', lw=0.35)
axes.text(ENCODER_X + 12 * LAYER_SPACING, 2.3, 'frozen DINOv3: 24 blocks, 303.2M', ha='center', fontsize=LABEL_FONT_SIZE, weight='bold', color=INK)
arrow((ENCODER_X + 24 * LAYER_SPACING - 0.01, TEACHER_Y), (2.68, TEACHER_Y))

decoder_and_heads(TEACHER_Y, 2.3, '64 channels, 1.56M · not computed here', color=GRAY, head_color=GRAY, hatch='////')


STUDENT_Y = 0.5
section_frame(0.12, 1.16, STUDENT_COLOR, '#fdf4f3', 'MobileNetV2 3.37M (student): trained', align_right=True)
input_thumbnails(STUDENT_Y)
x, block_tops = 0.55, []
for color, h, _ in ENCODER_SHAPES:
    height = 0.07 + 0.055 * np.log2(h / 32); ww = 0.025 + 0.011 * np.log2(color / 8); depth = 0.22 * height
    cube(x, STUDENT_Y - height / 2 - depth / 2, ww, height, depth, GREEN)
    block_tops.append((x + (ww + depth) / 2, STUDENT_Y + height / 2 + depth / 2)); x += ww + depth + 0.035
encoder_right = x - 0.035
axes.text((0.55 + encoder_right) / 2, 0.22, 'MobileNetV2 CNN: 1.01M', ha='center', fontsize=LABEL_FONT_SIZE, weight='bold', color=INK)
adapter_positions = []
for block_x, block_top in block_tops[4:]:
    cube(block_x - 0.045, 0.74, 0.07, 0.09, 0.03, ORANGE); adapter_positions.append(block_x - 0.01)
    line([block_x, block_x], [block_top, 0.74], lw=0.5)
axes.text(block_tops[7][0] + 0.12, 0.79, '4 adapters\nLinear+LN, 0.80M', fontsize=SMALL_FONT_SIZE, va='center', color=GREY, linespacing=1.05)
arrow((encoder_right + 0.03, STUDENT_Y), (2.68, STUDENT_Y))
decoder_and_heads(STUDENT_Y, 0.8, 'copy of the teacher, trained')


LOSS_X, LOSS_Y, LOSS_WIDTH, LOSS_HEIGHT = 1.1, 1.22, 1.15, 0.3
label_box(LOSS_X, LOSS_Y, LOSS_WIDTH, LOSS_HEIGHT, '4 × (1 − cos)', '#fff1e0', LOSS_COLOR, fs=8)
loss_connections = [LOSS_X + 0.15 + i * (LOSS_WIDTH - 0.3) / 3 for i in range(4)]
for i, t in enumerate(FEATURE_LAYERS):
    teacher_tap_x = ENCODER_X + t * LAYER_SPACING + 0.022
    line([teacher_tap_x, teacher_tap_x], [TEACHER_Y - 0.2, 1.7], color=LOSS_COLOR); line([teacher_tap_x, loss_connections[i]], [1.7, 1.7], color=LOSS_COLOR)
    arrow((loss_connections[i], 1.7), (loss_connections[i], LOSS_Y + LOSS_HEIGHT + 0.025), color=LOSS_COLOR, ms=5)
for i, adapter_x in enumerate(adapter_positions):
    line([adapter_x, adapter_x], [0.86, 1.06], color=LOSS_COLOR); line([adapter_x, loss_connections[i]], [1.06, 1.06], color=LOSS_COLOR)
    arrow((loss_connections[i], 1.06), (loss_connections[i], LOSS_Y - 0.025), color=LOSS_COLOR, ms=5)
axes.text(LOSS_X + LOSS_WIDTH + 0.08, LOSS_Y + 0.1, 'token imitation at the 4 taps\n(1,024 values per position, cosine)',
        va='center', fontsize=SMALL_FONT_SIZE, color=LOSS_COLOR, linespacing=1.1)


SCORES_X, SCORES_Y = 4.52, 0.3
axes.add_patch(Rectangle((SCORES_X, SCORES_Y), 0.44, 0.38, fc='white', ec=INK, lw=0.5, zorder=5))
score_heights = np.random.default_rng(0).random(12) * 0.11 + 0.03; score_heights[3] = 0.32
for i, h in enumerate(score_heights):
    axes.add_patch(Rectangle((SCORES_X + 0.03 + i * 0.032, SCORES_Y + 0.02), 0.022, h, fc=STUDENT_COLOR if i == 3 else '#9a9a9a', ec='none', zorder=6))
axes.text(SCORES_X + 0.22, SCORES_Y - 0.04, 'candidate\nscores', ha='center', va='top', fontsize=SMALL_FONT_SIZE, color=GREY, linespacing=1.05)
arrow((4.3, STUDENT_Y), (SCORES_X - 0.02, STUDENT_Y))
label_box(4.5, 0.96, 0.7, 0.3, 'NLL', '#fff1e0', LOSS_COLOR, fs=8)
axes.text(4.85, 0.99, '−log p(true pos.)', ha='center', va='bottom', fontsize=5.1, color=LOSS_COLOR, zorder=10)
arrow((SCORES_X + 0.22, SCORES_Y + 0.4), (SCORES_X + 0.22, 0.93), color=LOSS_COLOR, lw=0.8)
label_box(4.5, 1.78, 0.96, 0.52, 'total loss\nNLL + 4 (1 − cos)', '#fde3c8', LOSS_COLOR, fs=6.4)
arrow((4.74, 1.28), (4.74, 1.75), color=LOSS_COLOR, lw=0.8)
line([LOSS_X + LOSS_WIDTH / 2, LOSS_X + LOSS_WIDTH / 2], [LOSS_Y + LOSS_HEIGHT + 0.0, LOSS_Y + LOSS_HEIGHT], color=LOSS_COLOR)
line([4.43, 4.43], [1.45, 2.04], color=LOSS_COLOR, lw=0.8)
line([LOSS_X + LOSS_WIDTH, 4.43], [1.45, 1.45], color=LOSS_COLOR, lw=0.8)
arrow((4.43, 2.04), (4.48, 2.04), color=LOSS_COLOR, lw=0.8)

line([5.33, 5.33], [1.76, 0.05], color=STUDENT_COLOR, lw=0.7, ls=(0, (3, 2)))
line([0.7, 5.33], [0.05, 0.05], color=STUDENT_COLOR, lw=0.7, ls=(0, (3, 2)))
for gradient_x in (0.95, 2.8):
    arrow((gradient_x, 0.05), (gradient_x, 0.12), color=STUDENT_COLOR, lw=0.6, ms=4)
axes.text(5.42, 0.62, 'gradient to the student only', fontsize=SMALL_FONT_SIZE, color=STUDENT_COLOR, rotation=90, va='center', ha='center')

args.out.mkdir(parents=True, exist_ok=True)
for extension in ('pdf', 'png'):
    output = args.out / f'warg_distillation_en.{extension}'
    figure.savefig(output, dpi=300, facecolor='white', bbox_inches='tight', pad_inches=0.02)
    print(output)
