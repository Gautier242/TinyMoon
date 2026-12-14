"""Render TinyMoon Figure 4 from the archived TinyNAS prediction."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import Polygon, Rectangle, FancyArrowPatch, Patch
import numpy as np

from lusnar_images import SKY, read_depth, read_image

SCRIPT_DIRECTORY = Path(__file__).parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--lusnar-root", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

example = json.loads((SCRIPT_DIRECTORY / "data/student-moon8-862.json").read_text())
with np.load(SCRIPT_DIRECTORY / "data/student-moon8-862.npz") as archive:
    scores = archive["score"]
layer_shapes = {l["name"]: l["out"] for l in example["layers"]}
assert example["pair"] == 862 and example["total"] == 973118

# (layer, C, H, (e, k) if searched)
encoder_layers = [("dino.details.0.0", 8, 512, None), ("dino.details.1.block.6", 16, 256, None),
       ("dino.downsampling.0.0.projection", 40, 128, (6, 3)), ("dino.downsampling.1.0.projection", 80, 64, (6, 3)),
       ("dino.context.0.0.projection", 80, 64, (4, 3)), ("dino.context.1.0.projection", 80, 64, (4, 3)),
       ("dino.context.2.0.projection", 80, 64, (6, 3)), ("dino.context.3.0.projection", 80, 64, (3, 5))]
decoder_layers = [("dpt.scratch.layer4_rn", 40, 32), ("dpt.scratch.refinenet4.out_conv", 40, 64),
       ("dpt.scratch.refinenet3.out_conv", 40, 128), ("dpt.scratch.refinenet2.out_conv", 40, 256),
       ("dpt.scratch.refinenet1.out_conv", 40, 512), ("dpt.head_1.output_conv2.2", 40, 1024)]
head_layers = [("graph_generator.feature_head.2", 8, 1024), ("graph_generator.reliability_head.2", 1, 1024)]
for n, channels, side_length, *_ in encoder_layers + decoder_layers + head_layers:
    assert layer_shapes[n][:2] == [channels, side_length], (n, layer_shapes[n])
for i in range(4):
    assert layer_shapes[f"dino.token_adapters.{i}.1"] == [4096, 408]  # 4096 tokens = 64 x 64

labels = dict(inputs="Inputs", enc="Shared CNN encoder (searched)", dec="DPT decoder", heads="Heads",
            out="Position search", rover="rover", depth="depth", tile="orbital tile",
            in_sub="1024² each · prior ±50 m",
            enc_sub=f"{example['parts']['dino'] / 1e3:.0f}K params · shared rover/map weights · replaces frozen DINOv3 (303.2 M)",
            taps="4 taps → Linear+LN → 408×64²", ctx="4 blocks 80×64²",
            dec_sub=f"{example['parts']['dpt'] / 1e3:.0f}K params (teacher: 64 channels, 1.56 M)",
            heads_sub=f"{example['parts']['graph_generator']} params · 256 nodes", desc="8-D descriptor", rel="reliability",
            out_sub="256×256 candidates · ±50 m", score="score map on the tile", best="Best map\nposition",
            err=f"error {example['err_full_grid_m']:.2f} m", fixed="fixed block",
            searched="searched block (kernel k, expansion e)", total=f"TinyNAS · {example['total']:,} params")

INK, GREY = "#222", "#555"
GREEN, ORANGE, TEAL, BLUE, LILAC = "#a8e0c8", "#f9c98b", "#bfe9f0", "#9fd0f0", "#d4c4f2"
plt.rcParams.update({"font.family": "DejaVu Sans"})
# Printed at the 5.5 in NeurIPS text width: point size on paper = size here x 5.5 / W (>= 6.3 pt for labels).
FIGURE_WIDTH, FIGURE_HEIGHT = 9.6, 5.75
figure = plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))
axes = figure.add_axes([0, 0, 1, 1])
axes.set_xlim(0, FIGURE_WIDTH); axes.set_ylim(0, FIGURE_HEIGHT); axes.set_aspect("equal"); axes.axis("off")
LABEL_FONT_SIZE, SUBTITLE_FONT_SIZE, TITLE_FONT_SIZE = 11, 10.5, 13.5
BLOCK_SCALE = 0.85       # block scale relative to the poster strip
ENCODER_BASELINE, DECODER_BASELINE = 4.25, 1.42
ENCODER_TITLE_Y, ENCODER_SUBTITLE_Y, ENCODER_TAPS_Y = 5.5, 3.08, 4.82   # row 1: titles, subtitles, tap bus
DECODER_TITLE_Y, DECODER_SUBTITLE_Y, DECODER_TAPS_Y = 2.72, 0.2, 2.45   # row 2


def block_dimensions(channels, side_length):
    height = (0.14 + 0.16 * np.log2(side_length / 32)) * BLOCK_SCALE
    width = (0.05 + 0.045 * np.log2(max(channels, 1))) * BLOCK_SCALE
    return width, height, 0.32 * height


def shade(color, factor):
    r, g, b, _ = to_rgba(color)
    return (r * factor, g * factor, b * factor)


def cube(x, y, width, height, depth, color):
    style = dict(ec=INK, lw=0.7, zorder=5, joinstyle="round")
    axes.add_patch(Polygon([(x, y + height), (x + depth, y + height + depth), (x + width + depth, y + height + depth), (x + width, y + height)], fc=color, **style))
    axes.add_patch(Polygon([(x + width, y), (x + width + depth, y + depth), (x + width + depth, y + height + depth), (x + width, y + height)],
                         fc=shade(color, 0.82), **style))
    axes.add_patch(Rectangle((x, y), width, height, fc=shade(color, 0.95), **style))


def block(x, base, channels, side_length, color, label, label_y):
    """Cube centred on `base`; label on a baseline shared by the whole row (no staggering, no overlaps)."""
    width, height, depth = block_dimensions(channels, side_length)
    cube(x, base - height / 2 - depth / 2, width, height, depth, color)
    axes.text(x + (width + depth) / 2, label_y, label, ha="center", va="top", fontsize=LABEL_FONT_SIZE, color=GREY, linespacing=1.1)
    return x + width + depth


def arrow(start, end, ms=9, lw=0.9):
    axes.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=INK, zorder=6,
                                 shrinkA=0, shrinkB=0))


def title(x, y, t, **style):
    axes.text(x, y, t, ha=style.pop("ha", "center"), va="center", fontsize=TITLE_FONT_SIZE, weight="bold", color=INK, **style)


def subtitle(x, y, t, **style):
    axes.text(x, y, t, ha=style.pop("ha", "center"), va="center", fontsize=SUBTITLE_FONT_SIZE, color=GREY, **style)


def image_panel(image, x, y, s, caption, **style):
    axes.imshow(image, extent=(x, x + s, y, y + s), zorder=3, **style)
    axes.add_patch(Rectangle((x, y), s, s, fc="none", ec=INK, lw=0.7, zorder=4))
    axes.text(x + s / 2, y - 0.07, caption, ha="center", va="top", fontsize=LABEL_FONT_SIZE, color=GREY)


def label_baseline(base, items):
    """Lowest bottom face of a row of cubes, minus a gap: the shared label baseline."""
    return min(base - block_dimensions(channels, side_length)[1] / 2 - block_dimensions(channels, side_length)[2] / 2 for channels, side_length in items) - 0.07


# ------------------------------------------------------------ row 1: inputs + searched encoder
INPUT_SIZE = 0.92
y0 = ENCODER_BASELINE - INPUT_SIZE / 2 + 0.04
rover_image, satellite_image = read_image(args.lusnar_root / example["images"]["rover"]), read_image(args.lusnar_root / example["images"]["satellite"])
depth_values = read_depth(args.lusnar_root / example["images"]["depth"])
depth_colormap = plt.get_cmap("viridis").copy(); depth_colormap.set_bad("#e8e8e8")
INPUT_POSITIONS = (0.08, 1.1, 2.12)
image_panel(rover_image, INPUT_POSITIONS[0], y0, INPUT_SIZE, labels["rover"])
image_panel(np.ma.masked_where(depth_values >= SKY, depth_values), INPUT_POSITIONS[1], y0, INPUT_SIZE, labels["depth"], cmap=depth_colormap, vmin=0, vmax=30)
image_panel(satellite_image, INPUT_POSITIONS[2], y0, INPUT_SIZE, labels["tile"])
center_x, center_y = example["init_px"]
search_half_width = abs(example["sat_px_per_world_plus_y"][0])
image_scale = INPUT_SIZE / 1024
axes.add_patch(Rectangle((INPUT_POSITIONS[2] + (center_x - search_half_width) * image_scale, y0 + INPUT_SIZE - (center_y + search_half_width) * image_scale), 2 * search_half_width * image_scale, 2 * search_half_width * image_scale,
                       fc="none", ec="white", lw=0.8, ls="--", zorder=5))
axes.plot(INPUT_POSITIONS[2] + center_x * image_scale, y0 + INPUT_SIZE - center_y * image_scale, "+", color="white", ms=7, mew=1.4, zorder=5)
title(INPUT_POSITIONS[0], ENCODER_TITLE_Y, labels["inputs"], ha="left")
subtitle(INPUT_POSITIONS[0], ENCODER_SUBTITLE_Y, labels["in_sub"], ha="left")

ENCODER_START_X, PITCH = 3.45, 0.755
arrow((INPUT_POSITIONS[2] + INPUT_SIZE + 0.1, ENCODER_BASELINE), (ENCODER_START_X - 0.06, ENCODER_BASELINE))
label_y = label_baseline(ENCODER_BASELINE, [(channels, side_length) for _, channels, side_length, _ in encoder_layers])
tops = []
for i, (_, channels, side_length, expansion_and_kernel) in enumerate(encoder_layers):
    x = ENCODER_START_X + i * PITCH
    width, height, depth = block_dimensions(channels, side_length)
    label = f"{channels}×{side_length}²" + (f"\nk{expansion_and_kernel[1]} e{expansion_and_kernel[0]}" if expansion_and_kernel else "")
    block_right = block(x + (PITCH - 0.2 - width - depth) / 2, ENCODER_BASELINE, channels, side_length, ORANGE if expansion_and_kernel else GREEN, label, label_y)
    if i >= 4:
        tops.append(block_right - depth - width / 2)
    if i < len(encoder_layers) - 1:
        arrow((block_right + 0.02, ENCODER_BASELINE), (ENCODER_START_X + (i + 1) * PITCH + (PITCH - 0.2 - sum(block_dimensions(*encoder_layers[i + 1][1:3])[0::2])) / 2 - 0.03, ENCODER_BASELINE))
encoder_right = block_right
title(ENCODER_START_X - 0.05, ENCODER_TITLE_Y, labels["enc"], ha="left")
subtitle(ENCODER_START_X - 0.05, ENCODER_SUBTITLE_Y, labels["enc_sub"], ha="left")
axes.legend(handles=[Patch(fc=GREEN, ec=INK, lw=0.6, label=labels["fixed"]), Patch(fc=ORANGE, ec=INK, lw=0.6, label=labels["searched"])],
          loc="center right", ncol=2, bbox_to_anchor=(FIGURE_WIDTH - 0.05, 5.13), bbox_transform=axes.transData, fontsize=LABEL_FONT_SIZE,
          frameon=False, handlelength=1.1, borderaxespad=0, labelspacing=0.25)

# taps: up to a bus, along to the right edge, down to row 2, along over the decoder
routing_right = FIGURE_WIDTH - 0.07
for t in tops:
    axes.plot([t, t], [ENCODER_BASELINE + 0.2, ENCODER_TAPS_Y], color=INK, lw=0.7, zorder=2)
axes.plot([tops[0], routing_right, routing_right], [ENCODER_TAPS_Y, ENCODER_TAPS_Y, DECODER_TAPS_Y], color=INK, lw=0.7, zorder=2)
axes.text(tops[0] - 0.08, ENCODER_TAPS_Y, labels["taps"], ha="right", va="center", fontsize=LABEL_FONT_SIZE, color=GREY)

# ------------------------------------------------------------ row 2: decoder, heads, position search
DECODER_START_X, DECODER_SPACING = 0.12, 0.79
label_y = label_baseline(DECODER_BASELINE, [(channels, side_length) for _, channels, side_length in decoder_layers])
decoder_connections = []
for i, (_, channels, side_length) in enumerate(decoder_layers):
    width, height, depth = block_dimensions(channels, side_length)
    x = DECODER_START_X + i * DECODER_SPACING + (DECODER_SPACING - 0.18 - width - depth) / 2
    block_right = block(x, DECODER_BASELINE, channels, side_length, BLUE if i < 5 else TEAL, f"{channels}×{side_length}²", label_y)
    decoder_connections.append((x + width / 2 + depth / 2, DECODER_BASELINE + height / 2 + depth / 2 + 0.02))
    if i < 5:
        next_width, next_height, next_depth = block_dimensions(*decoder_layers[i + 1][1:3])
        arrow((block_right + 0.02, DECODER_BASELINE), (DECODER_START_X + (i + 1) * DECODER_SPACING + (DECODER_SPACING - 0.18 - next_width - next_depth) / 2 - 0.03, DECODER_BASELINE))
decoder_right = block_right
axes.plot([decoder_connections[0][0], routing_right], [DECODER_TAPS_Y, DECODER_TAPS_Y], color=INK, lw=0.7, zorder=2)
for decoder_x, connection_y in decoder_connections[:4]:
    arrow((decoder_x, DECODER_TAPS_Y), (decoder_x, connection_y), ms=7, lw=0.7)
title(DECODER_START_X + 3 * DECODER_SPACING, DECODER_TITLE_Y + 0.06, labels["dec"], bbox=dict(fc="white", ec="none", pad=1))
subtitle(DECODER_START_X, DECODER_SUBTITLE_Y, labels["dec_sub"], ha="left")

x = decoder_right + 0.38
descriptor_y, reliability_y = DECODER_BASELINE + 0.42, DECODER_BASELINE - 0.42
axes.plot([decoder_right + 0.03, x - 0.12], [DECODER_BASELINE, DECODER_BASELINE], color=INK, lw=0.9)
axes.plot([x - 0.12, x - 0.12], [reliability_y, descriptor_y], color=INK, lw=0.9)
for head_y, (_, channels, side_length), color, label in ((descriptor_y, head_layers[0], LILAC, labels["desc"]), (reliability_y, head_layers[1], "#ead9f7", labels["rel"])):
    width, height, depth = block_dimensions(channels, side_length)
    s = 0.36 / height
    arrow((x - 0.12, head_y), (x - 0.02, head_y))
    cube(x, head_y - 0.18 - depth * s / 2, width, 0.36, depth * s, color)
    axes.text(x + width + depth * s + 0.07, head_y, f"{label}\n{channels}×1024²", ha="left", va="center", fontsize=LABEL_FONT_SIZE, color=INK)
heads_x = x
heads_end = x + 1.55
title(heads_x + 0.75, DECODER_TITLE_Y + 0.06, labels["heads"], bbox=dict(fc="white", ec="none", pad=1))

output_x = heads_end + 0.36
axes.plot([heads_end - 0.06, heads_end + 0.08, heads_end + 0.08, heads_end - 0.06], [descriptor_y, descriptor_y, reliability_y, reliability_y], color=INK, lw=0.9)
arrow((heads_end + 0.08, DECODER_BASELINE), (output_x - 0.04, DECODER_BASELINE))
crop_radius = search_half_width
padding = int(crop_radius) + 2
padded = np.pad(satellite_image, ((padding, padding), (padding, padding), (0, 0)), constant_values=255)
crop = padded[int(center_y - crop_radius) + padding:int(center_y + crop_radius) + padding, int(center_x - crop_radius) + padding:int(center_x + crop_radius) + padding]
OUTPUT_SIZE = 1.4
output_y = DECODER_BASELINE - OUTPUT_SIZE / 2 + 0.05
axes.imshow(crop, extent=(output_x, output_x + OUTPUT_SIZE, output_y, output_y + OUTPUT_SIZE), zorder=3)
world_x_pixels, world_y_pixels = example["sat_px_per_world_plus_x"], example["sat_px_per_world_plus_y"]
grid_edges = np.linspace(-1, 1, 257); world_grid_x, world_grid_y = np.meshgrid(grid_edges, grid_edges, indexing="ij")
pixel_grid_x = center_x + world_y_pixels[0] * world_grid_y + world_x_pixels[0] * world_grid_x; pixel_grid_y = center_y + world_y_pixels[1] * world_grid_y + world_x_pixels[1] * world_grid_x
to_x = lambda u: output_x + (u - (center_x - crop_radius)) / (2 * crop_radius) * OUTPUT_SIZE
to_y = lambda v: output_y + OUTPUT_SIZE - (v - (center_y - crop_radius)) / (2 * crop_radius) * OUTPUT_SIZE
# Robust scaling: min-max let one peak flatten the map into a pale wash; show only the top decile of candidates.
score_lower, score_upper = np.percentile(scores, [90, 99.9])
n = np.clip((scores - score_lower) / (score_upper - score_lower), 0, 1)
rgba = plt.get_cmap("inferno")(0.35 + 0.65 * n)
rgba[..., 3] = 0.9 * n ** 0.8
axes.pcolormesh(to_x(pixel_grid_x), to_y(pixel_grid_y), rgba.transpose(1, 0, 2), shading="flat", zorder=4, rasterized=True)
axes.add_patch(Rectangle((output_x, output_y), OUTPUT_SIZE, OUTPUT_SIZE, fc="none", ec=INK, lw=0.7, zorder=6))
prediction_x, prediction_y = example["pred_px"]
axes.plot(to_x(prediction_x), to_y(prediction_y), "o", ms=12, mfc="none", mec="#3fd2ff", mew=1.8, zorder=7)
axes.text(output_x + OUTPUT_SIZE / 2, output_y - 0.07, labels["score"], ha="center", va="top", fontsize=LABEL_FONT_SIZE, color=GREY)
axes.text(output_x + OUTPUT_SIZE + 0.1, DECODER_BASELINE + 0.25, labels["best"], ha="left", va="center", fontsize=12, weight="bold", color=INK)
axes.text(output_x + OUTPUT_SIZE + 0.1, DECODER_BASELINE - 0.3, labels["err"], ha="left", va="center", fontsize=LABEL_FONT_SIZE, color=GREY)
title(output_x + OUTPUT_SIZE / 2 + 0.35, DECODER_TITLE_Y + 0.06, labels["out"], bbox=dict(fc="white", ec="none", pad=1))
subtitle(FIGURE_WIDTH - 0.07, DECODER_SUBTITLE_Y, labels["heads_sub"] + "   ·   " + labels["out_sub"], ha="right")

args.out.mkdir(parents=True, exist_ok=True)
for extension in ("pdf", "png"):
    figure.savefig(args.out / f"warg_tinynas_architecture_en.{extension}", dpi=300, facecolor="white")
print("ok, right edge used:", round(output_x + OUTPUT_SIZE + 1.25, 2), "of", FIGURE_WIDTH, "| encoder end", round(encoder_right, 2))
