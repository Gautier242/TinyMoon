"""Reproduce the rover-only activation estimates for the TinyNAS 973K student."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

import tiled_inference as tiles
from run import ROOT, load_pairs, dataset, model_and_config
import tinynas_supernet as tinynas


class FixedBlock(tinynas.ElasticBlock):
    """Call the convolution modules directly so the tile profiler sees their costs."""

    def forward(self, inputs):
        expanded = F.relu6(self.bn1(self.expansion(inputs)))
        projected = self.bn3(self.projection(F.relu6(self.bn2(self.depthwise(expanded)))))
        return projected + inputs if self.use_residual else projected


class TiledEncoder(nn.Module):
    """Expose the extracted subnet stages using the tiled encoder's interface."""

    def __init__(self, encoder):
        super().__init__()
        for block in encoder.modules():
            if isinstance(block, tinynas.ElasticBlock):
                expand, kernel = block.active_kernel
                if block.in_width * expand != block.expansion.out_channels or kernel != block.depthwise.kernel_size[0]:
                    raise ValueError("Extract the subnet before profiling tiles.")
                block.__class__ = FixedBlock
        stages = len(encoder.downsampling)
        self.details = encoder.details
        self.token_adapters = encoder.token_adapters
        self.downsampling = nn.Sequential(*(
            nn.Sequential(*stage[:depth]) for stage, depth in zip(encoder.downsampling, encoder.active_depths[:stages])
        ))
        self.context = nn.ModuleList(
            nn.Sequential(*group[:depth]) for group, depth in zip(encoder.context, encoder.active_depths[stages:])
        )
        self.taps = tuple(range(len(self.context)))
        self.image_mean = encoder.image_mean
        self.image_std = encoder.image_std
        self.normalized_input = encoder.normalized_input
        self.get_intermediate_layers = encoder.get_intermediate_layers


@torch.inference_mode()
def measure(model, image, widths, cuts):
    resolution = image.shape[-1]
    rows = []
    for tile_side in widths:
        for prefix_stride in cuts:
            memory = tiles.MemoryTracker()
            tiles.tiled_photo_pass(model, image, tile_side, prefix_stride, memory)
            rows.append({"photo_px": resolution, "tile_px": tile_side, "prefix_stride": prefix_stride,
                         "peak_activation_bytes_at_int8": memory.peak, "peak_layer": memory.location,
                         "macs_per_rover_image": sum(memory.macs.values())})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--project", type=Path, default=ROOT)
    parser.add_argument("--resolutions", type=int, nargs="+", choices=(1024, 768, 512, 384, 256),
                        default=(1024, 768, 512, 384, 256))
    parser.add_argument("--tiles", type=int, nargs="+", choices=(32, 64, 128, 256), default=(32, 64, 128, 256))
    parser.add_argument("--prefix-strides", type=int, nargs="+", choices=(8, 16), default=(8, 16))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive.")
    torch.set_num_threads(args.threads)
    model, config = model_and_config(args.project.resolve(), "973K", args.checkpoint, torch.device("cpu"), 256)
    model.dino = TiledEncoder(model.dino).eval()
    with redirect_stdout(sys.stderr):
        pairs, _ = load_pairs(args.project.resolve(), False, 42, {})
    rows = []
    for resolution in args.resolutions:
        widths = [width for width in args.tiles if width <= resolution and (width != 32 or resolution <= 512)]
        data = dataset(pairs["val"], config, resolution, 1)
        image = data.collate_fn([data[0]])["input"]["left_image"]
        rows.extend(measure(model, image, widths, args.prefix_strides))
    targets = {"Alif Ensemble E7": 13_500_000, "STM32N6": 4_200_000, "i.MX RT1170": 2 << 20,
               "STM32H743": 512 << 10, "STM32F746": 320 << 10}
    selected = {}
    for target, ram in targets.items():
        fits = (row for row in rows if row["peak_activation_bytes_at_int8"] <= 0.8 * ram)
        selected[target] = max(fits, key=lambda row: (row["photo_px"], -row["macs_per_rover_image"]), default=None)
    print(json.dumps({"tested_configurations": rows, "selected_by_target": selected}, indent=2))


if __name__ == "__main__":
    main()
