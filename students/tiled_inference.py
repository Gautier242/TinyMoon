"""Run the tiled rover branch for SRAM and MAC estimates."""
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class FeatureMapSpec:
    t: torch.Tensor   # (1, C, h, w): values on [y0, y0 + h) × [x0, x0 + w)
    y0: int
    x0: int
    N: int            # side of the global map


def _extract(feature_map, y0, y1, x0, x1):
    """Values of feature_map on [y0, y1) × [x0, x1), zero outside the global map (convolution padding)."""
    height, width = feature_map.t.shape[-2:]
    row_start, row_end = max(y0, feature_map.y0), min(y1, feature_map.y0 + height)
    col_start, col_end = max(x0, feature_map.x0), min(x1, feature_map.x0 + width)
    # Outside the held region but inside the global map: halo too small (only tests trigger this).
    assert _BORDER or (row_start == max(y0, 0) and row_end == min(y1, feature_map.N) and col_start == max(x0, 0) and col_end == min(x1, feature_map.N)), \
        'required region not covered'
    tile_output = feature_map.t[..., row_start - feature_map.y0:row_end - feature_map.y0, col_start - feature_map.x0:col_end - feature_map.x0]
    return F.pad(tile_output, (col_start - x0, x1 - col_end, row_start - y0, y1 - row_end))


_BORDER = 0  # tests: reducing each convolution halo by 1 must break the equivalence


def source(start, stop, input_size, output_size):
    """Source rows [first, last) of an align_corners=True interpolation n → m for outputs [a, b)."""
    i0, i1, _ = _indices(start, stop, input_size, output_size)
    return int(i0.min()), int(i1.max()) + 1


def _indices(start, stop, input_size, output_size):
    # Same computation as the PyTorch CPU kernel: scale (n-1)/(m-1) in float32, truncated index.
    scale_index = torch.tensor(input_size - 1, dtype=torch.float32) / (output_size - 1) if output_size > 1 else torch.tensor(0.)
    source_position = torch.arange(start, stop, dtype=torch.float32) * scale_index
    i0 = source_position.long().clamp(max=input_size - 1)
    i1 = torch.where(i0 < input_size - 1, i0 + 1, i0)
    return i0, i1, (source_position - i0).clamp(0, 1)


def interpolate(feature_map, output_size, rect):
    """Bilinear align_corners=True interpolation of the global map feature_map (side feature_map.N) to side m, on rect."""
    y0, y1, x0, x1 = rect
    iy0, iy1, wy = _indices(y0, y1, feature_map.N, output_size)
    ix0, ix1, wx = _indices(x0, x1, feature_map.N, output_size)
    values = feature_map.t
    rows = values[..., iy0 - feature_map.y0, :] * (1 - wy)[:, None] + values[..., iy1 - feature_map.y0, :] * wy[:, None]
    output = rows[..., ix0 - feature_map.x0] * (1 - wx) + rows[..., ix1 - feature_map.x0] * wx
    return FeatureMapSpec(output, y0, x0, output_size)


class MemoryTracker:
    """Live buffers at 1 byte per element (int8), measured on the real execution, and MACs per phase.

    A tracked tensor counts as long as Python holds it (reference counting): the peak of a layer is
    held buffers + input + output (lecture 10 p. 23 model, extended to buffers that survive).
    ReLU, GELU, BN and padding are not tracked: fused into the layer on an MCU.
    """

    def __init__(self):
        self.live_tensors, self.current, self.peak, self.location = {}, 0, 0, ''
        self.macs, self.phase = {}, ''

    def follow(self, tensor, name):
        import weakref
        if id(tensor) not in self.live_tensors:
            self.live_tensors[id(tensor)] = tensor.numel()
            self.current += tensor.numel()
            weakref.finalize(tensor, self._release, id(tensor))
        self.record_activation(name)
        return tensor

    def _release(self, key):
        self.current -= self.live_tensors.pop(key)

    def record_activation(self, name, extra=0):
        if self.current + extra > self.peak:
            self.peak, self.location = self.current + extra, name

    def count_operations(self, macs):
        self.macs[self.phase] = self.macs.get(self.phase, 0) + int(macs)


def _grow(rect, margin, map_side):
    margin = max(0, margin - _BORDER) if margin else 0
    return max(rect[0] - margin, 0), min(rect[1] + margin, map_side), max(rect[2] - margin, 0), min(rect[3] + margin, map_side)


def _union(rects):
    return min(rect[0] for rect in rects), max(rect[1] for rect in rects), min(rect[2] for rect in rects), max(rect[3] for rect in rects)


def _source_rect(rect, input_size, output_size):
    return (*source(rect[0], rect[1], input_size, output_size), *source(rect[2], rect[3], input_size, output_size))


def conv(conv_layer, feature_map, rect, memory, name):
    """Stride-1 2D conv (padding k//2) of map c, computed only on rect."""
    half_kernel = conv_layer.kernel_size[0] // 2
    y0, y1, x0, x1 = rect
    output = F.conv2d(_extract(feature_map, y0 - half_kernel, y1 + half_kernel, x0 - half_kernel, x1 + half_kernel), conv_layer.weight, conv_layer.bias)
    memory.count_operations(output.numel() * conv_layer.weight[0].numel())
    return FeatureMapSpec(memory.follow(output, name), y0, x0, feature_map.N)


def transposed_convolution(layer, feature_map, rect, memory, name):
    """Non-overlapping ConvTranspose (kernel = stride): each output reads a single input pixel."""
    stride = layer.stride[0]
    y0, y1, x0, x1 = rect
    input_y0, input_x0 = y0 // stride, x0 // stride
    input_features = _extract(feature_map, input_y0, (y1 - 1) // stride + 1, input_x0, (x1 - 1) // stride + 1)
    output = F.conv_transpose2d(input_features, layer.weight, layer.bias, stride=stride)[..., y0 - stride * input_y0:y1 - stride * input_y0, x0 - stride * input_x0:x1 - stride * input_x0]
    memory.count_operations(output.numel() * layer.in_channels)
    return FeatureMapSpec(memory.follow(output, name), y0, x0, feature_map.N * stride)


def _relu(feature_map):
    return FeatureMapSpec(F.relu(feature_map.t), feature_map.y0, feature_map.x0, feature_map.N)


def rcu(unit, feature_map, rect, memory, name):
    """DPT ResidualConvUnit (no BN) on rect: conv2(relu(conv1(relu(x)))) + x."""
    hidden = conv(unit.conv1, _relu(feature_map), _grow(rect, 1, feature_map.N), memory, name + '.conv1')
    output = conv(unit.conv2, _relu(hidden), rect, memory, name + '.conv2')
    del hidden
    output.t += _extract(feature_map, *rect)
    return output


def _full_map(tensor):
    return FeatureMapSpec(tensor, 0, 0, tensor.shape[-1])


def _whole_map(feature_map):
    return 0, feature_map.N, 0, feature_map.N


def held_part(dpt, projections, image_side, memory, graph_generator=None):
    """DPT stages at strides 32, 16 and 8, held whole, from the outputs of projects (stride 16).

    Returns p0 (projections[0], read by resize_layers[0] in the tiles), z8 (output of resConfUnit2 of
    refinenet2, before its interpolation to stride 4) and the stride-8 head: scale_8, or, if the
    graph_generator is given, directly its nodes (nodes_8), to free scale_8 before refinenet2.
    The list projections is emptied: the caller does not keep them.
    """
    scratch, grid_side = dpt.scratch, image_side // 16
    p0, p1, p2, p3 = (_full_map(memory.follow(p, f'projects.{i}')) for i, p in enumerate(projections))
    projections.clear()
    resized_1 = transposed_convolution(dpt.resize_layers[1], p1, (0, 2 * grid_side, 0, 2 * grid_side), memory, 'resize_layers.1')
    del p1
    layer2 = conv(scratch.layer2_rn, resized_1, _whole_map(resized_1), memory, 'layer2_rn')
    del resized_1
    resized_3 = F.conv2d(p3.t, dpt.resize_layers[3].weight, dpt.resize_layers[3].bias, stride=2, padding=1)
    memory.count_operations(resized_3.numel() * dpt.resize_layers[3].weight[0].numel())
    resized_3 = _full_map(memory.follow(resized_3, 'resize_layers.3'))
    del p3
    layer4 = conv(scratch.layer4_rn, resized_3, _whole_map(resized_3), memory, 'layer4_rn')
    del resized_3
    layer3 = conv(scratch.layer3_rn, p2, _whole_map(p2), memory, 'layer3_rn')
    del p2
    path4 = _fusion(scratch.refinenet4, layer4, None, grid_side, memory, 'refinenet4')
    del layer4
    path3 = _fusion(scratch.refinenet3, path4, layer3, 2 * grid_side, memory, 'refinenet3')
    del path4, layer3
    scale_8 = _head(dpt.head_1_8, path3, _whole_map(path3), memory, 'head_1_8')
    head_scale_8 = dict(scale_8=scale_8.t) if graph_generator is None else dict(nodes_8=_integer_nodes(graph_generator, scale_8, memory))
    del scale_8
    fused_2 = rcu(scratch.refinenet2.resConfUnit1, layer2, _whole_map(layer2), memory, 'refinenet2.resConfUnit1')
    del layer2
    fused_2.t += path3.t
    del path3
    z8 = rcu(scratch.refinenet2.resConfUnit2, fused_2, _whole_map(fused_2), memory, 'refinenet2.resConfUnit2')
    return dict(p0=p0, z8=z8, **head_scale_8)


def _fusion(block, main_path, skip_path, output_size, memory, name):
    """Whole FeatureFusionBlock: (x0 + RCU1(x1)), RCU2, interpolation to m, out_conv."""
    if skip_path is not None:
        summed = rcu(block.resConfUnit1, skip_path, _whole_map(skip_path), memory, name + '.resConfUnit1')
        summed.t += main_path.t
    else:
        summed = main_path
    refined = rcu(block.resConfUnit2, summed, _whole_map(summed), memory, name + '.resConfUnit2')
    del summed
    upsampled = interpolate(refined, output_size, (0, output_size, 0, output_size))
    memory.follow(upsampled.t, name + '.interpolation')
    del refined
    return conv(block.out_conv, upsampled, _whole_map(upsampled), memory, name + '.out_conv')


def _head(head, feature_map, rect, memory, name):
    """DPTOutputHead without interpolation on rect: 3×3 conv, 3×3 conv, ReLU, 1×1 conv."""
    hidden = conv(head.output_conv1, feature_map, _grow(rect, 1, feature_map.N), memory, name + '.output_conv1')
    middle = conv(head.output_conv2[0], hidden, rect, memory, name + '.output_conv2.0')
    del hidden
    return conv(head.output_conv2[2], _relu(middle), rect, memory, name + '.output_conv2.2')


def tile_outputs(dpt, held_bytes, tile_rect, needed_regions, image_side, memory):
    """Outputs scale_s (s in needed_regions ⊂ {1, 2, 4}) of the DPT on tile r4 (rectangle at stride 4).

    Required regions computed backwards (exact halo); forward computation on those regions only.
    """
    scratch = dpt.scratch
    side_4, side_2, side_1 = image_side // 4, image_side // 2, image_side
    out_rect_4, out_rect_2, out_rect_1 = tile_rect, tuple(2 * v for v in tile_rect), tuple(4 * v for v in tile_rect)
    needed_p1, needed_p2 = [], []
    if 1 in needed_regions:
        head1_rect = _grow(out_rect_1, 1, side_1)                      # head_1.output_conv2.0 (3×3, stride 1)
        head1_source_rect = _source_rect(head1_rect, side_2, side_1)                 # interpolation R/2 → R
        needed_p1.append(_grow(head1_source_rect, 1, side_2))         # head_1.output_conv1 (3×3, stride 2)
    if 2 in needed_regions:
        needed_p1.append(_grow(out_rect_2, 2, side_2))         # head_1_2: two 3×3
    if needed_p1:
        refine1_rect = _union(needed_p1)
        refine1_source_rect = _source_rect(refine1_rect, side_4, side_2)                 # ×2 interpolation of refinenet1
        unit2_rect = _grow(refine1_source_rect, 2, side_4)                      # resConfUnit2: two 3×3
        unit1_rect = _grow(unit2_rect, 2, side_4)                      # resConfUnit1: two 3×3
        needed_p2.append(unit2_rect)
    if 4 in needed_regions:
        needed_p2.append(_grow(out_rect_4, 2, side_4))         # head_1_4: two 3×3
    refine2_rect = _union(needed_p2)
    fused = interpolate(held_bytes['z8'], side_4, refine2_rect)               # interpolation of refinenet2 (stride 8 → 4)
    memory.follow(fused.t, 'refinenet2.interpolation')
    path_2 = conv(scratch.refinenet2.out_conv, fused, refine2_rect, memory, 'refinenet2.out_conv')
    del fused
    outputs = {}
    if 4 in needed_regions:
        outputs[4] = _head(dpt.head_1_4, path_2, out_rect_4, memory, 'head_1_4')
    if not needed_p1:
        return outputs
    resized_0 = transposed_convolution(dpt.resize_layers[0], held_bytes['p0'], _grow(unit1_rect, 1, side_4), memory, 'resize_layers.0')
    layer1_map = conv(scratch.layer1_rn, resized_0, unit1_rect, memory, 'layer1_rn')
    del resized_0
    y = rcu(scratch.refinenet1.resConfUnit1, layer1_map, unit2_rect, memory, 'refinenet1.resConfUnit1')
    del layer1_map
    y.t += _extract(path_2, *unit2_rect)
    del path_2
    fused = rcu(scratch.refinenet1.resConfUnit2, y, refine1_source_rect, memory, 'refinenet1.resConfUnit2')
    del y
    upsampled = interpolate(fused, side_2, refine1_rect)
    memory.follow(upsampled.t, 'refinenet1.interpolation')
    del fused
    path_1 = conv(scratch.refinenet1.out_conv, upsampled, refine1_rect, memory, 'refinenet1.out_conv')
    del upsampled
    if 2 in needed_regions:
        outputs[2] = _head(dpt.head_1_2, path_1, out_rect_2, memory, 'head_1_2')
    if 1 in needed_regions:
        head_hidden = conv(dpt.head_1.output_conv1, path_1, head1_source_rect, memory, 'head_1.output_conv1')
        del path_1
        upsampled = interpolate(head_hidden, side_1, head1_rect)
        memory.follow(upsampled.t, 'head_1.interpolation')
        del head_hidden
        head_middle = conv(dpt.head_1.output_conv2[0], upsampled, out_rect_1, memory, 'head_1.output_conv2.0')
        del upsampled
        outputs[1] = conv(dpt.head_1.output_conv2[2], _relu(head_middle), out_rect_1, memory, 'head_1.output_conv2.2')
    return outputs


# ------------------------------------------------------------------ encoder: tiled prefix, whole stride 16
def prefix_chain(encoder, prefix_stride):
    """Encoder prefix up to stride `prefix_stride` (8 or 16): stem, details, downsampling[0] (, downsampling[1])."""
    return torch.nn.Sequential(*encoder.details, *encoder.downsampling[:1 if prefix_stride == 8 else 2])


def chain_halo(chain):
    """(halo, stride): receptive field radius in input pixels, rounded to the output stride of the chain."""
    radius, stride = 0, 1
    for module in chain.modules():
        if isinstance(module, torch.nn.Conv2d):
            radius += (module.kernel_size[0] // 2) * stride
            stride *= module.stride[0]
    return -(-radius // stride) * stride, stride


def run_chain_by_tiles(chain, image, stride, halo, tile, memory):
    """Run a convolution chain over input tiles of `tile` px (MCUNetV2); the output is assembled at stride `stride`.

    The start of each crop is a multiple of the stride: the convolution grid is that of the whole
    image; at the image border, the convolution applies its own padding, as on the whole image.
    """
    grid_side, tile_side = image.shape[-1] // stride, max(1, tile // stride)
    output = None
    for y in range(0, grid_side, tile_side):
        y_end = min(y + tile_side, grid_side)
        top, bottom = max(0, stride * y - halo), min(image.shape[-2], stride * y_end + halo)
        for x in range(0, grid_side, tile_side):
            x_end = min(x + tile_side, grid_side)
            left, right = max(0, stride * x - halo), min(image.shape[-1], stride * x_end + halo)
            chunk = chain(image[..., top:bottom, left:right])
            if output is None:
                output = memory.follow(chunk.new_empty(1, chunk.shape[1], grid_side, grid_side), 'assembled prefix')
            dy, dx = y - top // stride, x - left // stride
            output[..., y:y_end, x:x_end] = chunk[..., dy:dy + y_end - y, dx:dx + x_end - x]
            del chunk
    return output


class _ModuleTracker:
    """Hooks on Conv2d/Linear: input and output tracked, MACs counted as in profiler_mcu."""

    def __init__(self, modules, memory):
        self.memory, self.hooks = memory, []
        for root in modules:
            for name, module in root.named_modules():
                if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
                    self.hooks.append(module.register_forward_hook(self._hook(name)))

    def _hook(self, name):
        def hook(module, inputs, output):
            per_output = module.in_features if isinstance(module, torch.nn.Linear) else module.weight[0].numel()
            self.memory.count_operations(output.numel() * per_output)
            self.memory.follow(inputs[0], name + ' (input)')
            self.memory.follow(output, name)
        return hook

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for h in self.hooks:
            h.remove()


def _project(adapter, projection, feature_map, memory, name):
    """Adapter (Linear + LayerNorm) then projects[i], token row by row: per-token operations,
    hence exact; the 1,024 token channels are never materialized for the whole grid.
    """
    grid_side = feature_map.shape[-1]
    output = None
    for y in range(grid_side):
        tokens = adapter(feature_map[..., y, :].transpose(1, 2))
        row_output = projection(tokens.transpose(1, 2).reshape(1, -1, 1, grid_side))
        del tokens
        if output is None:
            output = memory.follow(row_output.new_empty(1, row_output.shape[1], grid_side, grid_side), name)
        output[..., y:y + 1, :] = row_output
        del row_output
    return output


def tiled_encoder(encoder, dpt, image, tile, prefix_stride, memory):
    """Outputs of projects (stride 16): tiled prefix up to stride `prefix_stride`, the rest whole."""
    assert not encoder.normalized_input, 'per-image normalization: global statistics, cannot be tiled here'
    normalized = (image - encoder.image_mean) / encoder.image_std
    chain = prefix_chain(encoder, prefix_stride)
    halo, stride = chain_halo(chain)
    projections = []
    with _ModuleTracker([encoder, dpt.projects], memory):
        feature_map = run_chain_by_tiles(chain, normalized, stride, halo, tile, memory)
        del normalized
        for block in encoder.downsampling[len(chain) - 2:]:
            feature_map = block(feature_map)
        for i, block in enumerate(encoder.context):
            feature_map = block(feature_map)
            if i in encoder.taps:
                tap_index = len(projections)
                projections.append(_project(encoder.token_adapters[tap_index], dpt.projects[tap_index], feature_map, memory, f'projects.{tap_index}'))
    return projections


# ------------------------------------------------------------------ nodes: two passes over the tiles
def _pointwise(head, feature_map, memory, name):
    """1×1 head of the graph_generator (conv, GELU, conv) over the whole region of c."""
    for i, layer in enumerate(head):
        if isinstance(layer, torch.nn.Conv2d):
            height, width = feature_map.t.shape[-2:]
            feature_map = conv(layer, feature_map, (feature_map.y0, feature_map.y0 + height, feature_map.x0, feature_map.x0 + width), memory, f'{name}.{i}')
        else:
            feature_map = FeatureMapSpec(layer(feature_map.t), feature_map.y0, feature_map.x0, feature_map.N)
    return feature_map


def _selection(graph_generator, reliability_head, memory, name):
    """Border mask, NMS and top-k of GraphGenerator.forward_left_featmaps, on the whole map."""
    height, width = reliability_head.shape[-2:]
    border = max(1, height // 64)
    memory.record_activation(name, extra=2 * height * width // 8)   # NMS: two binary masks of the map (1 bit per pixel)
    suppressed = graph_generator.simple_nms(graph_generator.mask_borders(reliability_head, border=border, mask_val='-inf'), nms_radius=border, mask_val='-inf')
    values, indices = torch.topk(suppressed.flatten(2), graph_generator.num_nodes, dim=2)
    y, x = indices // width, indices % width
    xy = torch.stack([(x.float() / (width - 1)) * 2 - 1, (y.float() / (height - 1)) * 2 - 1], dim=-1)
    return xy, values


def _integer_nodes(graph_generator, feature_map, memory):
    """Nodes of a scale held whole (stride 8): same operations as forward_left_featmaps."""
    xy, reliabilities = _selection(graph_generator, _pointwise(graph_generator.reliability_head, feature_map, memory, 'reliability_head 1/8').t, memory, 'nms 1/8')
    descriptor_features = _pointwise(graph_generator.feature_head, feature_map, memory, 'feature_head 1/8').t
    descriptor_map = F.grid_sample(descriptor_features, xy, mode='bilinear', align_corners=False).squeeze(2).permute(0, 2, 1)
    return xy, reliabilities, descriptor_map


def _corner_features(xy, map_side):
    """Four neighbors and weights of grid_sample (bilinear, align_corners=False, zeros outside the map)."""
    ix, iy = (((xy[0, 0, :, i] + 1) * map_side - 1) / 2 for i in (0, 1))
    x0, y0 = ix.floor(), iy.floor()
    corners = []
    for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
        wy = (iy - y0) if dy else (y0 + 1 - iy)
        wx = (ix - x0) if dx else (x0 + 1 - ix)
        corners.append(((y0 + dy).long(), (x0 + dx).long(), wx * wy))
    return corners


def _tiles(image_side, tile):
    tile_side_4, side_4 = tile // 4, image_side // 4
    return [(y, min(y + tile_side_4, side_4), x, min(x + tile_side_4, side_4)) for y in range(0, side_4, tile_side_4) for x in range(0, side_4, tile_side_4)]


def tiled_photo_pass(model, image, tile, prefix_stride, memory):
    """Rover nodes (positions, reliabilities, descriptors) as in forward_left_featmaps, by tiles.

    Pass 1: tiles → reliability (1 byte/px kept per scale); NMS and top-k on the whole maps.
    Pass 2: only the tiles where a node reads one of its 4 neighbors are recomputed, for its descriptors.
    """
    dpt, graph_generator = model.dpt, model.graph_generator
    assert tuple(graph_generator.strides) == (1, 2, 4, 8)
    image_side = image.shape[-1]
    memory.phase = 'encoder'
    projections = tiled_encoder(model.dino, dpt, image, tile, prefix_stride, memory)
    memory.phase = 'held_dpt'
    held_bytes = held_part(dpt, projections, image_side, memory, graph_generator)
    xy8, v8, descriptors_8 = held_bytes.pop('nodes_8')
    tiles = _tiles(image_side, tile)
    memory.phase = 'pass_1'
    feature_maps = {scale: memory.follow(torch.empty(1, 1, image_side // scale, image_side // scale), f'reliability 1/{scale}') for scale in (1, 2, 4)}
    for tile_rect in tiles:
        for scale, scale_map in tile_outputs(dpt, held_bytes, tile_rect, (1, 2, 4), image_side, memory).items():
            reliability_map = _pointwise(graph_generator.reliability_head, scale_map, memory, f'reliability_head 1/{scale}').t
            feature_maps[scale][..., scale_map.y0:scale_map.y0 + reliability_map.shape[-2], scale_map.x0:scale_map.x0 + reliability_map.shape[-1]] = reliability_map
            del reliability_map
    memory.phase = 'selection'
    choices_made = {scale: _selection(graph_generator, feature_maps.pop(scale), memory, f'nms 1/{scale}') for scale in (1, 2, 4)}
    memory.phase = 'pass_2'
    corners = {scale: _corner_features(choices_made[scale][0], image_side // scale) for scale in (1, 2, 4)}
    values = {scale: {} for scale in (1, 2, 4)}
    for tile_rect in tiles:
        needed_regions = {}
        for scale in (1, 2, 4):
            factor = 4 // scale
            y0, y1, x0, x1 = (neighbor_values * factor for neighbor_values in tile_rect)
            pixels_in_tile = {(int(y), int(x)) for ys, xs, _ in corners[scale] for y, x in zip(ys, xs) if y0 <= y < y1 and x0 <= x < x1}
            if pixels_in_tile:
                needed_regions[scale] = pixels_in_tile
        if not needed_regions:
            continue
        for scale, scale_map in tile_outputs(dpt, held_bytes, tile_rect, tuple(needed_regions), image_side, memory).items():
            features = _pointwise(graph_generator.feature_head, scale_map, memory, f'feature_head 1/{scale}')
            for y, x in needed_regions[scale]:
                values[scale][y, x] = features.t[0, :, y - features.y0, x - features.x0]
            del features
    del held_bytes
    descriptors = []
    for scale in (1, 2, 4):
        descriptor = 0
        for ys, xs, weights in corners[scale]:
            neighbor_values = torch.stack([values[scale].get((int(y), int(x)), torch.zeros(graph_generator.feature_head[-1].out_channels))
                             for y, x in zip(ys, xs)])
            descriptor = descriptor + neighbor_values * weights[:, None]
        descriptors.append(descriptor.unsqueeze(0))
    xy = torch.cat([choices_made[scale][0].squeeze(1) for scale in (1, 2, 4)] + [xy8.squeeze(1)], dim=1)
    reliability = torch.cat([choices_made[scale][1].squeeze(1) for scale in (1, 2, 4)] + [v8.squeeze(1)], dim=1)
    return xy, reliability, torch.cat(descriptors + [descriptors_8], dim=1)


def untiled_photo_pass(model, image):
    """Full photo pass, without tiles: MACs and lecture 10 peak (input + output of the largest layer),
    same rules as profiler_mcu. head_1_16 is computed by the DPT but read by no node (stride 1-8).
    """
    macs, peak = {}, [0, '']

    def follow(name):
        def hook(module, inputs, output):
            per_output = module.in_features if isinstance(module, torch.nn.Linear) else module.weight[0].numel()
            base = inputs[0].numel() if isinstance(module, torch.nn.ConvTranspose2d) else output.numel()
            key = '.'.join(name.split('.')[:2])
            macs[key] = macs.get(key, 0) + base * per_output
            if inputs[0].numel() + output.numel() > peak[0]:
                peak[:] = inputs[0].numel() + output.numel(), name
        return hook

    types = (torch.nn.Conv2d, torch.nn.ConvTranspose2d, torch.nn.Linear)
    hooks = [module.register_forward_hook(follow(name)) for name, module in model.named_modules() if isinstance(module, types)]
    try:
        image_side = image.shape[-1]
        feature_maps = model.dpt(model.dino.get_intermediate_layers(image), patch_size=(image_side // 16, image_side // 16), out_size=(image_side, image_side))
        nodes = model.graph_generator.forward_left_featmaps(feature_maps)
    finally:
        for hook_handle in hooks:
            hook_handle.remove()
    total = sum(macs.values())
    return dict(int8_peak=peak[0], layer=peak[1], macs=total, useful_macs=total - macs.get('dpt.head_1_16', 0),
                macs_per_module=macs, nodes=nodes)
