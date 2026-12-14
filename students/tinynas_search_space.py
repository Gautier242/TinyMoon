"""Define the TinyNAS search space and compute analytical costs."""

from dataclasses import dataclass
from distill_students import ARCHITECTURES  # noqa: E402

KERNEL_SIZES, EXPANSIONS, DEPTHS = (3, 5, 7), (3, 4, 6), (1, 2)
MATCH_DIM = 8          # `match_dim` of warg_config.yaml
MATCHER_PARAMETERS = 1  # GraphMatcher.logit_scale
BASE = ARCHITECTURES['mcu-warg-m']
PASSES = 2           # rover image + satellite image


@dataclass(frozen=True)
class LayerSpec:
    part: str
    name: str
    params: int
    macs: int    # per pass
    sram: int    # elements (input + output)


@dataclass(frozen=True)
class NetworkSpec:
    resolution: int
    stem: int
    details: int
    width: int
    tokens: int
    dpt: int
    downsampling: tuple   # blocks (input, output, expansion, kernel, stride)
    stage_blocks: tuple    # 4 groups of blocks (expansion, kernel), one tap at the end of each group


def round_channels(x, stride=8):
    return max(stride, int(x / stride + .5) * stride)


def channel_indices(encoder_width, decoder_width=None):
    """Widths of the `mcu-warg-m` base × W, rounded to 8 (tokens and DPT too).

    `decoder_width`: the DPT takes 64 × decoder_width; W then sets the CNN and the tokens.
    """
    return dict(stem=round_channels(BASE.stem * encoder_width), details=round_channels(BASE.details * encoder_width),
                context=round_channels(BASE.context * encoder_width), width=round_channels(BASE.width * encoder_width),
                tokens=round_channels(BASE.tokens * encoder_width), dpt=round_channels(BASE.dpt * (encoder_width if decoder_width is None else decoder_width)))


def output(size, stride):
    return (size - 1) // stride + 1


def conv(part, name, in_width, out_width, kernel_size, input_features, stride=1, stage_blocks=1, biases=False, bn=False):
    """Square Conv2d with padding k // 2; `input_features` = side of the input map."""
    output_side = output(input_features, stride)
    per_output = in_width // stage_blocks * kernel_size * kernel_size
    return LayerSpec(part, name, out_width * per_output + biases * out_width + 2 * out_width * bn,
                  out_width * per_output * output_side * output_side, in_width * input_features ** 2 + out_width * output_side * output_side)


def transposed_convolution(part, name, channels, kernel_size, input_features):
    """ConvTranspose2d c → c, kernel = stride = k, with bias."""
    return LayerSpec(part, name, channels * channels * kernel_size * kernel_size + channels, channels * input_features ** 2 * channels * kernel_size * kernel_size,
                  channels * input_features ** 2 + channels * (kernel_size * input_features) ** 2)


def block_layers(part, name, in_width, out_width, expansion, kernel_size, stride, height, width):
    """MobileNetV2 inverted block (1×1, depthwise k×k, linear 1×1), BN after each conv."""
    assert height == width
    hidden_channels = in_width * expansion
    return [conv(part, f'{name}.expansion', in_width, hidden_channels, 1, height, bn=True),
            conv(part, f'{name}.depthwise', hidden_channels, hidden_channels, kernel_size, height, stride, stage_blocks=hidden_channels, bn=True),
            conv(part, f'{name}.projection', hidden_channels, out_width, 1, output(height, stride), bn=True)]


def encoder_layers(network_spec):
    part, layer_specs = 'dino', []
    layer_specs.append(conv(part, 'stem', 3, network_spec.stem, 3, network_spec.resolution, 2, bn=True))
    side = output(network_spec.resolution, 2)
    layer_specs += block_layers(part, 'details', network_spec.stem, network_spec.details, 1, 3, 2, side, side)
    side = output(side, 2)
    for block_index, (in_width, out_width, expansion, kernel_size, stride) in enumerate(network_spec.downsampling):
        layer_specs += block_layers(part, f'downsampling.{block_index}', in_width, out_width, expansion, kernel_size, stride, side, side)
        side = output(side, stride)
    context_index = 0
    for group in network_spec.stage_blocks:
        for expansion, kernel_size in group:
            layer_specs += block_layers(part, f'context.{context_index}', network_spec.width, network_spec.width, expansion, kernel_size, 1, side, side)
            context_index += 1
    for block_index in range(len(network_spec.stage_blocks)):   # Linear + LayerNorm adapter on side² tokens, per tap
        layer_specs.append(LayerSpec(part, f'token_adapters.{block_index}', network_spec.width * network_spec.tokens + network_spec.tokens + 2 * network_spec.tokens,
                        side * side * network_spec.width * network_spec.tokens,
                        side * side * (network_spec.width + network_spec.tokens)))
    return layer_specs, side


def dpt_layers(network_spec, grid_points):
    """WARG DPTHead (DPT.py) with `features = final_out_channels = network_spec.dpt`, all heads."""
    features, grid_side, resolution, part = network_spec.dpt, grid_points, network_spec.resolution, 'dpt'
    level_channels = [features // 2, features, 2 * features, 2 * features]
    half_grid_side = output(grid_side, 2)
    layer_specs = [conv(part, f'projects.{i}', network_spec.tokens, channels, 1, grid_side, biases=True) for i, channels in enumerate(level_channels)]
    layer_specs += [transposed_convolution(part, 'resize_layers.0', level_channels[0], 4, grid_side), transposed_convolution(part, 'resize_layers.1', level_channels[1], 2, grid_side),
          conv(part, 'resize_layers.3', level_channels[3], level_channels[3], 3, grid_side, 2, biases=True)]
    layer_specs += [conv(part, f'scratch.layer{i + 1}_rn', channels, features, 3, input_side)
          for i, (channels, input_side) in enumerate(zip(level_channels, (4 * grid_side, 2 * grid_side, grid_side, half_grid_side)))]

    def fusion(refinenet_index, unit_side, unit_count, output_side):
        fusion_specs = [conv(part, f'refinenet{refinenet_index}.rcu{unit}.conv{i}', features, features, 3, unit_side, biases=True)
             for unit in range(unit_count) for i in (1, 2)]
        return fusion_specs + [conv(part, f'refinenet{refinenet_index}.out_conv', features, features, 1, output_side, biases=True)]
    # refinenet4 also has a resConfUnit1 that its forward never calls: parameters, no computation.
    layer_specs += [LayerSpec(part, f'refinenet4.rcu_inutilisee.conv{i}', 9 * features * features + features, 0, 0) for i in (1, 2)]
    layer_specs += fusion(4, half_grid_side, 1, grid_side) + fusion(3, grid_side, 2, 2 * grid_side) + fusion(2, 2 * grid_side, 2, 4 * grid_side) + fusion(1, 4 * grid_side, 2, 8 * grid_side)

    def head(name, side, final=None):
        head_output_side = final or side
        return [conv(part, f'{name}.output_conv1', features, features // 2, 3, side, biases=True),
                conv(part, f'{name}.output_conv2.0', features // 2, features, 3, head_output_side, biases=True),
                conv(part, f'{name}.output_conv2.2', features, features, 1, head_output_side, biases=True)]
    layer_specs += head('head_1_16', grid_side) + head('head_1_8', 2 * grid_side) + head('head_1_4', 4 * grid_side)
    layer_specs += head('head_1_2', 8 * grid_side) + head('head_1', 8 * grid_side, final=resolution)
    return layer_specs


def generator_layers(network_spec, grid_points):
    """GraphGenerator: reliability and descriptor heads on the stride 1, 2, 4, 8 maps (R, 8P, 4P, 2P)."""
    features, match_channels, layer_specs = network_spec.dpt, MATCH_DIM, []
    for i, side in enumerate((network_spec.resolution, 8 * grid_points, 4 * grid_points, 2 * grid_points)):
        # Parameters are counted only once: on the first scale.
        for name, (in_channels, out_channels, kernel_size) in (('reliability.0', (features, match_channels, 1)), ('reliability.2', (match_channels, 1, 1)),
                               ('descriptor.0', (features, match_channels, 1)), ('descriptor.2', (match_channels, match_channels, 1))):
            layer = conv('graph_generator', f'{name}@{i}', in_channels, out_channels, kernel_size, side, biases=True)
            layer_specs.append(layer if i == 0 else LayerSpec(layer.part, layer.name, 0, layer.macs, layer.sram))
    return layer_specs


def layers(network_spec):
    enc, side = encoder_layers(network_spec)
    return enc + dpt_layers(network_spec, side) + generator_layers(network_spec, side)


def compute_cost(network_spec):
    layer_specs = layers(network_spec)
    macs_per_part = {}
    for layer_spec in layer_specs:
        macs_per_part[layer_spec.part] = macs_per_part.get(layer_spec.part, 0) + layer_spec.macs * PASSES
    worst = max(layer_specs, key=lambda layer_spec: layer_spec.sram)
    params = {}
    for layer_spec in layer_specs:
        params[layer_spec.part] = params.get(layer_spec.part, 0) + layer_spec.params
    return dict(parameters=sum(params.values()) + MATCHER_PARAMETERS, parameters_per_part=params,
                macs=sum(macs_per_part.values()), macs_per_part=macs_per_part, sram_bytes=4 * worst.sram,
                layer_sram=f'{worst.part}.{worst.name}')


def spec_from_architecture(arch, resolution):
    """Network (elastic stride) equivalent to an `Architecture` of distill_students.py."""
    per_group = arch.depth_blocks // 4
    assert per_group * 4 == arch.depth_blocks
    return NetworkSpec(resolution, arch.stem, arch.details, arch.width, arch.tokens, arch.dpt,
                  ((arch.details, arch.context, 2, 3, 2), (arch.context, arch.width, arch.expansion, 3, 2)),
                  tuple(((arch.expansion, 3),) * per_group for _ in range(4)))


def sample_network(encoder_width, resolution, rng, decoder_width=None):
    """A uniformly drawn subnet: fixed prefix (kernel 3), elastic kernel, expansion and depth."""
    widths = channel_indices(encoder_width, decoder_width)

    def block():
        return rng.choice(EXPANSIONS), rng.choice(KERNEL_SIZES)
    downsampling = []
    for in_width, out_width in ((widths['details'], widths['context']), (widths['context'], widths['width'])):
        downsampling.append((in_width, out_width, *block(), 2))
        if rng.choice(DEPTHS) == 2:
            downsampling.append((out_width, out_width, *block(), 1))
    stage_blocks = tuple(tuple(block() for _ in range(rng.choice(DEPTHS))) for _ in range(4))
    return NetworkSpec(resolution, widths['stem'], widths['details'], widths['width'], widths['tokens'], widths['dpt'],
                  tuple(downsampling), stage_blocks)


class FirstChoice:
    def choice(self, options):
        return options[0]


def smallest_network(encoder_width, resolution, decoder_width=None):
    """The most economical subnet of the space (kernel 3, expansion 3, depth 1): feasibility bound."""
    return sample_network(encoder_width, resolution, FirstChoice(), decoder_width)


def budget_from_1m_student():
    """Relative budget: the handmade 1 M, measured by the same function, at its resolution 1024."""
    cost = compute_cost(spec_from_architecture(ARCHITECTURES['mcu-warg-1m'], 1024))
    return dict(parameters=cost['parameters'], sram_bytes=cost['sram_bytes'])


def fits_budget(network_spec, budget):
    cost = compute_cost(network_spec)
    return cost['parameters'] <= budget['parameters'] and cost['sram_bytes'] <= budget['sram_bytes']
