"""Train a weight-sharing supernet, search for a feasible subnet, and fine-tune it."""

import argparse
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import sys
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

import tinynas_search_space as space
from distill_students import (ARCHITECTURES, Architecture, build_student_warg, quality_key, evaluate_model, micro_batch_losses,
                               recalibrate_batch_norm, hold_out_scene)
from building_blocks import InvertedResidual, convolution
from training_utils import (SCENES, write_atomically, make_loader, load_pairs, stratified_sample, write_json,
                              publish_status, move_to_device, output_lock)

SOURCE_DIR = Path(__file__).resolve().parent
PROJECT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- elastic supernet

class LastChoice:
    def choice(self, options):
        return options[-1]


def largest_network(encoder_width, resolution, decoder_width=None):
    """The full network of the space: kernel 7, expansion 6, depth 2 everywhere."""
    return space.sample_network(encoder_width, resolution, LastChoice(), decoder_width)


def network_to_dict(network_spec):
    return asdict(network_spec)


def network_from_dict(data):
    """JSON → NetworkSpec (tuples become tuples again: the fitness cache key depends on it)."""
    return space.NetworkSpec(**{**data, 'downsampling': tuple(tuple(block) for block in data['downsampling']),
                       'stage_blocks': tuple(tuple(tuple(block) for block in group) for group in data['stage_blocks'])})


def stage_specs(downsampling):
    """Descent blocks grouped by stage: a stage starts at each stride-2 block."""
    stages = []
    for block_spec in downsampling:
        if block_spec[4] == 2:
            stages.append([])
        stages[-1].append(block_spec)
    return stages


class ElasticBatchNorm(nn.BatchNorm2d):
    """BatchNorm of which only the first channels are used when the active expansion is smaller."""

    def forward(self, x):
        channels = x.shape[1]
        if channels == self.num_features:
            return super().forward(x)
        factor = 0.0
        if self.training:
            self.num_batches_tracked.add_(1)
            factor = 1 / float(self.num_batches_tracked) if self.momentum is None else self.momentum
        return F.batch_norm(x, self.running_mean[:channels], self.running_var[:channels], self.weight[:channels], self.bias[:channels],
                            self.training, factor, self.eps)


class ElasticBlock(nn.Module):
    """MobileNetV2 inverted block (like the teacher inverted block) whose active expansion and kernel can be set.

    Kernel: center crop of the largest one (Once-for-All, without the transformation matrix).
    Expansion: the first middle channels (sorted by L1 importance before this shrinking).
    """

    def __init__(self, in_width, out_width, expansion_ratio, kernel_size, stride):
        super().__init__()
        mid_channels = in_width * expansion_ratio
        self.in_width, self.stride, self.use_residual = in_width, stride, stride == 1 and in_width == out_width
        self.expansion, self.bn1 = nn.Conv2d(in_width, mid_channels, 1, bias=False), ElasticBatchNorm(mid_channels)
        self.depthwise = nn.Conv2d(mid_channels, mid_channels, kernel_size, stride, kernel_size // 2, groups=mid_channels, bias=False)
        self.bn2 = ElasticBatchNorm(mid_channels)
        self.projection, self.bn3 = nn.Conv2d(mid_channels, out_width, 1, bias=False), nn.BatchNorm2d(out_width)
        self.active_kernel = (expansion_ratio, kernel_size)

    def forward(self, x):
        expansion_ratio, kernel_size = self.active_kernel
        mid_channels, crop = self.in_width * expansion_ratio, (self.depthwise.kernel_size[0] - kernel_size) // 2
        hidden = F.relu6(self.bn1(F.conv2d(x, self.expansion.weight[:mid_channels])))
        hidden = F.conv2d(hidden, self.depthwise.weight[:mid_channels, :, crop:crop + kernel_size, crop:crop + kernel_size], stride=self.stride, padding=kernel_size // 2, groups=mid_channels)
        output = self.bn3(F.conv2d(F.relu6(self.bn2(hidden)), self.projection.weight[:, :mid_channels]))
        return output + x if self.use_residual else output


class ElasticEncoder(nn.Module):
    """Same contract as StudentEncoder (4 token sequences, one tap at the end of each context group).

    Built from a `NetworkSpec`: with the full network it is the supernet; with a subnet, it is the
    extracted model (convolutions at exact sizes, counted by tinynas_search_space.py).
    """

    def __init__(self, network_spec):
        super().__init__()
        self.patch, self.normalized_input = 0, False
        self.register_buffer('image_mean', torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1))
        self.register_buffer('image_std', torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1))
        # Fixed prefix (kernel 3): the patch halo stays at 4 pixels (lecture 10 p. 69).
        self.details = nn.Sequential(convolution(3, network_spec.stem, 3, stride=2), InvertedResidual(network_spec.stem, network_spec.details, 1, 2))
        self.downsampling = nn.ModuleList(nn.ModuleList(ElasticBlock(*block_spec) for block_spec in stage)
                                      for stage in stage_specs(network_spec.downsampling))
        self.context = nn.ModuleList(nn.ModuleList(ElasticBlock(network_spec.width, network_spec.width, expansion_ratio, kernel_size, 1) for expansion_ratio, kernel_size in group)
                                      for group in network_spec.stage_blocks)
        self.token_adapters = nn.ModuleList(nn.Sequential(nn.Linear(network_spec.width, network_spec.tokens), nn.LayerNorm(network_spec.tokens))
                                         for _ in network_spec.stage_blocks)
        self.configure(network_spec)

    def configure(self, network_spec):
        """Activate subnet `network_spec`: first blocks of each unit, expansion and kernel per block."""
        units = [[(expansion_ratio, kernel_size) for *_, expansion_ratio, kernel_size, _ in stage] for stage in stage_specs(network_spec.downsampling)] + [list(group) for group in network_spec.stage_blocks]
        modules = list(self.downsampling) + list(self.context)
        if len(units) != len(modules) or any(len(unit_choices) > len(unit_modules) for unit_choices, unit_modules in zip(units, modules)):
            raise ValueError('Subnet configuration is outside the supernet search space.')
        for unit_choices, unit_modules in zip(units, modules):
            for block, (expansion_ratio, kernel_size) in zip(unit_modules, unit_choices):
                if block.in_width * expansion_ratio > block.expansion.out_channels or kernel_size > block.depthwise.kernel_size[0]:
                    raise ValueError('Subnet configuration is outside the supernet search space.')
                block.active_kernel = (expansion_ratio, kernel_size)
        self.active_depths = [len(unit_choices) for unit_choices in units]
        self.network = network_spec

    def forward(self, image):
        normalized = (image - self.image_mean) / self.image_std
        feature_map = self.details(normalized)
        num_downsampling = len(self.downsampling)
        for stage, depth in zip(self.downsampling, self.active_depths[:num_downsampling]):
            for block in stage[:depth]:
                feature_map = block(feature_map)
        outputs = []
        for group, depth, adapter in zip(self.context, self.active_depths[num_downsampling:], self.token_adapters):
            for block in group[:depth]:
                feature_map = block(feature_map)
            # Tap at the end of the last active block of the group; DPT expects tokens flattened row by row.
            outputs.append(adapter(feature_map.flatten(2).transpose(1, 2)))
        return outputs

    def get_intermediate_layers(self, image):
        return [(f,) for f in self(image)]


def overlap(tensor_a, tensor_b):
    """Common slices of two tensors: prefix on the channels, center on the spatial dimensions."""
    slices_a, slices_b = [], []
    for i, (x, y) in enumerate(zip(tensor_a.shape, tensor_b.shape, strict=True)):
        n = min(x, y)
        ox, oy = ((x - n) // 2, (y - n) // 2) if tensor_a.ndim == 4 and i >= 2 else (0, 0)
        slices_a.append(slice(ox, ox + n))
        slices_b.append(slice(oy, oy + n))
    return tuple(slices_a), tuple(slices_b)


@torch.no_grad()
def extract_subnet(supernet, network_spec):
    """Subnet `network_spec` as a standalone model, weights copied from the supernet (same output at equal weights)."""
    subnet = ElasticEncoder(network_spec).to(supernet.image_mean.device)
    source = supernet.state_dict()
    for name, param in subnet.state_dict().items():
        dst_slices, src_slices = overlap(param, source[name])
        if param[dst_slices].shape != param.shape:
            raise ValueError(f'{name} : the supernet is smaller than the subnet.')
        param.copy_(source[name][src_slices])
    return subnet


@torch.no_grad()
def sort_channels(encoder, optimizer=None):
    """Sort the middle channels of each block by decreasing L1 importance (lecture 8 p. 66, OFA).

    Channel importance = sum of |weights| of the projection that reads it. The output of the full network
    does not change; the sort is stable, hence idempotent (a resume changes nothing). The AdamW moments
    follow the same permutation as their weights.
    """
    state = optimizer.state if optimizer is not None else {}

    def permute_channels(tensor, order, dim=0):
        for x in [tensor] + [value for value in state.get(tensor, {}).values() if torch.is_tensor(value) and value.shape == tensor.shape]:
            x.copy_(x.index_select(dim, order))
    for block in encoder.modules():
        if not isinstance(block, ElasticBlock):
            continue
        order = torch.argsort(block.projection.weight.abs().sum(dim=(0, 2, 3)), descending=True, stable=True)
        for t in (block.expansion.weight, block.depthwise.weight, block.bn1.weight, block.bn1.bias, block.bn1.running_mean,
                  block.bn1.running_var, block.bn2.weight, block.bn2.bias, block.bn2.running_mean, block.bn2.running_var):
            permute_channels(t, order)
        permute_channels(block.projection.weight, order, 1)


# Layers of the teacher inverted block (block.i) → names in ElasticBlock.
SUBLAYERS = {'0': 'expansion', '1': 'bn1', '3': 'depthwise', '4': 'bn2', '6': 'projection', '7': 'bn3'}


def student_parameter_name(name):
    """dino.downsampling.j.block.i.* and dino.context.j.block.i.* → 1st block of unit j; the rest keeps its name."""
    parts = name.split('.')
    if parts[0] == 'dino' and len(parts) > 4 and parts[1] in ('downsampling', 'context') and parts[3] == 'block':
        return '.'.join(['dino', parts[1], parts[2], '0', SUBLAYERS[parts[4]], *parts[5:]])
    return name


@torch.no_grad()
def initialize_from_teacher(model, teacher):
    """Elastic version of initialize_channels (1 M recipe): first channels of the 3.37 M.

    The teacher 3x3 goes to the center of the 7x7, zero border: at the start, kernels 3, 5 and 7 give the same
    output. Middle channels with no counterpart have a zero projection (they add nothing at the start
    but receive a gradient). The 2nd blocks of each unit do not exist in the teacher: zero gamma
    on their last BN, hence residual identity at the start (depth 1 = depth 2).
    """
    state, copied = model.state_dict(), 0
    for name, src in teacher.state_dict().items():
        name = student_parameter_name(name)
        if name not in state:
            continue
        dst = state[name]
        if dst.ndim != src.ndim:
            raise ValueError(f'{name} : {tuple(src.shape)} → {tuple(dst.shape)}')
        dst_slices, src_slices = overlap(dst, src)
        if name.endswith('depthwise.weight'):
            dst[dst_slices[0]] = 0
        if name.endswith('projection.weight'):
            dst[:, src.shape[1]:] = 0
        dst[dst_slices] = src[src_slices]
        copied += 1
    for unit in list(model.dino.downsampling) + list(model.dino.context):
        for block in unit[1:]:
            block.bn3.weight.zero_()
    return copied


PHASES = ('full', 'kernel_size', 'depth_blocks', 'expansion')
# Progressive shrinking (OFA): each phase adds an elastic dimension to the previous ones.
ELASTIC_CHOICES = {'full': (), 'kernel_size': (space.KERNEL_SIZES,), 'depth_blocks': (space.KERNEL_SIZES, space.DEPTHS),
              'expansion': (space.KERNEL_SIZES, space.DEPTHS, space.EXPANSIONS)}


class PhaseSampler:
    """Randomness of tinynas_search_space.sample_network restricted to the elastic dimensions of the phase (otherwise the maximum)."""

    def __init__(self, phase, seed):
        self.active_layers, self.rng = ELASTIC_CHOICES[phase], random.Random(seed)

    def choice(self, options):
        return self.rng.choice(options) if any(options is o for o in self.active_layers) else options[-1]


def sample_dataset(phase, encoder_width, resolution, seed, decoder_width=None):
    """Subnet drawn for a training step; the seed (text) makes it reproducible on resume."""
    return space.sample_network(encoder_width, resolution, PhaseSampler(phase, seed), decoder_width)


def sample_uniform(encoder_width, resolution, depth_blocks, expansion, kernel_size, decoder_width=None):
    class FixedChoice:
        def choice(self, options):
            return {space.DEPTHS: depth_blocks, space.EXPANSIONS: expansion, space.KERNEL_SIZES: kernel_size}[options]
    return space.sample_network(encoder_width, resolution, FixedChoice(), decoder_width)


def architecture(encoder_width, decoder_width=None):
    """Architecture of distill_students.py at widths W (to build the DPT and the heads)."""
    channels = space.channel_indices(encoder_width, decoder_width)
    return Architecture(channels['stem'], channels['details'], channels['context'], channels['width'], 4, 3, tokens=channels['tokens'], dpt=channels['dpt'])


def build_student(encoder, train_grid, eval_grid, device, config, encoder_width=.5, decoder_width=None):
    """WARG student (DPT, generator, matcher of width W) whose encoder is `encodeur`."""
    student = build_student_warg(None, architecture(encoder_width, decoder_width), train_grid, eval_grid, device, config=config)
    student.dino = encoder.to(device)
    return student


# ---------------------------------------------------------------- training (1 M recipe, 5 ep.)

def save_checkpoint(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomically(path, value, torch.save)


def load_checkpoint(path):
    return torch.load(path, weights_only=True, map_location='cpu')


def steps_per_epoch(dataset_split, args):
    steps = math.ceil(len(dataset_split) / args.batch_size)
    return min(steps, args.max_steps) if args.max_steps else steps


def train_one_epoch(model, teacher, dataset_split, optimizer, scheduler, args, device, seed, sample_network=None):
    """One cascade distillation epoch like `train_student` (supervision + 4 × maps + scores, T = 2).

    `sample_network(step)` gives the active subnet at step `step` (one per AdamW step, for the whole batch).
    The per-epoch seed makes a resumed epoch identical to an uninterrupted one.
    """
    torch.manual_seed(seed)
    random.seed(seed)  # with --workers 0, the resolution augmentation of LocDataset draws from the `random` of the process
    model.train()
    totals, views = torch.zeros(3, device=device), 0
    total_steps = steps_per_epoch(dataset_split, args)
    for index, (_, batch) in enumerate(make_loader(dataset_split, args.batch_size, args.workers, seed), 1):
        if index > total_steps:
            break
        if sample_network is not None:
            model.dino.configure(sample_network(index))
        optimizer.zero_grad(set_to_none=True)
        total = len(batch['label']['t_left2world'])
        for start in range(0, total, args.micro_batch):
            end = min(start + args.micro_batch, total)
            part = {section: {name: value[start:end] for name, value in values.items()} for section, values in batch.items()}
            input_features, ground_truth = move_to_device(part, device)
            input_features['t_left2world_gt'] = ground_truth
            supervised_total, feature_map_total, score_total = micro_batch_losses(model, teacher, input_features, ground_truth, args.map_weight, True,
                                           args.temperature)
            loss = supervised_total + args.map_weight * feature_map_total + args.score_weight * score_total
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss.')
            (loss * (end - start) / total).backward()
            totals += torch.stack((supervised_total.detach(), feature_map_total.detach(), score_total.detach())) * (end - start)
            views += end - start
        optimizer.step()
        scheduler.step()
        if index % 100 == 0 or index == total_steps:
            print(f'batch {index}/{total_steps}', flush=True)
    optimizer.zero_grad(set_to_none=True)
    supervised_total, feature_map_total, score_total = (totals / max(views, 1)).tolist()
    return dict(supervised_loss=supervised_total, feature_map_loss=feature_map_total, score_loss=score_total, seen_pairs=views)


def measure_model(model, splits, args, device):
    """Moon_7 (selection) and Moon_8 (diagnostic), validation grid, all set sizes."""
    measurements = {}
    for scene, key in (('Moon_7', 'val'), ('Moon_8', 'test')):
        metrics = evaluate_model(model, make_loader(splits[key], 1, args.workers), device, scene, args.eval_grid)
        measurements[scene] = dict(metrics, at_most_1m_pct=100 * metrics['at_most_1m'] / metrics['pairs'])
    return measurements


def extracted_model(model, network_spec):
    """Copy of the student whose encoder is the extracted subnet `network_spec` (DPT and shared heads copied)."""
    supernet_encoder, model.dino = model.dino, None
    try:
        model_copy = deepcopy(model)
    finally:
        model.dino = supernet_encoder
    model_copy.dino = extract_subnet(supernet_encoder, network_spec)
    return model_copy


def recalibrate(model, splits, args):
    """BN recalibrated on fixed training pairs (seed), held-out scene excluded."""
    return recalibrate_batch_norm(model, splits['calibration'], args.bn_pairs, args.seed, args.workers, batch_size=args.bn_batch_size)


def build_optimizer_and_scheduler(model, args, stride):
    from transformers.optimization import get_cosine_schedule_with_warmup
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    return optimizer, get_cosine_schedule_with_warmup(optimizer, args.warmup, stride)


def resume_training(path, model, optimizer, scheduler):
    state = load_checkpoint(path)
    model.load_state_dict(state['model'])
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['lr_scheduler'])
    for group, base, factor in zip(optimizer.param_groups, scheduler.base_lrs, scheduler.lr_lambdas, strict=True):
        group['lr'] = base * factor(scheduler.last_epoch)
    return state['summary']


def vram(device):
    return torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0


def train_supernet(args, model, teacher, splits, device, directory):
    """Progressive shrinking: full → kernel → depth → expansion (L1 sort before expansion).

    A single AdamW and a single cosine over all epochs (1 M recipe: lr 1e-4, warmup 500).
    Each epoch: archived weights, atomic resume.pth, then the largest subnet (BN recalibrated)
    evaluated on Moon_7 and Moon_8 (diagnostic; nothing is chosen on these measurements).
    """
    plan = [phase_name for phase_name, epoch_count in zip(PHASES, args.phase_epochs) for _ in range(epoch_count)]
    optimizer, scheduler = build_optimizer_and_scheduler(model, args, steps_per_epoch(splits['train'], args) * len(plan))
    resume_state = directory / 'resume.pth'
    if resume_state.is_file():
        history = resume_training(resume_state, model, optimizer, scheduler)
    else:
        history = dict(epochs=[], tensors_copied_from_teacher=initialize_from_teacher(model, teacher),
                     evaluated_network='largest subnet (kernel 7, expansion 6, depth 2), BN recalibrated')
    largest = largest_network(args.encoder_width, args.resolution, args.decoder_width)
    for i in range(len(history['epochs']), len(plan)):
        phase, epoch_in_phase = plan[i], plan[:i + 1].count(plan[i])
        if phase == 'expansion' and epoch_in_phase == 1:
            sort_channels(model.dino, optimizer)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        losses = train_one_epoch(model, teacher, splits['train'], optimizer, scheduler, args, device, args.seed + i,
                            sample_network=lambda step: sample_dataset(phase, args.encoder_width, args.resolution, f'{args.seed}-{phase}-{i}-{step}',
                                                         args.decoder_width))
        model.dino.configure(largest)
        training_end = perf_counter()
        evaluated = extracted_model(model, largest)
        recalibrate(evaluated, splits, args)
        measurements = measure_model(evaluated, splits, args, device)
        del evaluated
        history['epochs'].append(dict(epoch=i + 1, phase=phase, epoch_in_phase=epoch_in_phase, **losses,
                                     training_s=training_end - start, validation_s=perf_counter() - training_end,
                                     peak_allocated_vram_bytes=vram(device), **measurements))
        save_checkpoint(directory / 'weights' / f'supernet-e{i + 1:02d}-{phase}.pth', model.state_dict())
        save_checkpoint(resume_state, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                             lr_scheduler=scheduler.state_dict(), summary=history))
        write_json(directory / 'summary.json', history)
        print(f'supernet · epoch {i + 1}/{len(plan)} ({phase}) · largest: median Moon_7 '
              f'{measurements["Moon_7"]["median_m"]:.3f} m, Moon_8 {measurements["Moon_8"]["median_m"]:.3f} m', flush=True)
    write_json(directory / 'summary.json', history)  # cut between resume.pth and summary.json: caught up here
    return history


# ---------------------------------------------------------------- evolutionary search under budget

FUSION_UNITS = 6  # 2 descent stages + 4 context groups; one gene = (depth, (expansion, kernel), (expansion, kernel))


def random_genome(rng):
    def block():
        return rng.choice(space.EXPANSIONS), rng.choice(space.KERNEL_SIZES)
    return [(rng.choice(space.DEPTHS), block(), block()) for _ in range(FUSION_UNITS)]


def decoder(genome, encoder_width, resolution, decoder_width=None):
    """Genome → NetworkSpec, built like tinynas_search_space.sample_network (inactive blocks are ignored)."""
    channels = space.channel_indices(encoder_width, decoder_width)
    downsampling = []
    for (depth, block_1, block_2), (in_width, out_width) in zip(genome[:2], ((channels['details'], channels['context']), (channels['context'], channels['width']))):
        downsampling.append((in_width, out_width, *block_1, 2))
        if depth == 2:
            downsampling.append((out_width, out_width, *block_2, 1))
    stage_blocks = tuple((block_1, block_2)[:depth] for depth, block_1, block_2 in genome[2:])
    return space.NetworkSpec(resolution, channels['stem'], channels['details'], channels['width'], channels['tokens'], channels['dpt'], tuple(downsampling), stage_blocks)


def mutate(genome, rng, probability):
    def maybe_mutate(value, options):
        return rng.choice(options) if rng.random() < probability else value
    return [(maybe_mutate(depth, space.DEPTHS), *((maybe_mutate(expansion_ratio, space.EXPANSIONS), maybe_mutate(kernel_size, space.KERNEL_SIZES)) for expansion_ratio, kernel_size in (block_1, block_2)))
            for depth, block_1, block_2 in genome]


def crossover(parent_a, parent_b, rng):
    return [rng.choice((gene_a, gene_b)) for gene_a, gene_b in zip(parent_a, parent_b, strict=True)]


def feasible(produce, args, budget):
    """Rejection sampling, bounded by --max-trials (≈ 1.4 % of uniform draws fit in the budget)."""
    for _ in range(args.max_trials):
        genome = produce()
        if space.fits_budget(decoder(genome, args.encoder_width, args.resolution, args.decoder_width), budget):
            return genome
    raise RuntimeError(f'No feasible subnet found after {args.max_trials} attempts.')


def evaluate_candidate(model, network_spec, splits, args, device, indices):
    """Continuous fitness: mean error (m) on a fixed subset of the held-out scene, BN recalibrated."""
    evaluated = extracted_model(model, network_spec)
    recalibrate(evaluated, splits, args)
    return evaluate_model(evaluated, make_loader(splits['held_out'], 1, args.workers, indices=indices), device,
                   f'Moon_{args.held_out_scene}', args.eval_grid)


def search_architectures(args, model, splits, device, directory):
    """Evolution (OFA: 25 % parents, 50 % mutants, the rest by crossover), bounded by
    --population and --generations. Deterministic: on resume, candidates already measured are read
    from the cache (written atomically after each measurement) instead of being re-evaluated."""
    directory.mkdir(parents=True, exist_ok=True)
    file_path = directory / 'search.json'
    state = json.loads(file_path.read_text()) if file_path.is_file() else dict(cache={}, generations=[])
    if 'best' in state:
        return state
    budget = space.budget_from_1m_student()
    indices = torch.randperm(len(splits['held_out']), generator=torch.Generator().manual_seed(args.seed))
    indices = sorted(indices[:args.fitness_pairs].tolist())
    state.update(budget=budget, fitness_pairs=len(indices), scene=f'Moon_{args.held_out_scene}')

    def fitness(genome):
        network_spec = decoder(genome, args.encoder_width, args.resolution, args.decoder_width)
        key = json.dumps(network_to_dict(network_spec))
        if key not in state['cache']:
            start = perf_counter()
            metrics = evaluate_candidate(model, network_spec, splits, args, device, indices)
            cost = space.compute_cost(network_spec)
            state['cache'][key] = dict(metrics, parameters=cost['parameters'], macs=cost['macs'], sram_bytes=cost['sram_bytes'],
                                      duration_s=perf_counter() - start)
            write_json(file_path, state)
            print(f'candidate {len(state["cache"])} · {metrics["mean_m"]:.3f} m · {cost["parameters"]} parameters', flush=True)
        return state['cache'][key]['mean_m'], key

    # Keep this exact seed string, the published search was run with it.
    rng = random.Random(f'{args.seed}-recherche')
    population = [feasible(lambda: random_genome(rng), args, budget) for _ in range(args.population)]
    parent_count, mutant_count = max(1, round(.25 * args.population)), round(.5 * args.population)
    for generation in range(args.generations):
        population.sort(key=fitness)
        parents = population[:parent_count]
        resume = dict(generation=generation + 1, best_mean_m=fitness(parents[0])[0],
                      best=json.loads(fitness(parents[0])[1]))
        state['generations'][generation:] = [resume]
        if generation + 1 == args.generations:
            break
        mutants = [feasible(lambda: mutate(rng.choice(parents), rng, args.mutation_probability), args, budget)
                   for _ in range(mutant_count)]
        children = [feasible(lambda: crossover(rng.choice(parents), rng.choice(parents), rng), args, budget)
                   for _ in range(args.population - parent_count - mutant_count)]
        population = parents + mutants + children
    key = min(state['cache'], key=lambda cache_key: (state['cache'][cache_key]['mean_m'], state['cache'][cache_key]['median_m'], cache_key))
    state['best'] = dict(network=json.loads(key), **state['cache'][key])
    write_json(file_path, state)
    return state


# ---------------------------------------------------------------- fine-tuning of the best subnet

def fine_tune_student(args, supernet, network_spec, teacher, splits, device, directory):
    """5 epochs, held-out scene reintegrated; Moon_7 and Moon_8 at each epoch; selection on Moon_7 only."""
    model = extracted_model(supernet, network_spec)
    cost = space.compute_cost(network_spec)
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / 'architecture.json', dict(encoder_width=args.encoder_width, decoder_width=args.decoder_width, network=network_to_dict(network_spec), parameters=cost['parameters'],
                                                        macs=cost['macs'], sram_bytes=cost['sram_bytes']))
    if sum(param.numel() for param in model.parameters()) != cost['parameters']:
        raise ValueError('The extracted subnet parameter count differs from the analytical estimate.')
    optimizer, scheduler = build_optimizer_and_scheduler(
        model, args, steps_per_epoch(splits['full_training'], args) * args.finetune_epochs)
    resume_state = directory / 'resume.pth'
    history = (resume_training(resume_state, model, optimizer, scheduler) if resume_state.is_file()
             else dict(epochs=[], selection='Moon_7, quality_key (rate < 3 m, median, P95)', parameters=cost['parameters']))
    for epoch in range(len(history['epochs']) + 1, args.finetune_epochs + 1):
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        losses = train_one_epoch(model, teacher, splits['full_training'], optimizer, scheduler, args, device,
                            args.seed + 1000 + epoch)
        training_end = perf_counter()
        measurements = measure_model(model, splits, args, device)
        history['epochs'].append(dict(epoch=epoch, **losses, training_s=training_end - start,
                                     validation_s=perf_counter() - training_end, peak_allocated_vram_bytes=vram(device),
                                     **measurements))
        history['best_moon_7_epoch'] = min(history['epochs'], key=lambda row: quality_key(row['Moon_7']))['epoch']
        save_checkpoint(directory / 'weights' / f'epoch-{epoch:02d}.pth', model.state_dict())
        save_checkpoint(resume_state, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                             lr_scheduler=scheduler.state_dict(), summary=history))
        write_json(directory / 'summary.json', history)
        print(f'fine-tuning · epoch {epoch}/{args.finetune_epochs} · median Moon_7 {measurements["Moon_7"]["median_m"]:.3f} m'
              f' · Moon_8 {measurements["Moon_8"]["median_m"]:.3f} m', flush=True)
    write_json(directory / 'summary.json', history)  # cut between resume.pth and summary.json: caught up here
    return history


def choice_coverage(directory, history, expected):
    """Before declaring the end: one complete row per scene and one weight file per epoch."""
    missing = []
    for epoch in range(1, expected + 1):
        row = next((row for row in history['epochs'] if row['epoch'] == epoch), None)
        if row is None or any(row.get(scene, {}).get('pairs', 0) < 1 for scene in ('Moon_7', 'Moon_8')):
            missing.append(f'metrics epoch {epoch}')
        if not (directory / 'weights' / f'epoch-{epoch:02d}.pth').is_file():
            missing.append(f'weights epoch {epoch}')
    if missing:
        raise RuntimeError('Incomplete checkpoint or metric coverage : ' + ', '.join(missing))


def run_search(args, teacher, splits, device, config):
    """The three phases, each resumed from its own atomic state; finished.json at the very end."""
    output = args.output
    if (output / 'finished.json').is_file():
        print('Run already complete.', flush=True)
        return json.loads((output / 'finished.json').read_text())
    torch.manual_seed(args.seed)
    model = build_student(ElasticEncoder(largest_network(args.encoder_width, args.resolution, args.decoder_width)), args.train_grid,
                   args.eval_grid, device, config, args.encoder_width, args.decoder_width)
    publish_status(args, 'running', 'supernet')
    train_supernet(args, model, teacher, splits, device, output / 'supernet')
    publish_status(args, 'running', 'evolutionary search')
    search_result = search_architectures(args, model, splits, device, output / 'search')
    network_spec = network_from_dict(search_result['best']['network'])
    publish_status(args, 'running', 'fine-tuning of the best subnet')
    history = fine_tune_student(args, model, network_spec, teacher, splits, device, output / 'finetune')
    choice_coverage(output / 'finetune', history, args.finetune_epochs)
    end = dict(best=search_result['best'], best_moon_7_epoch=history['best_moon_7_epoch'],
               epoch=history['epochs'][history['best_moon_7_epoch'] - 1])
    write_json(output / 'finished.json', end)
    publish_status(args, 'evaluation_finished', f'Metrics are in {output}', alert=True)
    return end


# ---------------------------------------------------------------- launch

REFERENCE_RUN = dict(name='handmade 1 M, distilled 5 epochs (same teacher, same recipe)',
              directory='Engaging · distillation-1m-1024-5ep-v1', parameters=1005150, selected_epoch=4,
              moon_7=dict(median_m=.2226, mean_m=.4226, p95_m=.5228, at_most_1m=1619, below_3m=1620, pairs=1625),
              moon_8_test_final=dict(median_m=.3233, mean_m=2.2252, p95_m=1.4441, at_most_1m=1258, below_3m=1297,
                                     pairs=1346),
              note='The control has no per-epoch Moon_8 (only the final test at epoch 4).')


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--project', type=Path, default=PROJECT)
    parser.add_argument('--teacher', type=Path, required=True, help='Weights of the 3.37 M (the 3.37 M teacher checkpoint).')
    parser.add_argument('--held-out-scene', type=int, required=True, choices=SCENES['train'],
                   help='Training scene removed for the search fitness (neither Moon_7 nor Moon_8).')
    parser.add_argument('--encoder-width', type=float, default=.5)
    parser.add_argument('--decoder-width', type=float, default=None, help='separate DPT width (default: same as --encoder-width).')
    parser.add_argument('--resolution', type=int, default=1024)
    # 1 M 5-epoch recipe (protocol.json of distillation-1m-1024-5ep-v1).
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--micro-batch', type=int, default=1)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--warmup', type=int, default=500)
    parser.add_argument('--train-grid', type=int, default=32)
    parser.add_argument('--eval-grid', type=int, default=256)
    parser.add_argument('--map-weight', type=float, default=4.0)
    parser.add_argument('--score-weight', type=float, default=1.0)
    parser.add_argument('--temperature', type=float, default=2.0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=4)
    # TinyNAS study.
    parser.add_argument('--phase-epochs', type=int, nargs=4, default=[2, 1, 1, 1], metavar=('FULL', 'KERNEL', 'DEPTH', 'EXP'))
    parser.add_argument('--finetune-epochs', type=int, default=5)
    parser.add_argument('--population', type=int, default=16)
    parser.add_argument('--generations', type=int, default=8)
    parser.add_argument('--mutation-probability', type=float, default=.1)
    parser.add_argument('--max-trials', type=int, default=100000)
    parser.add_argument('--fitness-pairs', type=int, default=200)
    parser.add_argument('--bn-pairs', type=int, default=256)
    parser.add_argument('--bn-batch-size', type=int, default=16)
    # Smoke test only.
    parser.add_argument('--max-pairs', type=int, default=0, help='Subsample of each set (0: all).')
    parser.add_argument('--max-steps', type=int, default=0, help='At most this many AdamW steps per epoch (0: all).')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--notify', action='store_true')
    args = parser.parse_args(argv)
    if (min(args.batch_size, args.micro_batch, args.population, args.generations, args.fitness_pairs, args.bn_pairs,
            args.bn_batch_size, args.max_trials, args.finetune_epochs) < 1 or min(args.phase_epochs) < 0
            or sum(args.phase_epochs) < 1 or min(args.max_pairs, args.max_steps, args.warmup, args.workers) < 0
            or not 0 <= args.mutation_probability <= 1 or not all(math.isfinite(value) and value > 0 for value in (
                args.lr, args.map_weight, args.score_weight, args.temperature, args.encoder_width,
                args.encoder_width if args.decoder_width is None else args.decoder_width))):
        parser.error('Numbers and rates must be positive, population and generations at least 1.')
    args.output, args.project, args.teacher = args.output.resolve(), args.project.resolve(), args.teacher.resolve()
    return args


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def publish_protocol(args, pairs, manifest):
    file_path = args.output / 'protocol.json'
    protocol = dict(
        family='compression', study=(
            'TinyNAS stage 2 (Once-for-All) at the pair W = 0.5, R = 1024 retained at stage 1' if args.decoder_width is None else
            f'Two-knob TinyNAS: W_enc = {args.encoder_width}, W_dpt = {args.decoder_width}, R = {args.resolution} retained '
            'at the two-knob stage 1; recipe, durations, seed and fitness identical to the tinynas-w05-r1024 run'),
        reference_run=REFERENCE_RUN, budget=space.budget_from_1m_student(), search_space=dict(
            encoder_width=args.encoder_width, decoder_width=args.decoder_width, resolution=args.resolution, channel_indices=space.channel_indices(args.encoder_width, args.decoder_width), kernel_sizes=space.KERNEL_SIZES, expansions=space.EXPANSIONS,
            active_depths=space.DEPTHS, prefix_part='fixed, kernel 3',
            units='2 descent stages of {1, 2} blocks; context in 4 groups of {1, 2} blocks, tap at the end of each group'),
        notes=[
            'A single W for the encoder, the tokens and the DPT, as in the course: the handmade 1 M (tokens 256, DPT 40) '
            'does not belong to this space.' if args.decoder_width is None else
            'W_enc sets the CNN and the tokens (1024 × W_enc), W_dpt the DPT (64 × W_dpt). The handmade 1 M is '
            'still not in this space: its tokens and DPT are the point (0.25, 0.625), but its CNN '
            '16/24/64/112 is W × base m for no W and its 1st descent block has expansion 2.',
            'A single seed.',
            'Start: first channels of the 3.37 M (as initialize_channels); 3x3 at the center of the 7x7, zero border; '
            'second blocks as residual identity (zero gamma).',
            'A single AdamW and a single cosine over all supernet epochs (OFA restarts the rate at each '
            'phase: not done). One subnet drawn per AdamW step. Elastic kernel by center crop, without the '
            'OFA transformation matrix.',
            'Search: fitness = mean error on a fixed subset of the held-out scene, BN recalibrated per '
            'candidate on fixed training pairs; no accuracy predictor.',
            'Moon_8 evaluated at each epoch as a diagnostic; epoch selection is done on Moon_7 only.'],
        options={name: (str(value) if isinstance(value, Path) else value) for name, value in vars(args).items() if name != 'notify'},
        pairs={name: len(value) for name, value in pairs.items()},
        pairs_fingerprint=sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
        teacher_sha256=sha(args.teacher),
        warg_config_sha256=sha(args.project / 'warg/configs/warg_configs/warg_config.yaml'),
        sources={name: sha(SOURCE_DIR / name) for name in ('tinynas_supernet.py', 'tinynas_search_space.py', 'distill_students.py',
                                          'building_blocks.py', 'training_utils.py', 'tiled_convolution.py')})
    if file_path.is_file() and json.loads(file_path.read_text()) != json.loads(json.dumps(protocol)):
        raise ValueError(f'Run configuration differs from {file_path}. Choose a new output directory.')
    write_json(file_path, protocol)
    write_json(args.output / 'pairs.json', manifest)


def run_experiment(args):
    sys.path.insert(0, str(args.project / 'warg'))
    from omegaconf import OmegaConf
    from utils.dataset import LocDataset
    if (args.output / 'finished.json').is_file():
        print('Run already complete.', flush=True)
        return
    config = OmegaConf.load(args.project / 'warg/configs/warg_configs/warg_config.yaml')
    device = torch.device(args.device)
    pairs, manifest = load_pairs(args.project, False, args.seed, {})
    full_training = list(pairs['train'])
    hold_out_scene(pairs, manifest, args.held_out_scene)
    pairs['full_training'] = full_training
    if args.max_pairs:
        rng = random.Random(args.seed)
        pairs = {key: stratified_sample(items, min(args.max_pairs, len(items)), rng) for key, items in pairs.items()}
        manifest = {key: [[pair['left_image_path'], pair['sat_image_path']] for pair in items] for key, items in pairs.items()}
    else:
        manifest['full_training'] = manifest['train'] + manifest['held_out']
    publish_protocol(args, pairs, manifest)

    def dataset_split(key, aug):
        return LocDataset(pairs[key], args.resolution, args.resolution, aug=aug,
                          max_init_offset=(config.data.max_train_init_offset if aug else config.data.max_test_init_offset),
                          max_aug_offset=config.data.max_aug_offset, max_aug_rotate=config.data.max_aug_rotate,
                          seed=args.seed)
    splits = dict(train=dataset_split('train', True), full_training=dataset_split('full_training', True), calibration=dataset_split('train', False),
                held_out=dataset_split('held_out', False), val=dataset_split('val', False), test=dataset_split('test', False))
    teacher = build_student_warg(None, ARCHITECTURES['mcu-warg-m'], args.train_grid, args.eval_grid, device, config=config)
    teacher.load_state_dict(load_checkpoint(args.teacher))
    teacher.eval().requires_grad_(False)
    run_search(args, teacher, splits, device, config)


def main():
    args = options()
    torch.set_num_threads(2)
    with output_lock(args.output):
        try:
            run_experiment(args)
        except Exception as error:
            publish_status(args, 'failed', str(error), alert=True)
            raise


if __name__ == '__main__':
    main()
