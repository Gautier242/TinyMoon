"""Train the MobileNetV2 models with WARG geometry and prediction heads."""

import argparse
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

from omegaconf import OmegaConf
import torch
from torch import nn
from torch.nn import functional as F

from building_blocks import InvertedResidual, load_teacher, convolution
from training_utils import (write_atomically, make_loader, load_pairs, write_json,
                              publish_status, move_to_device, output_lock)
from tiled_convolution import run_details_by_patches


PROJECT = Path(__file__).resolve().parents[1]
@dataclass(frozen=True)
class Architecture:
    stem: int
    details: int
    context: int
    width: int
    depth_blocks: int
    expansion: int
    tokens: int = 1024
    dpt: int = 64


# The receptive field and capacity grow mostly at stride 16. The
# prefix keeps two spatial convolutions, with a halo of 4 pixels.
ARCHITECTURES = {
    'mcu-warg-m': Architecture(24, 32, 96, 192, 4, 3),
    'mcu-warg-1m': Architecture(16, 24, 64, 112, 4, 3, tokens=256, dpt=40),
    'mcu-warg-758k': Architecture(12, 20, 48, 96, 4, 3, tokens=192, dpt=36),
}
WARG_STRIDES = (1, 2, 4, 8)


class StudentEncoder(nn.Module):
    """RGB convolutional pyramid and four stride-16 taps for the existing DPT."""

    def __init__(self, arch, dino_channels=1024):
        super().__init__()
        self.patch = 0
        self.arch = arch
        self.register_buffer('image_mean', torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1))
        self.register_buffer('image_std', torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1))
        self.details = nn.Sequential(convolution(3, arch.stem, 3, stride=2),
                                     InvertedResidual(arch.stem, arch.details, 1, 2))
        self.downsampling = nn.Sequential(InvertedResidual(arch.details, arch.context, 2, 2),
                                      InvertedResidual(arch.context, arch.width, arch.expansion, 2))
        self.context = nn.ModuleList(
            InvertedResidual(arch.width, arch.width, arch.expansion, 1)
            for _ in range(arch.depth_blocks))
        self.taps = tuple(arch.depth_blocks * i // 4 - 1 for i in range(1, 5))
        self.token_adapters = nn.ModuleList(
            nn.Sequential(nn.Linear(arch.width, dino_channels), nn.LayerNorm(dino_channels))
            for _ in self.taps)

    def forward(self, image):
        normalized = (image - self.image_mean) / self.image_std
        if self.patch and not self.training:
            fine = run_details_by_patches(self.details, normalized, self.patch)
        else:
            fine = self.details(normalized)
        feature_map = self.downsampling(fine)
        outputs = []
        for index, block in enumerate(self.context):
            feature_map = block(feature_map)
            if index in self.taps:
                # DPT expects a sequence of tokens, flattened row by row.
                outputs.append(self.token_adapters[len(outputs)](feature_map.flatten(2).transpose(1, 2)))
        return outputs

    def get_intermediate_layers(self, image):
        # DPT reads feature_map[0] and does not use a classification token.
        return [(feature_map,) for feature_map in self(image)]


def build_heads(config, arch):
    """The same DPT pyramid; the matching scales are tunable."""
    from models.warg.warg import DPTHead, GraphGenerator, GraphMatcher

    strides = list(WARG_STRIDES)
    dpt_width = arch.dpt
    options = dict(in_channels=arch.tokens, features=dpt_width, final_out_channels=dpt_width,
                   out_channels=[dpt_width // 2, dpt_width, 2 * dpt_width, 2 * dpt_width])
    return SimpleNamespace(
        scale=16, strides=strides,
        dpt=DPTHead(**options),
        graph_generator=GraphGenerator(num_nodes_per_scale=config.model.num_nodes_per_scale,
                                       hid_dim=dpt_width, out_dim=config.model.match_dim,
                                       num_sat_scales=len(strides), strides=strides),
        graph_matcher=GraphMatcher(strides=strides),
    )


def build_student_warg(teacher, arch, train_grid, eval_grid, device, *, config=None):
    from models.warg.warg import WARG

    heads = build_heads(config, arch) if teacher is None or arch.tokens != 1024 else teacher

    class StudentWARG(WARG):
        # The original WARG loader excludes dino.*, which was frozen. Here
        # this name denotes the new trainable encoder to be saved.
        state_dict = nn.Module.state_dict
        load_state_dict = nn.Module.load_state_dict

        def __init__(self):
            nn.Module.__init__(self)
            self.dino = StudentEncoder(arch, arch.tokens)
            self.dpt = deepcopy(heads.dpt).requires_grad_(True)
            self.graph_generator = deepcopy(heads.graph_generator).requires_grad_(True)
            self.graph_matcher = deepcopy(heads.graph_matcher).requires_grad_(True)
            self.scale = heads.scale
            self.strides = list(heads.strides)
            self.train_search_steps = train_grid
            self.eval_search_steps = eval_grid
            self.device = device
            # The WARG temperature was learned with DINO. With a
            # random encoder, starting at 12 avoids an overly sharp softmax.
            with torch.no_grad():
                self.graph_matcher.logit_scale.fill_(math.log(12.0))
            self.to(device)

    return StudentWARG()


def initialize_channels(student, teacher):
    """Copy the first channels of each layer of the 3.37 M model.

    Shrinking keeps the same topology. It perturbs the activations,
    so all weights remain trainable during distillation.
    """
    source = teacher.state_dict()
    targets = student.state_dict()
    if source.keys() != targets.keys():
        raise ValueError('Channel selection requires the same layers.')
    cuts = dict(targets)
    for name, target in targets.items():
        weights = source[name]
        if weights.ndim != target.ndim or any(source_size < target_size for source_size, target_size in zip(weights.shape, target.shape)):
            raise ValueError(f'Cannot shrink {name} from {weights.shape} to {target.shape}.')
        cuts[name] = weights[tuple(slice(0, dimension) for dimension in target.shape)]
    student.load_state_dict(cuts)


@torch.no_grad()
def recalibrate_batch_norm(model, dataset_split, num_pairs=64, seed=0, workers=0, batch_size=1):
    """Recompute the encoder BatchNorm statistics on num_pairs training pairs.

    Cumulative average (momentum=None) over both views, in batches of `batch_size`
    images, without gradient. With batch_size=1 the variance is underestimated: it
    averages the within-image variances and loses that of the means across images.
    """
    layers = [layer for layer in model.dino.modules() if isinstance(layer, nn.modules.batchnorm._BatchNorm)]
    device = next(model.parameters()).device
    state, momentums = model.training, [layer.momentum for layer in layers]
    indices = torch.randperm(len(dataset_split), generator=torch.Generator().manual_seed(seed))[:num_pairs].tolist()
    for layer in layers:
        layer.reset_running_stats()
        layer.momentum = None
    model.dino.train()
    try:
        for _, pairs in make_loader(dataset_split, batch_size, workers, indices=indices):
            for view in ('left_image', 'sat_image'):
                model.dino(pairs['input'][view].to(device))
    finally:
        for layer, momentum in zip(layers, momentums):
            layer.momentum = momentum
        model.train(state)
    return len(indices)


def freeze_batch_norm(model):
    """Use the stored BatchNorm statistics. Call again after each model.train()."""
    for layer in model.dino.modules():
        if isinstance(layer, nn.modules.batchnorm._BatchNorm):
            layer.eval()


def hold_out_scene(pairs, manifest, scene):
    """Remove Moon_<scene> from training to use it as a second validation set, in place."""
    name = f'Moon_{scene}'
    guard = [Path(pair['left_image_path']).parents[1].name == name for pair in pairs['train']]
    if not any(guard):
        raise ValueError(f'No pair of {name} in the training set.')
    for dataset_split in (pairs, manifest):
        dataset_split['held_out'] = [item for item, is_held_out in zip(dataset_split['train'], guard, strict=True) if is_held_out]
        dataset_split['train'] = [item for item, is_held_out in zip(dataset_split['train'], guard, strict=True) if not is_held_out]


def profile_prefix(arch, size, patch):
    """Analytical bound on a few FP32 prefix buffers, in bytes.

    Counts the largest layer activation and, for patches,
    the assembled map. The rest of WARG and the engine allocations
    must be measured separately on the target.
    """
    side = min(size, patch + 8) if patch else size
    activation = 4 * max(arch.stem * (side // 2) ** 2, arch.details * (side // 4) ** 2)
    assembly = 4 * arch.details * (size // 4) ** 2 if patch else 0
    return dict(patch=patch, largest_activation_bytes=activation,
                assembly_bytes=assembly, prefix_proxy_bytes=activation + assembly)


def filter_candidates(args, config):
    selected_candidates, measurements = [], []
    for name, size in product(args.candidates, args.image_sizes):
        arch = ARCHITECTURES[name]
        model = build_student_warg(None, arch, args.train_grid, args.eval_grid, 'cpu', config=config)
        encoder = sum(schedule.numel() for schedule in model.dino.parameters())
        parameters = sum(schedule.numel() for schedule in model.parameters())
        schedules = [profile_prefix(arch, size, patch)
                     for patch in dict.fromkeys(args.patches) if patch < size]
        available = [schedule for schedule in schedules if schedule['prefix_proxy_bytes'] <= args.prefix_budget_mib * 1024**2]
        # The largest allowed patch reduces redundant halos. Full-image
        # mode is equivalent to a patch covering the whole input.
        selected = max(available, key=lambda schedule: schedule['patch'] or size, default=None)
        fits_budget = selected is not None and 4 * parameters <= args.weight_budget_mib * 1024**2
        candidate_profile = dict(architecture=name, size=size, parameters=parameters,
                      encoder=encoder, head=parameters - encoder,
                      fp32_weight_bytes=4 * parameters, schedules=schedules,
                      selected_schedule=selected, fits_budget=fits_budget)
        measurements.append(candidate_profile)
        if fits_budget:
            selected_candidates.append(candidate_profile)
    return selected_candidates, measurements


def feature_map_loss(targets_per_view, maps_per_view):
    distances = []
    for targets, prediction in zip(targets_per_view, maps_per_view, strict=True):
        for (target, *_), feature_map in zip(targets, prediction, strict=True):
            # The narrow students inherit these channels at initialization.
            target = target[..., :feature_map.shape[-1]]
            if target.shape != feature_map.shape:
                raise ValueError('Descriptors must correspond to the same pixels.')
            distances.append(1 - F.cosine_similarity(feature_map, target, dim=-1).mean())
    return torch.stack(distances).mean()


@torch.no_grad()
def compact_targets(teacher, model_input):
    """Predict on the training candidates common to both models.

    We select the WARG training branch while keeping the teacher layers
    in eval mode, notably their BatchNorm.
    """
    feature_maps = []
    hook = teacher.dino.register_forward_hook(lambda _module, _inputs, output: feature_maps.append(output))
    teacher.training = True
    try:
        scores = teacher(model_input)['total_scores_dict']['combined']
    finally:
        teacher.training = False
        hook.remove()
    return [[(feature_map,) for feature_map in view] for view in feature_maps], scores


def score_loss(scores, target, temperature):
    def softened_logits(probabilities):
        return probabilities.clamp_min(1e-12).log() / temperature

    return F.kl_div(F.log_softmax(softened_logits(scores), dim=1),
                    F.softmax(softened_logits(target), dim=1),
                    reduction='batchmean') * temperature ** 2


@torch.no_grad()
def change_lighting(image, generator, probability=.8):
    """Random gain in [0.4, 1.6], then random gamma in [0.5, 2], for images in [0, 1]."""
    # Bilinear resizing can leave [0, 1] by a rounding error.
    image = image.clamp(0, 1)
    gain, exponent, draw = torch.rand(3, image.shape[0], 1, 1, 1, generator=generator).to(image.device)
    changed = (image * (.4 + 1.2 * gain)).clamp(0, 1) ** (2 ** (2 * exponent - 1))
    return torch.where(draw < probability, changed, image)


@torch.no_grad()
def add_occlusion(image, generator, probability=.5):
    """Black rectangle over 10 to 35% of the image, with an aspect ratio between 0.5 and 2."""
    image = image.clone()
    height, width = image.shape[-2:]
    for i, (draw, area, shape, y, x) in enumerate(torch.rand(image.shape[0], 5, generator=generator).tolist()):
        if draw >= probability:
            continue
        area, ratio = (.10 + .25 * area) * height * width, 2 ** (2 * shape - 1)
        box_height = min(height, round((area / ratio) ** .5))
        box_width = min(width, round((area * ratio) ** .5))
        top, left = round(y * (height - box_height)), round(x * (width - box_width))
        image[i, :, top:top + box_height, left:left + box_width] = 0
    return image


def micro_batch_losses(model, teacher, model_input, ground_truth, map_weight, compact, temperature,
                       lighting=None, occlusion=None):
    """Compute localization and distillation losses for one microbatch.

    Lighting and occlusion only change the student's rover image. The teacher sees the original.
    """
    rover_image = model_input['left_image']
    if lighting is not None:
        rover_image = change_lighting(rover_image, lighting)
    if occlusion is not None:
        rover_image = add_occlusion(rover_image, occlusion)
    feature_maps = []
    def keep_best(_module, _entry, output):
        feature_maps.append(output)
    hook = model.dino.register_forward_hook(keep_best) if map_weight else None
    try:
        prediction = model(dict(model_input, left_image=rover_image))
    finally:
        if hook:
            hook.remove()
    supervision, _ = model.loss(prediction, {'t_left2world': ground_truth})
    imitation = score_distillation = supervision.new_zeros(())
    if map_weight:
        if compact:
            targets, teacher_scores = compact_targets(teacher, model_input)
            student_scores = prediction['total_scores_dict']['combined']
            score_distillation = score_loss(student_scores, teacher_scores, temperature)
        else:
            targets = [teacher.dino.get_intermediate_layers(model_input[view])
                      for view in ('left_image', 'sat_image')]
        imitation = feature_map_loss(targets, feature_maps)
    return supervision, imitation, score_distillation


@torch.no_grad()
def evaluate_model(model, loaded, device, scene, grid_size):
    model.eval()
    errors = []
    previous_grid = model.eval_search_steps
    model.eval_search_steps = grid_size
    try:
        for _, batch in loaded:
            model_input, reference = move_to_device(batch, device)
            pose = model(model_input)['t_left2world']
            errors.append((pose - reference).norm(dim=-1).cpu())
    finally:
        model.eval_search_steps = previous_grid
    values = torch.cat(errors).double()
    if not torch.isfinite(values).all():
        raise FloatingPointError('Non-finite localization errors.')
    return dict(scene=scene, grid_size=grid_size, pairs=len(values),
                mean_m=values.mean().item(), median_m=values.quantile(.5).item(),
                p95_m=values.quantile(.95).item(), at_most_1m=int((values <= 1).sum()),
                at_most_1m_pct=(values <= 1).double().mean().item() * 100,
                below_3m=int((values < 3).sum()),
                below_3m_pct=(values < 3).double().mean().item() * 100)


def check_patched_encoder(encoder, image, patch):
    encoder.eval()
    with torch.no_grad():
        encoder.patch = 0
        full = encoder(image)
        encoder.patch = patch
        tile = encoder(image)
    for full_output, tile_output in zip(full, tile, strict=True):
        torch.testing.assert_close(full_output, tile_output, atol=2e-4, rtol=1e-4)
    return max(float((full_output - tile_output).abs().max()) for full_output, tile_output in zip(full, tile))


def quality_key(metrics):
    return (-metrics['below_3m_pct'], metrics['median_m'], metrics['p95_m'])

def reached_submeter(metrics):
    return all(metrics[k] < 1 for k in ('median_m', 'mean_m', 'p95_m'))


def train_student(args, candidate, teacher, config, train, val, directory, device, test=None, calibration=None):
    name, resolution = candidate['architecture'], candidate['size']
    map_weight = args.map_weight
    directory.mkdir(exist_ok=True)
    torch.manual_seed(args.seed)
    compact = args.compact_teacher is not None
    model = build_student_warg(teacher, ARCHITECTURES[name], args.train_grid, args.eval_grid, device,
                          config=config)
    from transformers.optimization import get_cosine_schedule_with_warmup

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, args.warmup, math.ceil(len(train) / args.batch_size) * args.epochs)
    patch = candidate['selected_schedule']['patch']
    sample = val.collate_fn([val[0]])['input']['left_image'].to(device)
    image_std = check_patched_encoder(model.dino, sample, patch)
    history = dict(architecture=name, objective=candidate['objective'], size=resolution,
                 parameters=sum(param.numel() for param in model.parameters()),
                 patch_inference=patch, patch_token_difference=image_std, epochs=[])
    if history['parameters'] != candidate['parameters']:
        raise ValueError('The analytical parameter count differs from the WARG prediction head.')
    checkpoint_path = directory / 'resume.pth'
    best_state = None
    if args.initial_weights and not checkpoint_path.is_file():
        model.load_state_dict(torch.load(args.initial_weights, weights_only=True, map_location='cpu'))
    elif compact and not checkpoint_path.is_file():
        initialize_channels(model, teacher)
    if args.freeze_bn and not checkpoint_path.is_file():
        recalibrate_batch_norm(model, calibration, 256, args.seed, args.workers, batch_size=16)
    if checkpoint_path.is_file():
        state = torch.load(checkpoint_path, weights_only=True, map_location='cpu')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['lr_scheduler'])
        # Recover the step learning rate with the current horizon.
        # LambdaLR keeps here the functions built for this launch.
        for group, base, factor in zip(optimizer.param_groups, scheduler.base_lrs,
                                        scheduler.lr_lambdas, strict=True):
            group['lr'] = base * factor(scheduler.last_epoch)
        history, best_state = state['summary'], state['best_weights']
    best_score = min(map(quality_key, history['epochs']), default=(float('inf'),))
    stop_rules = directory.parent / 'stops.json'
    existing = json.loads(stop_rules.read_text()) if stop_rules.is_file() else {}
    interval = range(len(history['epochs']) + 1, args.epochs + 1) if directory.name not in existing else ()
    for epoch in interval:
        model.train()
        if args.freeze_bn:
            freeze_batch_norm(model)
        start = perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        training_batches = make_loader(train, args.batch_size, args.workers, args.seed + epoch)
        lighting = torch.Generator().manual_seed(args.seed + epoch) if args.lighting else None
        occlusion = torch.Generator().manual_seed(args.seed + 1000 + epoch) if args.occlusion else None
        totals = torch.zeros(3, device=device)
        for index, (_, batch) in enumerate(training_batches, 1):
            optimizer.zero_grad(set_to_none=True)
            total = len(batch['label']['t_left2world'])
            # Splitting the batch limits VRAM without changing the number of AdamW steps.
            for micro_start in range(0, total, args.micro_batch):
                micro_end = min(micro_start + args.micro_batch, total)
                part = {section: {name: value[micro_start:micro_end] for name, value in values.items()}
                          for section, values in batch.items()}
                fraction = (micro_end - micro_start) / total
                model_input, ground_truth = move_to_device(part, device)
                model_input['t_left2world_gt'] = ground_truth
                supervision, imitation, score_distillation = micro_batch_losses(
                    model, teacher, model_input, ground_truth, map_weight, compact, args.temperature,
                    lighting, occlusion)
                loss = supervision + map_weight * imitation + args.score_weight * score_distillation
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite training loss.')
                (loss * fraction).backward()
                totals += torch.stack((supervision.detach(), imitation.detach(),
                                       score_distillation.detach())) * len(ground_truth)
            optimizer.step()
            scheduler.step()
            if index % 100 == 0 or index == len(training_batches):
                print(f'{directory.name} · epoch {epoch}/{args.epochs} · batch {index}/{len(training_batches)}', flush=True)
        metrics = evaluate_model(model, make_loader(val, 1, args.workers), device, 'Moon_7', args.eval_grid)
        supervised_loss, feature_map_loss_value, scores = (totals / len(train)).tolist()
        epoch_record = dict(epoch=epoch, supervised_loss=supervised_loss, feature_map_loss=feature_map_loss_value,
                            score_loss=scores, duration_s=perf_counter() - start,
                            peak_allocated_vram_bytes=torch.cuda.max_memory_allocated(device), **metrics)
        epoch_record['Moon_7'] = metrics
        if test is not None:
            epoch_record['Moon_8'] = evaluate_model(model, make_loader(test, 1, args.workers), device, 'Moon_8', 256)
        archive = directory / 'weights'
        archive.mkdir(exist_ok=True)
        write_atomically(archive / f'epoch-{epoch:02d}.pth', model.state_dict(), torch.save)
        history['epochs'].append(epoch_record)
        reached = args.stop_below_1m and reached_submeter(metrics)
        if quality_key(epoch_record) < best_score or reached:
            best_score = quality_key(epoch_record)
            history['best_epoch'] = epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        write_atomically(checkpoint_path, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                  lr_scheduler=scheduler.state_dict(),
                                  best_weights=best_state, summary=history), torch.save)
        write_json(directory / 'summary.json', history)
        print(f'{directory.name} · epoch {epoch} · Moon_7 median {metrics["median_m"]:.3f} m', flush=True)
        if reached:
            existing[directory.name] = {'state': 'Criterion stop', 'epoch': epoch,
                                     'reason': 'Median, mean and P95 under 1 m on Moon_7.'}
            write_json(stop_rules, existing)
            print(f'{directory.name} · target under 1 m reached, stopping at epoch {epoch}.', flush=True)
            break
    weights = directory / 'best-student.pth'
    write_atomically(weights, best_state, torch.save)
    if test is not None:
        from checkpoint_ranking import rankings

        write_json(directory / 'rankings-by-epoch.json', rankings(history['epochs']))
    val_best = history['epochs'][history['best_epoch'] - 1]
    return dict(trial=directory.name, weight_bytes=weights.stat().st_size,
                epoch=history['best_epoch'], validation=val_best, **candidate)


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('profile', 'verification', 'full'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--project', type=Path, default=PROJECT)
    parser.add_argument('--candidates', nargs='+', choices=ARCHITECTURES,
                   default=['mcu-warg-m'])
    parser.add_argument('--image-sizes', nargs='+', type=int, default=[384, 512])
    parser.add_argument('--patches', nargs='+', type=int, default=[0, 256, 128, 64], help='0 for full image.')
    parser.add_argument('--objectives', choices=('maps',), default='maps')
    parser.add_argument('--weight-budget-mib', type=float, default=160.0, help='Computed budget of FP32 parameters.')
    parser.add_argument('--prefix-budget-mib', type=float, default=8.0, help='Budget of a few early FP32 buffers.')
    parser.add_argument('--train-pairs', type=int, default=1024)
    parser.add_argument('--val-pairs', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--train-grid', type=int, default=32)
    parser.add_argument('--eval-grid', type=int, default=64)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--micro-batch', type=int, default=1)
    parser.add_argument('--warmup', type=int, default=0)
    parser.add_argument('--augmentation', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--map-weight', type=float, default=4.0)
    parser.add_argument('--compact-teacher', type=Path,
                   help='Inference weights of the distilled 3.37 M for the narrow students.')
    parser.add_argument('--teacher-checkpoint', type=Path, help='Checkpoint from the WARG teacher training run.')
    parser.add_argument('--score-weight', type=float, default=1.0)
    parser.add_argument('--temperature', type=float, default=2.0)
    parser.add_argument('--initial-weights', type=Path, help='Continue from a student with the same architecture.')
    parser.add_argument('--freeze-bn', action='store_true', help='Compute BatchNorm statistics once, then keep them fixed.')
    parser.add_argument('--lighting', action='store_true', help='Random gain and gamma on the rover image.')
    parser.add_argument('--occlusion', action='store_true', help='Random black rectangle on the rover image.')
    parser.add_argument('--stop-below-1m', action='store_true',
                   help='Stop an architecture if all three Moon_7 measures are under 1 m.')
    parser.add_argument('--test-final', action='store_true', help='Evaluate on Moon_8 only with a locked candidate.')
    parser.add_argument('--notify', action='store_true')
    args = parser.parse_args(argv)
    if args.teacher_checkpoint is not None:
        args.teacher_checkpoint = args.teacher_checkpoint.resolve()
        if not args.teacher_checkpoint.is_file() or args.compact_teacher:
            parser.error('--teacher-checkpoint requires an existing file and is exclusive with --compact-teacher.')
    if any(size < 128 or size % 16 or size > 1024 for size in args.image_sizes):
        parser.error('Resolutions must be multiples of 16 between 128 and 1,024.')
    if any(size < 0 or size % 4 for size in args.patches):
        parser.error('Patches must be positive multiples of 4, or 0.')
    if any(len(set(value)) != len(value) for value in (args.candidates, args.image_sizes)):
        parser.error('Candidates and input sizes must be unique.')
    if (min(args.epochs, args.batch_size, args.micro_batch, args.train_pairs, args.val_pairs) < 1
            or min(args.workers, args.warmup) < 0 or
            min(args.train_grid, args.eval_grid) < 2 or
            not all(math.isfinite(value) and value > 0 for value in (args.lr, args.map_weight,
                                                        args.weight_budget_mib, args.prefix_budget_mib,
                                                        args.score_weight, args.temperature))):
        parser.error('Budgets, rates and pair counts must be positive.')
    if args.mode != 'full' and (args.train_pairs > 10020 or args.val_pairs > 1625):
        parser.error('The limits exceed LuSNAR.')
    if args.test_final and (args.mode != 'full' or (len(args.candidates), len(args.image_sizes)) != (1, 1)):
        parser.error('The final Moon_8 evaluation requires full mode with one architecture and input size.')
    narrow_candidates = [ARCHITECTURES[name].tokens < 1024 for name in args.candidates]
    if args.compact_teacher:
        args.compact_teacher = args.compact_teacher.resolve()
        if not args.compact_teacher.is_file() or not all(narrow_candidates):
            parser.error('The 3.37 M weights are used with the narrow candidates in distillation.')
    elif args.mode != 'profile' and any(narrow_candidates):
        parser.error('The narrow candidates require --compact-teacher.')
    args.project = args.project.resolve()
    args.output = args.output.resolve()
    return args


def publish_protocol(file_path, protocol):
    if file_path.is_file() and json.loads(file_path.read_text()) != protocol:
        raise ValueError("Run configuration differs from the existing protocol. Choose a new output directory.")
    write_json(file_path, protocol)


def run_experiment(args):
    sys.path.insert(0, str(args.project / 'warg'))
    warg_profile = args.project / 'warg/configs/warg_configs/warg_config.yaml'
    config = OmegaConf.load(warg_profile)
    selected_candidates, profiles = filter_candidates(args, config)
    if not selected_candidates:
        raise ValueError('No candidate meets the supplied budgets.')
    profiles_file = args.output / 'profiles.json'
    if args.mode == 'profile':
        write_json(profiles_file, profiles)
        for profile in profiles:
            print(profile['architecture'], profile['size'], profile['parameters'], profile['selected_schedule'], profile['fits_budget'])
        publish_status(args, 'evaluation_finished', f'{len(selected_candidates)} configurations pass both budgets.')
        return
    if not torch.cuda.is_available():
        raise RuntimeError('Student training requires a CUDA GPU.')
    device = torch.device('cuda:0')
    if torch.cuda.mem_get_info(device)[0] < 8 * 1024**3:
        raise RuntimeError('Student training requires 8 GiB of free GPU memory for the teacher and student.')
    from utils.dataset import LocDataset

    checkpoint = (args.compact_teacher or args.teacher_checkpoint or
                  args.project / 'runs/warg-teacher/best-warg.pth')
    pairs, manifest = load_pairs(args.project, args.mode != 'full', args.seed,
                                      {'train': args.train_pairs, 'val': args.val_pairs})
    plan = [dict(candidate, objective=args.objectives) for candidate in selected_candidates]

    def trial_name(experiment):
        return f'{experiment["architecture"]}-{experiment["size"]}-distilled'

    protocol = dict(
        family='compression', mode=args.mode, student_size=plan[0]['size'] if len(args.image_sizes) == 1 else None,
        grids=[args.train_grid, args.eval_grid, 256], epochs=args.epochs,
        pairs={name: len(value) for name, value in pairs.items()},
        distillation_type='cascade' if args.compact_teacher else 'descriptors',
        plan=[[trial_name(profile).rsplit('-', 1)[0], 1.0] for profile in plan],
        candidates=plan, pairs_fingerprint=sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
        teacher_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
        warg_config_sha256=sha256(warg_profile.read_bytes()).hexdigest(),
        sources={name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                 for name in ('distill_students.py', 'building_blocks.py',
                           'training_utils.py', 'tiled_convolution.py')},
        options={name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()
                 if name != 'notify'},
    )
    publish_protocol(args.output / 'protocol.json', protocol)
    write_json(profiles_file, profiles)
    write_json(args.output / 'pairs.json', manifest)
    if args.compact_teacher:
        teacher = build_student_warg(None, ARCHITECTURES['mcu-warg-m'], args.train_grid,
                            args.eval_grid, device, config=config)
        teacher.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu', mmap=True))
        teacher.eval().requires_grad_(False)
    else:
        teacher = load_teacher(args.project, config, checkpoint, args.eval_grid, device)

    def dataset(split, size, aug=None):
        return LocDataset(
            pairs[split], size, size, aug=split == 'train' and args.augmentation if aug is None else aug,
            max_init_offset=(config.data.max_train_init_offset if split == 'train'
                             else config.data.max_test_init_offset),
            max_aug_offset=config.data.max_aug_offset, max_aug_rotate=config.data.max_aug_rotate,
            seed=args.seed)

    ranking = []
    for candidate in plan:
        name = trial_name(candidate)
        print(f'Experiment · {name}', flush=True)
        size = candidate['size']
        result = train_student(args, candidate, teacher, config, dataset('train', size), dataset('val', size),
                             args.output / name, device,
                             test=dataset('test', size) if 'test' in pairs else None,
                             calibration=dataset('train', size, aug=False) if args.freeze_bn else None)
        if args.mode != 'full':
            write_json(args.output / name / 'verification.json', result['validation'])
        ranking.append(result)
        ranking.sort(key=lambda profile: quality_key(profile['validation']))
        write_json(args.output / 'ranking.json', ranking)
        torch.cuda.empty_cache()
    publish_status(args, 'training_finished', f'{len(ranking)} candidates evaluated on Moon_7.', alert=True)
    if args.mode != 'full':
        ref = evaluate_model(teacher, make_loader(dataset('val', 1024), 1, args.workers),
                      device, 'Moon_7', args.eval_grid)
        write_json(args.output / 'warg-reference.json', ref)
    if args.test_final:
        selected = ranking[0]
        model = build_student_warg(teacher, ARCHITECTURES[selected['architecture']], args.train_grid, 256,
                              device, config=config)
        model.dino.patch = selected['selected_schedule']['patch']
        directory = args.output / selected['trial']
        model.load_state_dict(torch.load(directory / 'best-student.pth', weights_only=True, map_location='cpu'))
        metrics = evaluate_model(model, make_loader(dataset('test', selected['size']), 1, args.workers),
                          device, 'Moon_8', 256)
        write_json(directory / 'test.json', metrics)
        del model
        ref = evaluate_model(teacher, make_loader(dataset('test', 1024), 1, args.workers), device, 'Moon_8', 256)
        write_json(args.output / 'warg-reference.json', ref)
    publish_status(args, 'evaluation_finished', f'Rankings and metrics are in {args.output}', alert=True)


def main(argv=None):
    args = options(argv)
    torch.set_num_threads(2)
    with output_lock(args.output):
        publish_status(args, 'running', f'{args.mode} · {args.output}')
        try:
            run_experiment(args)
        except Exception as error:
            publish_status(args, 'failed', str(error), alert=True)
            raise


if __name__ == '__main__':
    main()
