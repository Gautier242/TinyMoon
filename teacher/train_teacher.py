import argparse
import csv
from itertools import zip_longest
import json
import math
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory, mkdtemp
from time import perf_counter

from numpy import generic as numpy_scalar
from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader

from gpu_pacing import GPUPacer
from resource_monitor import ResourceMonitor
from paths import ASSETS, PROJECT, WARG, WEIGHTS
from plots import plot_training_curves, plot_localization


SCENES_TRAIN = (1, 2, 3, 4, 5, 6, 9)


def positive_integer(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('A positive integer is expected.')
    return number


def arguments():
    parser = argparse.ArgumentParser(description='WARG training with loss tracking and separate validation.')
    parser.add_argument('--mode', choices=['lusnar'], default='lusnar', help=argparse.SUPPRESS)
    parser.add_argument('--output-dir', dest='output', type=Path, help='Empty folder reserved for this run.')
    parser.add_argument('--epochs', dest='epochs', type=positive_integer, default=3, help='Maximum number of passes over the data.')
    parser.add_argument('--stop-after-epoch', dest='stop_after_epoch', type=positive_integer,
                        help='Stop after a validation without changing the duration planned by the scheduler.')
    parser.add_argument('--train-scenes', dest='train_scenes', type=int, choices=SCENES_TRAIN, nargs='+', default=SCENES_TRAIN)
    parser.add_argument('--train-pairs', dest='train_pairs', type=positive_integer, help='Total number of training pairs to use.')
    parser.add_argument('--validation-pairs', dest='validation_pairs', type=positive_integer, help='Number of Moon_7 pairs to use.')
    parser.add_argument('--test-pairs', dest='test_pairs', type=positive_integer, help='Number of Moon_8 pairs to use for a short run.')
    parser.add_argument('--batch-size', dest='batch_size', type=positive_integer, default=1)
    parser.add_argument('--workers', type=int, default=0, help='Loading and augmentation processes for LuSNAR training batches.')
    parser.add_argument('--micro-batch-size', dest='micro_batch_size', type=positive_integer, help='Maximum size of a batch processed on the GPU. The optimizer steps once per full batch.')
    parser.add_argument('--image-size', dest='image_size', type=positive_integer, default=256, help='Image side length, a multiple of 16.')
    parser.add_argument('--nodes-per-scale', dest='nodes_per_scale', type=positive_integer, default=8, help='Nodes selected per scale.')
    parser.add_argument('--train-grid', dest='train_grid', type=positive_integer, default=4, help='Number of candidate positions per axis.')
    parser.add_argument('--evaluation-grid', dest='evaluation_grid', type=positive_integer, default=32)
    parser.add_argument('--augmentation', action='store_true')
    parser.add_argument('--warmup', type=int, default=0, help='Number of learning-rate warmup steps.')
    parser.add_argument('--final-test', dest='final_test', action='store_true', help='Evaluate the best weights on Moon_8 after training.')
    parser.add_argument('--test-every', dest='test_every', type=positive_integer, help='Also evaluate the current weights every N epochs.')
    parser.add_argument('--monitor-seconds', dest='monitor_seconds', type=positive_integer, help='Log machine resources every N seconds.')
    parser.add_argument('--gpu-duty-cycle', dest='gpu_duty_cycle', type=float, default=1.0, help='Approximate fraction of time spent working between batches.')
    parser.add_argument('--pause-temperature', type=int, help='Pause batches from this GPU temperature upwards, in °C.')
    parser.add_argument('--validation-target-m', dest='validation_target_m', type=float, help='Stop if the validation mean reaches this threshold.')
    parser.add_argument('--validation-selection', dest='validation_selection',
                        choices=['mean', 'median'], default='mean',
                        help='Error used to choose the best checkpoint.')
    parser.add_argument('--plot-every-steps', dest='plot_every_steps', type=positive_integer, default=100, help='Refresh the curves every N steps.')
    parser.add_argument('--plot-every-epochs', dest='plot_every_epochs', type=positive_integer, default=1, help='Refresh the visuals every N epochs.')
    parser.add_argument('--milestones', dest='milestones', type=positive_integer, nargs='+', default=[], help='Epochs to save in separate folders.')
    parser.add_argument('--examples', dest='examples', type=positive_integer, default=3, help='Number of validation pairs illustrated at each milestone.')
    parser.add_argument('--capture-first-example', dest='capture_first_example', action='store_true',
                        help='Save the tensors and prediction of the first example actually trained on.')
    args = parser.parse_args()
    if args.warmup < 0:
        parser.error('--warmup must be zero or positive.')
    if args.workers < 0:
        parser.error('--workers must be zero or positive.')
    if not 0 < args.gpu_duty_cycle <= 1:
        parser.error('--gpu-duty-cycle must be greater than 0 and at most 1.')
    if args.pause_temperature is not None and not 40 <= args.pause_temperature <= 90:
        parser.error('--pause-temperature must be between 40 and 90 °C.')
    if args.test_every and not args.final_test:
        parser.error('--test-every requires --final-test.')
    if args.test_pairs and not args.final_test:
        parser.error('--test-pairs requires --final-test.')
    if args.micro_batch_size and args.micro_batch_size > args.batch_size:
        parser.error('--micro-batch-size requires LuSNAR and a size no larger than --batch-size.')
    if args.image_size < 128 or args.image_size % 16:
        parser.error('--image-size must be a multiple of 16 and at least 128.')
    if min(args.train_grid, args.evaluation_grid) < 2:
        parser.error('Each grid must contain at least two positions per axis.')
    if args.nodes_per_scale > (args.image_size // 8) ** 2:
        parser.error('--nodes-per-scale exceeds the number of pixels available at the coarsest scale.')
    if args.validation_target_m is not None:
        if not math.isfinite(args.validation_target_m) or args.validation_target_m <= 0:
            parser.error('--validation-target-m requires a positive threshold.')
    if args.stop_after_epoch and args.stop_after_epoch > args.epochs:
        parser.error('--stop-after-epoch must be within the planned number of epochs.')
    if any(epoch > (args.stop_after_epoch or args.epochs) for epoch in args.milestones):
        parser.error('Milestones must be within the number of epochs run.')
    return args


def check_lusnar_directories(scenes):
    raw = WARG / 'data/LuSNAR/raw_data'
    for scene in scenes:
        for asset in ('left_images', 'sat_images', 'depths'):
            folder = raw / f'Moon_{scene}' / asset
            if not folder.is_dir():
                raise SystemExit(f'Missing data folder: {folder}')
    return raw


def limit_worker_threads(_):
    import cv2

    cv2.setNumThreads(1)


def lusnar_loader(dataset, batch_size, shuffle, workers, generator=None):
    options = dict(multiprocessing_context='spawn', persistent_workers=True, prefetch_factor=1,
                   timeout=120, worker_init_fn=limit_worker_threads) if workers else {}
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      collate_fn=dataset.collate_fn, generator=generator, **options)


def lusnar_loaders(args, config, temporary):
    from data.LuSNAR.process_data import create_pair_splits
    from lusnar_dataset import SpawnSafeLocDataset
    from utils.dataset import LocDataset

    train_scenes = tuple(dict.fromkeys(args.train_scenes))
    if args.train_pairs is not None and args.train_pairs < len(train_scenes):
        raise SystemExit('--train-pairs must allow at least one pair per selected scene.')
    evaluation = [('val', 7, args.validation_pairs)]
    if args.final_test:
        evaluation.append(('test', 8, args.test_pairs))
    limits = {scene: limit for _, scene, limit in evaluation}
    scenes = (*train_scenes, *limits)
    raw = check_lusnar_directories(scenes)
    create_pair_splits({f'Moon_{scene}': [scene] for scene in scenes},
                       base_path=str(raw), output_path=str(temporary))
    complete = {}
    for scene in scenes:
        index = temporary / f'Moon_{scene}_data.pth'
        if not index.is_file():
            raise SystemExit(f'Moon_{scene}: no indexed pair. Check the poses and pairs.txt.')
        pairs = torch.load(index, map_location='cpu', weights_only=False)
        available = [pair for pair in pairs if all(Path(pair[key]).is_file() for key in ASSETS)]
        print(f'Moon_{scene} | {len(available)}/{len(pairs)} pairs with all three files.')
        limit = limits.get(scene, args.train_pairs)
        if not available or (limit is None and len(available) != len(pairs)):
            missing = next(Path(pair[key]) for pair in pairs for key in ASSETS if not Path(pair[key]).is_file())
            raise SystemExit(f'Moon_{scene}: first missing file: {missing}')
        complete[scene] = available

    if args.train_pairs is None:
        train = [pair for scene in train_scenes for pair in complete[scene]]
    else:
        # Round-robin keeps every selected scene represented in a small training subset.
        train = [pair for row in zip_longest(*(complete[i] for i in train_scenes)) for pair in row if pair is not None]
    chosen = [('train', train, args.train_pairs),
              *((split, complete[scene], limit) for split, scene, limit in evaluation)]
    loaders = {}
    for split, pairs, limit in chosen:
        if limit is not None and len(pairs) < limit:
            raise SystemExit(f'{split}: {len(pairs)} complete pairs for {limit} requested.')
        training = split == 'train'
        workers = args.workers if training else 0
        dataset_class = SpawnSafeLocDataset if workers else LocDataset
        dataset = dataset_class(pairs[:limit], args.image_size, args.image_size,
                                aug=training and args.augmentation,
                                max_init_offset=config.data.max_train_init_offset if training else config.data.max_test_init_offset,
                                max_aug_offset=config.data.max_aug_offset, max_aug_rotate=config.data.max_aug_rotate,
                                seed=config.seed)
        # The extra test at epoch 5 must not consume the training loader's RNG stream.
        generator = torch.Generator().manual_seed(config.seed) if split == 'test' else None
        loaders[split] = lusnar_loader(dataset, args.batch_size, training, workers, generator)
        print(f'{split} | {len(dataset)} pairs, {len(loaders[split])} batches, {workers} workers.')
    return loaders


@torch.inference_mode()
def validate(model, loader, example_count, pacing, monitor, micro_batch_size=None):
    model.eval()
    errors = []
    initial_errors = []
    examples = []
    for index, batch in enumerate(loader, start=1):
        monitor.batch_number(index)
        predictions = []
        for chunk, _ in micro_batches(batch, micro_batch_size):
            batch_start = pacing.before_batch()
            predictions.append(model(chunk['input'])['t_left2world'].cpu())
            monitor.sample_batch_peak()
            pacing.after_batch(batch_start)
        predicted = torch.cat(predictions)
        true = batch['label']['t_left2world']
        errors.append(torch.linalg.vector_norm(predicted - true, dim=-1))
        initial_errors.append(torch.linalg.vector_norm(batch['input']['t_left2world_init'] - true, dim=-1))
        remaining = max(0, example_count - len(examples))
        examples.extend((batch, predicted, sample) for sample in range(min(remaining, len(predicted))))
    errors = torch.cat(errors)
    if not torch.isfinite(errors).all().item():
        raise SystemExit('Validation produced a non-finite localization error.')
    return {
        'mean_m': errors.mean().item(),
        'median_m': errors.quantile(.5).item(),
        'p95_m': errors.quantile(.95).item(),
        'initial_m': torch.cat(initial_errors).mean().item(),
        'within_1m_pct': (errors <= 1).float().mean().item() * 100,
        'under_3m_pct': (errors < 3).float().mean().item() * 100,
        'pairs': errors.numel(),
    }, examples


def micro_batches(batch, image_size):
    total = len(batch['label']['t_left2world'])
    if image_size is None or total <= image_size:
        yield batch, 1.0
        return
    for start in range(0, total, image_size):
        end = min(start + image_size, total)
        yield {section: {name: value[start:end] for name, value in fields.items()}
               for section, fields in batch.items()}, (end - start) / total


def training_step(trainer, batch, micro_batch_size, pacing, monitor):
    if micro_batch_size is None:
        batch_start = pacing.before_batch()
        result = trainer.step(batch)
        if pacing.part < 1:
            torch.cuda.synchronize(trainer.model.device)
        monitor.sample_batch_peak()
        pacing.after_batch(batch_start)
        return result

    trainer.zero_grad()
    result = dict(loss=0.0, nll_c=0.0, err_c=0.0)
    for chunk, weights in micro_batches(batch, micro_batch_size):
        batch_start = pacing.before_batch()
        prediction = trainer.model(chunk['input'])
        loss, measurements = trainer.model.loss(prediction, chunk['label'])
        if not math.isfinite(measurements['loss']):
            raise SystemExit('Non-finite loss during gradient accumulation.')
        (loss * weights).backward()
        del prediction, loss
        if pacing.part < 1:
            torch.cuda.synchronize(trainer.model.device)
        monitor.sample_batch_peak()
        pacing.after_batch(batch_start)
        for key in result:
            result[key] += measurements[key] * weights
    trainer.optimizer.step()
    trainer.scheduler.step()
    monitor.sample_batch_peak()
    return result


def timed_batches(loader):
    start = perf_counter()
    for batch in loader:
        yield batch, perf_counter() - start
        start = perf_counter()


def measure_step(trainer, batch, micro_batch_size, pacing, monitor):
    start = perf_counter()
    previous_pause = pacing.pause_seconds
    measurements = training_step(trainer, batch, micro_batch_size, pacing, monitor)
    torch.cuda.synchronize(trainer.model.device)
    pause = pacing.pause_seconds - previous_pause
    return measurements, perf_counter() - start - pause, pause


def save_milestone(epoch, model, examples, mode, output, save_exact_inputs=False):
    folder = output / f'epoch-{epoch:03d}'
    folder.mkdir()
    for name in ('curves.png', 'training.csv', 'validation.csv'):
        copyfile(output / name, folder / name)
    torch.save(model.state_dict(), folder / 'warg.pth')
    save_examples(folder, examples, epoch, mode, save_exact_inputs=save_exact_inputs)
    print(f'Milestone {epoch} saved to {folder}', flush=True)


def extract_input(inputs, sample):
    return {key: value[sample:sample + 1].clone() if isinstance(value, torch.Tensor) else
            [item.item() if isinstance(item, numpy_scalar) else item for item in value[sample:sample + 1]]
            for key, value in inputs.items()}


def measure_first_example(trainer, batch, micro_batch_size, pacing, monitor, output):
    example = dict(input=extract_input(batch['input'], 0),
                   reference=batch['label']['t_left2world'][:1].clone())

    def capture(_model, _args, prediction):
        if 'prediction' not in example:
            example['prediction'] = prediction['t_left2world_dict']['combined'][:1].detach().cpu()
            example['probability_reference'] = prediction['total_scores_dict']['combined'][0, 0].item()

    with trainer.model.register_forward_hook(capture):
        measurements = measure_step(trainer, batch, micro_batch_size, pacing, monitor)
    torch.save(example, output / 'first-training-example.pth')
    return measurements


def save_examples(folder, examples, epoch, mode, save_exact_inputs=False, phase='Validation'):
    with (folder / 'positions.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['example', 'rover_image', 'satellite_image', 'error_m',
                         *[f'{kind}_{axis}_m' for kind in ('start', 'reference', 'prediction') for axis in 'xyz']])
        for number, (batch, predicted, sample) in enumerate(examples, start=1):
            inputs = batch['input']
            start = inputs['t_left2world_init'][sample]
            true = batch['label']['t_left2world'][sample]
            pred = predicted[sample]
            paths = [inputs[key][sample] if key in inputs else '' for key in ('left_image_path', 'sat_image_path')]
            writer.writerow([number, *paths, torch.linalg.vector_norm(pred - true).item(),
                             *start.tolist(), *true.tolist(), *pred.tolist()])
            plot_localization(batch, predicted, epoch, mode, folder, sample=sample,
                         name=f'localization-{number:02d}', phase=phase)
            if save_exact_inputs:
                input_data = extract_input(inputs, sample)
                torch.save({'input': input_data, 'reference': true.clone(), 'prediction': pred.clone()},
                           folder / f'inputs-{number:02d}.pth')


def test_checkpoint(model, loader, pacing, monitor, output, mode, epoch, checkpoint_epoch, final=False, micro_batch_size=None):
    name = 'test_final' if final else 'test_periodic'
    with monitor.phase(name, epoch):
        metrics, examples = validate(model, loader, 3, pacing, monitor, micro_batch_size)
    folder = output / 'tests' / ('final' if final else f'epoch-{epoch:03d}')
    folder.mkdir(parents=True)
    with monitor.phase('save_test', epoch):
        save_examples(folder, examples, checkpoint_epoch, mode, save_exact_inputs=True, phase='Test Moon_8')
        if final:
            copyfile(folder / 'localization-01.png', output / 'localization-test.png')
        csv_file = output / 'test.csv'
        exists = csv_file.is_file()
        with csv_file.open('a', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=['type', 'epoch', 'epoch_checkpoint', *metrics])
            if not exists:
                writer.writeheader()
            writer.writerow(dict(type=name, epoch=epoch, epoch_checkpoint=checkpoint_epoch, **metrics))
    print(f'Test Moon_8 | {name} | checkpoint epoch {checkpoint_epoch} | mean {metrics["mean_m"]:.3f} m')


def train(args, config, loaders, model, output, execution_start, pacing, monitor):
    from utils.trainer import Trainer

    trainer = Trainer(config.trainer, model, loaders['train'])
    if args.micro_batch_size and trainer.mixed_precision:
        raise SystemExit('The micro-batch profile uses the precision set in WARG’s public YAML.')
    train_rows, val_rows = [], []
    best = float('inf')
    selection = 'median_m' if args.validation_selection == 'median' else 'mean_m'
    best_epoch = None
    total = 0
    training_elapsed = validation_elapsed = 0.0
    loading_elapsed = compute_elapsed = training_pauses = 0.0
    end = args.stop_after_epoch or args.epochs
    step_fields = ['epoch', 'step', 'loss', 'nll_combined', 'error_train_m', 'lr_next_step',
                   'data_wait_s', 'compute_and_transfers_s', 'pauses_gpu_s']
    val_fields = ['epoch', 'step', 'mean_m', 'median_m', 'p95_m', 'initial_m',
                  'within_1m_pct', 'under_3m_pct', 'pairs']
    archives = output / 'weights'
    archives.mkdir()
    with (
        (output / 'training.csv').open('w', newline='', encoding='utf-8') as train_file,
        (output / 'validation.csv').open('w', newline='', encoding='utf-8') as val_file,
        (output / 'timing.csv').open('w', newline='', encoding='utf-8') as timing_file,
    ):
        train_writer = csv.DictWriter(train_file, fieldnames=step_fields)
        val_writer = csv.DictWriter(val_file, fieldnames=val_fields)
        timing_writer = csv.writer(timing_file)
        train_writer.writeheader()
        val_writer.writeheader()
        timing_writer.writerow(['epoch', 'cumulative_steps', 'training_epoch_s', 'training_cumulative_s',
                                'validation_cumulative_s', 'total_since_preparation_s', 'gpu_pause_cumulative_s',
                                'data_wait_cumulative_s', 'compute_and_transfers_cumulative_s', 'train_pause_cumulative_s'])
        for epoch in range(1, end + 1):
            training_start = perf_counter()
            plotting_time = 0.0
            with monitor.phase('training', epoch):
                model.train()
                for index, (batch, wait_time) in enumerate(timed_batches(loaders['train']), start=1):
                    total += 1
                    monitor.batch_number(index)
                    if total == 1 and args.capture_first_example:
                        result, compute_time, pause = measure_first_example(
                            trainer, batch, args.micro_batch_size, pacing, monitor, output)
                    else:
                        result, compute_time, pause = measure_step(trainer, batch, args.micro_batch_size, pacing, monitor)
                    loading_elapsed += wait_time
                    compute_elapsed += compute_time
                    training_pauses += pause
                    if not math.isfinite(result['loss']):
                        raise SystemExit(f'Non-finite loss at step {total}.')
                    row = dict(epoch=epoch, step=total, loss=result['loss'], nll_combined=result['nll_c'],
                               error_train_m=result['err_c'], lr_next_step=trainer.optimizer.param_groups[0]['lr'],
                               data_wait_s=wait_time, compute_and_transfers_s=compute_time, pauses_gpu_s=pause)
                    train_rows.append(row)
                    train_writer.writerow(row)
                    train_file.flush()
                    print(f'Epoch {epoch}/{args.epochs} | batch {index}/{len(loaders["train"])} | '
                          f'step {total} | loss {row["loss"]:.5f} | train error {row["error_train_m"]:.3f} m')
                    if total % args.plot_every_steps == 0:
                        plotting_start = perf_counter()
                        plot_training_curves(train_rows, val_rows, args.mode, output)
                        plotting_time += perf_counter() - plotting_start

            torch.cuda.synchronize(model.device)
            training_time = perf_counter() - training_start - plotting_time
            training_elapsed += training_time

            milestone = epoch in args.milestones
            validation_start = perf_counter()
            with monitor.phase('validation', epoch):
                metrics, examples = validate(model, loaders['val'], args.examples if milestone else 1,
                                            pacing, monitor, args.micro_batch_size)
            validation_elapsed += perf_counter() - validation_start
            mean = metrics['mean_m']
            row = dict(epoch=epoch, step=total, **metrics)
            val_rows.append(row)
            val_writer.writerow(row)
            val_file.flush()
            print(f'Validation | mean {mean:.3f} m | median {metrics["median_m"]:.3f} m | '
                  f'starting point {metrics["initial_m"]:.3f} m | within 1 m {metrics["within_1m_pct"]:.1f} %')
            target_reached = args.validation_target_m is not None and mean <= args.validation_target_m
            with monitor.phase('save', epoch):
                weights_file = archives / f'epoch-{epoch:03d}.pth'
                temporary_weights = weights_file.with_suffix('.tmp')
                torch.save(model.state_dict(), temporary_weights)
                temporary_weights.replace(weights_file)
                if milestone or target_reached or epoch == end or epoch % args.plot_every_epochs == 0:
                    plot_training_curves(train_rows, val_rows, args.mode, output)
                    batch, predicted, sample = examples[0]
                    plot_localization(batch, predicted, epoch, args.mode, output, sample=sample)
                if milestone:
                    save_milestone(epoch, model, examples, args.mode, output,
                                     save_exact_inputs=args.capture_first_example)
                if metrics[selection] < best:
                    best = metrics[selection]
                    best_epoch = epoch
                    torch.save(model.state_dict(), output / 'best-warg.pth')

            if args.test_every and epoch % args.test_every == 0:
                test_checkpoint(model, loaders['test'], pacing, monitor, output, args.mode, epoch, epoch,
                       micro_batch_size=args.micro_batch_size)
            state = trainer.state_dict()
            state.update(epoch=epoch, step=total, best_epoch=best_epoch)
            resume_tmp = output / 'resume.tmp'
            torch.save(state, resume_tmp)
            resume_tmp.replace(output / 'resume.pth')
            total_time = perf_counter() - execution_start
            timing_writer.writerow([epoch, total, f'{training_time:.6f}', f'{training_elapsed:.6f}',
                                    f'{validation_elapsed:.6f}', f'{total_time:.6f}',
                                    f'{pacing.pause_seconds:.6f}', f'{loading_elapsed:.6f}',
                                    f'{compute_elapsed:.6f}', f'{training_pauses:.6f}'])
            timing_file.flush()
            if milestone:
                copyfile(output / 'timing.csv', output / f'epoch-{epoch:03d}' / 'timing.csv')
                print(f'Timing {epoch} | training {training_elapsed:.2f} s | total {total_time:.2f} s')
            if target_reached:
                print(f'Stopping at epoch {epoch}. Validation threshold reached.')
                break
    if 'test' in loaders:
        weights = torch.load(output / 'best-warg.pth', map_location='cpu', weights_only=True)
        model.load_state_dict(weights)
        test_checkpoint(model, loaders['test'], pacing, monitor, output, args.mode, epoch, best_epoch,
               final=True, micro_batch_size=args.micro_batch_size)
    print(f'Training finished. Results in {output}')


def main():
    execution_start = perf_counter()
    args = arguments()
    sys.path.insert(0, str(WARG))
    from models.build_model import build_model
    from DINOv3 import dinov3_encoder
    from resources import model_size
    from utils.random import set_seed

    config = OmegaConf.load(WARG / 'configs/warg_configs/warg_config.yaml')
    config.data.left_image_size = config.data.sat_image_size = args.image_size
    config.data.batch_size = args.batch_size
    config.data.aug = args.augmentation
    config.data.data_keys = ['train', 'val', 'test'] if args.final_test else ['train', 'val']
    config.model.num_nodes_per_scale = args.nodes_per_scale
    config.model.train_search_steps = args.train_grid
    config.model.eval_search_steps = args.evaluation_grid
    config.trainer.num_epochs = args.epochs
    config.trainer.num_warmup_steps = args.warmup
    set_seed(config.seed)
    if args.gpu_duty_cycle < 1 or args.pause_temperature is not None:
        torch.set_num_threads(2)

    evaluation = (7, 8) if args.final_test else (7,)
    check_lusnar_directories((*args.train_scenes, *evaluation))
    if not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable. Run from the Ubuntu terminal.')
    if not WEIGHTS.is_file():
        raise SystemExit(f'Missing DINOv3 weights: {WEIGHTS}')
    gpu = getattr(torch.cuda.get_device_properties(config.model.device), 'uuid', None)
    pacing = GPUPacer(args.gpu_duty_cycle, args.pause_temperature, gpu)
    output_root = PROJECT / 'runs'
    output_root.mkdir(exist_ok=True)
    output = args.output.resolve() if args.output else Path(mkdtemp(prefix=f'{args.mode}-', dir=output_root))
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise SystemExit(f'The output folder must be empty: {output}')
    print(f'Writing results to {output}')
    OmegaConf.save(config, output / 'configuration-warg.yaml')
    options = dict(vars(args), output=str(output))
    OmegaConf.save(OmegaConf.create(options), output / 'options.yaml')
    protocol = {'famille': 'reference', 'validation_scene': 'Moon_7',
                'test_scene': 'Moon_8' if args.final_test else None,
                'test_interval_epochs': args.test_every,
                'thresholds_m': {'inclusive': [1], 'exclusive': [3]},
                'selection': args.validation_selection, 'seed': config.seed}
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')

    with TemporaryDirectory(prefix='warg-teacher-') as directory, \
         ResourceMonitor(output, args.monitor_seconds, config.model.device, gpu) as monitor:
        temporary = Path(directory)
        with monitor.phase('preparation'):
            loaders = lusnar_loaders(args, config, temporary)
        torch.hub.set_dir(str(temporary))
        hub_checkpoints = temporary / 'checkpoints'
        hub_checkpoints.mkdir()
        (hub_checkpoints / WEIGHTS.name).symlink_to(WEIGHTS)
        dinov3_encoder.REPO_DIR = str(PROJECT / 'dinov3/source')
        dinov3_encoder.weight_paths['dinov3_vitl16'] = str(WEIGHTS)

        with monitor.phase('model_loading'):
            pacing.before_batch()
            model = build_model(config.model)
            model_summary = dict(model_size(model), file_dinov3_bytes=WEIGHTS.stat().st_size)
            (output / 'model.json').write_text(json.dumps(model_summary, indent=2) + '\n')
        train(args, config, loaders, model, output, execution_start, pacing, monitor)
        model_summary['warg_file_bytes'] = (output / 'best-warg.pth').stat().st_size
        (output / 'model.json').write_text(json.dumps(model_summary, indent=2) + '\n')
    if args.monitor_seconds:
        from summary_tracking import generate_report

        generate_report(output)


if __name__ == '__main__':
    main()
