"""Extract and fine-tune a TinyNAS winner with recalibration before evaluation."""

import argparse
import json
from pathlib import Path
import shutil
from unittest import mock

import torch

from checkpoint_ranking import rankings
from distill_students import quality_key
import finetune_loop
import tinynas_supernet as tinynas

SOURCE_DIR = Path(__file__).resolve().parent
COPIED_LAYERS = ('supernet/resume.pth', 'supernet/summary.json', 'search/search.json')
LOCAL_FILES = {'output', 'project', 'teacher', 'workers', 'device', 'max_pairs', 'max_steps', 'finetune_epochs'}


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True, help='TinyNAS run folder (supernet finished, search finished).')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--teacher', type=Path, required=True)
    parser.add_argument('--project', type=Path, default=tinynas.PROJECT)
    parser.add_argument('--finetune-epochs', type=int, default=None, help='Otherwise those of the run.')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--max-pairs', type=int, default=0)
    parser.add_argument('--max-steps', type=int, default=0)
    parser.add_argument('--notify', action='store_true')
    parser.add_argument('--supernet-checkpoint', type=Path, help='Weights of a supernet from the same space (any epoch).')
    parser.add_argument('--architecture', type=Path, help='search.json, or a JSON file with a network entry.')
    parser.add_argument('--patience', type=int, default=0, help='Early stopping on Moon_7 (0: none).')
    parser.add_argument('--min-epochs', type=int, default=5)
    command = parser.parse_args(argv)
    if (command.supernet_checkpoint is None) != (command.architecture is None):
        parser.error('--supernet-checkpoint and --architecture go together.')
    if min(command.patience, command.min_epochs) < 0:
        parser.error('Patience and minimum must be positive.')
    run = json.loads((command.source_run / 'protocol.json').read_text())
    supernet_argv = []
    for name, value in run['options'].items():
        if name in LOCAL_FILES or value is None:
            continue
        supernet_argv += [f'--{name.replace("_", "-")}', *map(str, value if isinstance(value, list) else [value])]
    epochs = command.finetune_epochs or run['options']['finetune_epochs']
    supernet_argv += ['--output', str(command.output), '--teacher', str(command.teacher), '--project', str(command.project),
                 '--workers', str(command.workers), '--device', command.device, '--max-pairs', str(command.max_pairs),
                 '--max-steps', str(command.max_steps), '--finetune-epochs', str(epochs)] + (['--notify'] if command.notify else [])
    args = tinynas.options(supernet_argv)
    if tinynas.sha(args.teacher) != run['teacher_sha256']:
        parser.error('The teacher checkpoint differs from the one used in the source run.')
    args.source_run = command.source_run.resolve()
    args.patience, args.min_epochs = command.patience, command.min_epochs
    args.supernet_checkpoint = command.supernet_checkpoint and command.supernet_checkpoint.resolve()
    args.architecture = command.architecture and command.architecture.resolve()
    return args


class EarlyStopping(Exception):
    pass


def should_stop(epoch_history, patience, minimum):
    """serie = epochs 0..n (rows with Moon_7); true if last_epoch >= minimum and the best (quality_key, the oldest on ties)
    is at least `patience` epochs behind. patience 0: never."""
    last_epoch = epoch_history[-1]['epoch']
    best_score = min(epoch_history, key=lambda row: (quality_key(row['Moon_7']), row['epoch']))['epoch']
    return patience > 0 and last_epoch >= minimum and last_epoch - best_score >= patience


def read_history(directory):
    epoch_zero = json.loads((directory / 'epoch-00.json').read_text())
    history = directory / 'summary.json'
    return [epoch_zero] + (json.loads(history.read_text())['epochs'] if history.is_file() else [])


def given_network(args):
    data = json.loads(args.architecture.read_text())
    return tinynas.network_from_dict(data['best']['network'] if 'best' in data else data['network'])


def run_from_supernet(args, teacher, splits, device, config):
    """Replaces tinynas_supernet.run_search in --supernet-checkpoint mode: no supernet and no search."""
    if (args.output / 'finished.json').is_file():
        return json.loads((args.output / 'finished.json').read_text())
    model = tinynas.build_student(tinynas.ElasticEncoder(tinynas.largest_network(args.encoder_width, args.resolution, args.decoder_width)), args.train_grid,
                     args.eval_grid, device, config, args.encoder_width, args.decoder_width)
    model.load_state_dict(tinynas.load_checkpoint(args.supernet_checkpoint))
    network_spec, directory = given_network(args), args.output / 'finetune'
    actual = tinynas.train_one_epoch

    def guard(*epoch_args, **epoch_options):  # stop before the next epoch when patience runs out
        if should_stop(read_history(directory), args.patience, args.min_epochs):
            raise EarlyStopping
        return actual(*epoch_args, **epoch_options)
    tinynas.publish_status(args, 'running', 'fine-tuning from a given supernet')
    try:
        with mock.patch.object(tinynas, 'train_one_epoch', guard):
            finetune_loop.fine_tune_with_epoch_zero()(args, model, network_spec, teacher, splits, device, directory)
    except EarlyStopping:
        pass
    history = json.loads((directory / 'summary.json').read_text())
    history['bn'] = 'recalibrated before each measurement'
    tinynas.write_json(directory / 'summary.json', history)
    completed = len(history['epochs'])
    tinynas.choice_coverage(directory, history, completed)
    best_score = min(history['epochs'], key=lambda row: quality_key(row['Moon_7']))['epoch']
    end = dict(best=dict(network=tinynas.network_to_dict(network_spec), parameters=tinynas.space.compute_cost(network_spec)['parameters']),
               best_moon_7_epoch=best_score, epoch=history['epochs'][best_score - 1],
               early_stopping=dict(patience=args.patience, min_epochs=args.min_epochs, completed_epochs=completed,
                                  planned_epochs=args.finetune_epochs, stopped=completed < args.finetune_epochs,
                                  rule='Moon_7, quality_key (rate < 3 m, median, P95), epoch 0 included'))
    tinynas.write_json(args.output / 'finished.json', end)
    tinynas.publish_status(args, 'evaluation_finished', f'Metrics are in {args.output}', alert=True)
    return end


def prepare_from_supernet(args):
    """Mode --supernet-checkpoint: nothing is copied; origin.json keeps the fingerprints of the starting point."""
    origin = args.output / 'origin.json'
    if origin.is_file():
        return json.loads(origin.read_text())
    network_spec = given_network(args)
    state = dict(
        source_run=str(args.source_run), supernet_checkpoint=dict(file_path=str(args.supernet_checkpoint),
                                                          sha256=tinynas.sha(args.supernet_checkpoint)),
        architecture=dict(file_path=str(args.architecture), sha256=tinynas.sha(args.architecture), network=tinynas.network_to_dict(network_spec),
                          parameters=tinynas.space.compute_cost(network_spec)['parameters']),
        early_stopping=dict(patience=args.patience, min_epochs=args.min_epochs),
        source_protocol_sha256=tinynas.sha(args.source_run / 'protocol.json'),
        followup_sources={name: tinynas.sha(SOURCE_DIR / name) for name in ('finetune_tinynas.py', 'finetune_loop.py',
                                                         'checkpoint_ranking.py', 'tinynas_supernet.py')},
        notes=['Options of the --source-run; supernet and architecture given, no search; epoch 0 = '
                   'extracted subnet, BN recalibrated; each epoch measured and archived with BN recalibrated.'])
    tinynas.write_json(origin, state)
    return state


def prepare_run(args):
    """Copy (once) the finished state of the supernet and of the search; refuse an unfinished run."""
    if args.supernet_checkpoint is not None:
        return prepare_from_supernet(args)
    run = json.loads((args.source_run / 'protocol.json').read_text())
    history = json.loads((args.source_run / 'supernet/summary.json').read_text())
    if len(history['epochs']) != sum(args.phase_epochs):
        raise ValueError(f'Supernet not finished: {len(history["epochs"])}/{sum(args.phase_epochs)} epochs.')
    if 'best' not in json.loads((args.source_run / 'search/search.json').read_text()):
        raise ValueError('Search not finished (no "best" entry in search.json).')
    origin = args.output / 'origin.json'
    if origin.is_file():
        return json.loads(origin.read_text())
    for name in COPIED_LAYERS:
        (args.output / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.source_run / name, args.output / name)
    state = dict(
        source_run=str(args.source_run), copied={name: tinynas.sha(args.output / name) for name in COPIED_LAYERS},
        supernet_epoch=len(history['epochs']),
        best=json.loads((args.output / 'search/search.json').read_text())['best'],
        source_run_files=run['sources'], source_protocol_sha256=tinynas.sha(args.source_run / 'protocol.json'),
        followup_sources={name: tinynas.sha(SOURCE_DIR / name) for name in ('finetune_tinynas.py', 'finetune_loop.py',
                                                         'checkpoint_ranking.py', 'tinynas_supernet.py')},
        notes=[
            'Continuation of the run: same options (run protocol), fine-tuning only; epoch 0 = extracted winner, BN '
            'recalibrated; each epoch measured and archived with BN recalibrated (256 pairs, batches of 16).',
            'The original run did not fine-tune this way: its fine-tuning measured with the EMA statistics accumulated at '
            'micro-batch 1.',
            'The tinynas_supernet.py of the continuation may differ from the run one (A: a055..., difference limited to the budget, '
            'budget_de); extraction, training and measurement identical.'])
    tinynas.write_json(origin, state)
    return state


def finish_run(args, origin):
    """finished.json: Moon_7, Moon_8 and joint rankings, epoch 0 included; idempotent."""
    file_path = args.output / 'finished.json'
    end = json.loads(file_path.read_text())
    if 'rankings' in end:
        return end
    epoch_zero = json.loads((args.output / 'finetune/epoch-00.json').read_text())
    history = json.loads((args.output / 'finetune/summary.json').read_text())
    tinynas.choice_coverage(args.output / 'finetune', history, len(history['epochs']) if 'early_stopping' in end
                 else args.finetune_epochs)
    if not (args.output / 'finetune/weights/epoch-00.pth').is_file():
        raise RuntimeError('Incomplete checkpoint or metric coverage : epoch 0 weights')
    end.update(source_run=origin['source_run'], epoch_zero={scene: epoch_zero[scene] for scene in ('Moon_7', 'Moon_8')},
               rankings=rankings([epoch_zero] + history['epochs']),
               rankings_note='Epoch 0 included; the joint ranking (Moon_8) is exploratory; automatic selection '
                                '(best_moon_7_epoch) stays on Moon_7 and epochs 1 to N.')
    tinynas.write_json(file_path, end)
    return end


def run_search(args, run_experiment=tinynas.run_experiment):
    args.output.mkdir(parents=True, exist_ok=True)
    origin = prepare_run(args)
    replaced = (dict(run_search=run_from_supernet) if args.supernet_checkpoint is not None
                else dict(fine_tune_student=finetune_loop.fine_tune_with_epoch_zero()))
    with mock.patch.multiple(tinynas, **replaced):
        run_experiment(args)
    return finish_run(args, origin)


def main():
    args = options()
    torch.set_num_threads(2)
    with tinynas.output_lock(args.output):
        try:
            run_search(args)
        except Exception as erreur:
            tinynas.publish_status(args, 'failed', str(erreur), alert=True)
            raise


if __name__ == '__main__':
    main()
