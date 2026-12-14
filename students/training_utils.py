"""LuSNAR splits, batch loading, and atomic checkpoint and report writes."""

from collections import defaultdict, deque
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import random
from shutil import which
import subprocess
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import DataLoader


SCENES = {'train': [1, 2, 3, 4, 5, 6, 9], 'val': [7], 'test': [8]}


EXPECTED_PAIR_COUNTS = {'train': 10020, 'val': 1625, 'test': 1350}


PREVIOUSLY_USED_PAIRS = {
    ('1693502147255965440', '6'), ('1693502017276837120', '8'),
    ('1693502138077703424', '6'), ('1693502056198593536', '7'),
}


def write_atomically(path, value, write_function):
    """After an interruption, the final name still refers to a complete write."""
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as stream:
        write_function(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def write_json(path, value):
    content = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    write_atomically(path, content.encode(), lambda data, stream: stream.write(data))


def publish_status(args, phase, message, alert=False):
    """The JSON and the log remain available even without a graphical desktop."""
    timestamp = datetime.now(timezone.utc).isoformat()
    write_json(args.output / 'status.json', dict(phase=phase, date_utc=timestamp, message=message))
    print(f'{timestamp} · {phase} · {message}', flush=True)
    if alert and args.notify and which('notify-send'):
        try:
            subprocess.run(['notify-send', 'TinyMoon · ' + phase, message],
                           timeout=3, check=False, capture_output=True)
        except (OSError, subprocess.TimeoutExpired):
            pass  # The trace remains the source of truth.


@contextmanager
def output_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.lock').open('w') as file_path:
        fcntl.flock(file_path, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def stratified_sample(pairs, count, rng):
    """Do one pass over the scenes at a time, so as not to sample a single terrain."""
    per_scene = defaultdict(list)
    for pair in pairs:
        per_scene[Path(pair['left_image_path']).parents[1].name].append(pair)
    scenes = list(per_scene.values())
    for scene in scenes:
        rng.shuffle(scene)
    rng.shuffle(scenes)
    active_layers = deque(scenes)
    selection = []
    while len(selection) < count:
        scene = active_layers.popleft()
        selection.append(scene.pop())
        if scene:
            active_layers.append(scene)
    return selection


def load_pairs(project, smoke_test, seed, limits):
    from data.LuSNAR.process_data import create_pair_splits

    # The technical check stops at Moon_7. It does not open Moon_8.
    scenes = {name: ids for name, ids in SCENES.items() if not smoke_test or name != 'test'}
    with TemporaryDirectory(prefix='student-lusnar-') as tmp:
        create_pair_splits(scenes, str(project / 'warg/data/LuSNAR/raw_data'), tmp)
        pairs = {name: torch.load(Path(tmp) / f'{name}_data.pth', weights_only=False)
                  for name in scenes}
    counts = {name: len(items) for name, items in pairs.items()}
    if counts != {name: EXPECTED_PAIR_COUNTS[name] for name in scenes}:
        raise ValueError(f'LuSNAR is incomplete or its splits differ from the reference : {counts}')
    if 'test' in pairs:
        pairs['test'] = [p for p in pairs['test']
                         if (Path(p['left_image_path']).stem, Path(p['sat_image_path']).stem)
                         not in PREVIOUSLY_USED_PAIRS]
        if len(pairs['test']) != EXPECTED_PAIR_COUNTS['test'] - len(PREVIOUSLY_USED_PAIRS):
            raise ValueError('The four initial inference pairs do not match Moon_8.')
    if smoke_test:
        rng = random.Random(seed)
        for name, count in limits.items():
            pairs[name] = stratified_sample(pairs[name], count, rng)

    manifest = {name: [[p['left_image_path'], p['sat_image_path'],
                        float(p['x_offset_ratio']), float(p['y_offset_ratio'])] for p in items]
                 for name, items in pairs.items()}
    if len({tuple(p) for items in manifest.values() for p in items}) != sum(map(len, manifest.values())):
        raise ValueError('Duplicate pair and initial position in the manifest.')
    for items in pairs.values():
        for pair in items:
            for key in ('left_image_path', 'sat_image_path', 'left_depth_path'):
                if not Path(pair[key]).is_file():
                    raise FileNotFoundError(pair[key])
    return pairs, manifest


class IndexedPairs:
    """Associate the stable index of each pair with its teacher targets."""

    def __init__(self, dataset, indices=None):
        self.dataset = dataset
        self.indices = range(len(dataset)) if indices is None else indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        index = self.indices[index]
        return index, self.dataset[index]

    def collate_pairs(self, rows):
        indices, pairs = zip(*rows)
        batch_size = self.dataset.collate_fn(pairs)
        # The reference is available in label to compute the loss.
        del batch_size['input']['t_left2world_gt']
        return torch.tensor(indices), batch_size


def make_loader(pairs, batch_size, workers, seed=None, indices=None):
    source = IndexedPairs(pairs, indices)
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    return DataLoader(source, batch_size=batch_size, num_workers=workers, collate_fn=source.collate_pairs,
                      shuffle=seed is not None, generator=generator,
                      pin_memory=True, prefetch_factor=1 if workers else None)


def move_to_device(batch_size, device):
    input_features = {name: value.to(device, non_blocking=True) for name, value in batch_size['input'].items()
              if isinstance(value, torch.Tensor)}
    return input_features, batch_size['label']['t_left2world'].to(device, non_blocking=True)
