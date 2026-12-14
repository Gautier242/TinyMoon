"""Evaluate Mao’s weights on his LuSNAR examples with the reference WARG."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
from statistics import mean, median
import sys
from tempfile import TemporaryDirectory, mkdtemp
from typing import Any
from urllib.request import urlopen

from omegaconf import OmegaConf
from safetensors.torch import load_file, save_file
import torch

from paths import ASSETS, PROJECT, WARG, WEIGHTS


REVISION = '40ac08aec73f6f1842d964fa156f9a1b5b8e3b3d'
ARCHIVE_URL = f'https://huggingface.co/maochen-casia/warg_demo/resolve/{REVISION}/checkpoints/warg_pretrain/checkpoint.pth'
ARCHIVE_SHA256 = 'b2ece943158c6627ae9bd8b8e47dd3b8196c033cf36ca95599545013e3439f76'
DINO_SHA256 = '8aa4cbddda325040fc78db2c272754af6ebe8ff2c55f6ec4f1964d8890f66035'
CHECKPOINT = PROJECT / 'checkpoints/warg/author-epoch6.safetensors'
TENSOR_SHA256 = '6d45ec2a14eb1c2e8423d803d530997f48bf0f75c660140f62dee36445b47662'
OMEGACONF_METADATA_TYPES = ('omegaconf.dictconfig.DictConfig', 'omegaconf.listconfig.ListConfig',
                     'omegaconf.nodes.AnyNode', 'omegaconf.base.Metadata', 'omegaconf.base.ContainerMetadata')


def sha256(file):
    with file.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def tensor_fingerprint(state):
    """Hash the tensors independently of the container metadata."""
    digest = hashlib.sha256()
    for key in sorted(state):
        value = state[key].contiguous()
        digest.update(str((key, str(value.dtype), tuple(value.shape))).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def author_weights(local_archive):
    if CHECKPOINT.is_file():
        state = load_file(CHECKPOINT)
        if tensor_fingerprint(state) == TENSOR_SHA256:
            return state

    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=CHECKPOINT.parent) as directory:
        temp = Path(directory)
        archive = local_archive
        if archive is None:
            archive = temp / 'checkpoint.pth'
            with urlopen(ARCHIVE_URL, timeout=60) as response, archive.open('wb') as stream:
                shutil.copyfileobj(response, stream)
        if sha256(archive) != ARCHIVE_SHA256:
            raise ValueError('The SHA-256 of the WARG checkpoint differs from Mao’s revision.')

        # Configuration objects are replaced with inert containers.
        allowed = [(type(name.rsplit('.', 1)[-1], (), {}), name) for name in OMEGACONF_METADATA_TYPES]
        with torch.serialization.safe_globals([*allowed, dict, list, int, Any, defaultdict]):
            state = torch.load(archive, map_location='cpu', weights_only=True)['best_val_param']
        if tensor_fingerprint(state) != TENSOR_SHA256:
            raise ValueError('The tensors differ from the audited WARG checkpoint.')
        temporary = temp / CHECKPOINT.name
        save_file(state, temporary, metadata={'source_section': 'best_val_param',
                  'source_sha256': ARCHIVE_SHA256, 'repo_revision': REVISION})
        temporary.replace(CHECKPOINT)
    return state


def demo_dataset(directory, config):
    from utils.dataset import LocDataset

    spec = json.loads((directory / 'samples.json').read_text(encoding='utf-8'))
    pairs = []
    for sample in spec['samples']:
        pair = {}
        for name in ASSETS:
            file = (directory / sample[name]).resolve()
            if not file.is_relative_to(directory) or not file.is_file():
                raise ValueError(f'LuSNAR file missing or outside the demo: {sample[name]}')
            pair[name] = str(file)
        for name in ('K_left', 'K_sat', 'R_left2world', 'R_sat2world', 't_left2world', 't_sat2world'):
            pair[name] = torch.tensor(sample[name], dtype=torch.float32)
        for name in ('x_offset_ratio', 'y_offset_ratio'):
            pair[name] = float(sample[name])
        pairs.append(pair)
    image_size = spec['image_size_px']
    dataset = LocDataset(pairs, image_size, image_size, aug=False, max_init_offset=spec['max_init_offset_m'], seed=config.seed)
    return dataset, spec


@torch.inference_mode()
def evaluate(model, dataset, spec, limit=None):
    results = []
    for index, sample in enumerate(spec['samples'][:limit]):
        batch = dataset.collate_fn([dataset[index]])
        inputs = batch['input']
        del inputs['t_left2world_gt']
        pose = model(inputs)['t_left2world'][0].cpu()
        reference = batch['label']['t_left2world'][0]
        error = (pose - reference).norm().item()
        results.append(dict(index=sample['test_index'], image=sample['left_image_path'],
                              start_m=inputs['t_left2world_init'][0].tolist(), reference_m=reference.tolist(),
                              prediction_m=pose.tolist(), error_m=error))
    errors = [r['error_m'] for r in results]
    return dict(scene=spec['scene'], pairs=len(errors), mean_error_m=mean(errors),
                error_median_m=median(errors), tensors_sha256=TENSOR_SHA256, predictions=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo', type=Path, default=PROJECT / 'data/author-demo/data/LuSNAR/Moon_8')
    parser.add_argument('--dino', type=Path, default=WEIGHTS)
    parser.add_argument('--author-checkpoint', dest='author_checkpoint', type=Path, help='Local copy of the authors’ checkpoint.')
    parser.add_argument('--output-dir', dest='output', type=Path)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--limit', type=int, help='Evaluate only the first N demo pairs.')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive.')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable. Use --device cpu for a CPU smoke run.')
    if not args.dino.is_file() or sha256(args.dino) != DINO_SHA256:
        parser.error(f'Official DINOv3 ViT-L/16 weights missing or different: {args.dino}')
    if not (args.demo / 'samples.json').is_file():
        parser.error(f'Missing LuSNAR demo: {args.demo}. See the commands in the README.')

    sys.path.insert(0, str(WARG))
    from models.build_model import build_model
    from DINOv3 import dinov3_encoder

    torch.set_num_threads(2)
    config = OmegaConf.load(WARG / 'configs/warg_configs/warg_config.yaml')
    config.model.device = 'cuda:0' if args.device == 'cuda' else 'cpu'
    dataset, spec = demo_dataset(args.demo.resolve(), config)
    state = author_weights(args.author_checkpoint)
    with TemporaryDirectory(prefix='tinymoon-') as directory:
        torch.hub.set_dir(directory)
        cache = Path(directory) / 'checkpoints'
        cache.mkdir()
        (cache / args.dino.name).symlink_to(args.dino.resolve())
        dinov3_encoder.REPO_DIR = str(PROJECT / 'dinov3/source')
        dinov3_encoder.weight_paths['dinov3_vitl16'] = str(args.dino.resolve())
        model = build_model(config.model).eval()
        expected = model.state_dict()
        if expected.keys() != state.keys() or any(expected[k].shape != state[k].shape or expected[k].dtype != state[k].dtype
                                                for k in expected):
            raise ValueError('Mao’s checkpoint differs from the expected WARG architecture.')
        model.load_state_dict(state)
        result = evaluate(model, dataset, spec, args.limit)
    if args.output:
        output = args.output
        output.mkdir(parents=True)
    else:
        root = PROJECT / 'runs'
        root.mkdir(parents=True, exist_ok=True)
        output = Path(mkdtemp(prefix='author-demo-', dir=root))
    (output / 'predictions.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(f"{result['pairs']} pairs, mean error {result['mean_error_m']:.3f} m. {output}")


if __name__ == '__main__':
    main()
