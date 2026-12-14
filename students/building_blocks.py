"""MobileNetV2 building blocks and loading the retrained WARG teacher."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn


def convolution(in_channels, out_channels, kernel_size, stride=1, groups=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=kernel_size // 2,
                  groups=groups, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
    )


class InvertedResidual(nn.Module):
    """MobileNetV2 block. Expansion comes before the per-channel spatial filter.

    The final projection is linear. A residual connection is possible
    when input and output have the same shape.
    """

    def __init__(self, in_channels, out_channels, expansion, stride):
        super().__init__()
        hidden_channels = in_channels * expansion
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 1, bias=False), nn.BatchNorm2d(hidden_channels), nn.ReLU6(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, stride=stride, padding=1, groups=hidden_channels, bias=False),
            nn.BatchNorm2d(hidden_channels), nn.ReLU6(),
            nn.Conv2d(hidden_channels, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels),
        )
        self.use_residual = stride == 1 and in_channels == out_channels

    def forward(self, image):
        result = self.block(image)
        return result + image if self.use_residual else result


def load_teacher(project, config, checkpoint, grid_size, device):
    from models.build_model import build_model
    from DINOv3 import dinov3_encoder

    config.model.device = str(device)
    config.model.eval_search_steps = grid_size
    dinov3_encoder.REPO_DIR = str(project / 'dinov3/source')
    dino = project / 'dinov3/weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth'
    dinov3_encoder.weight_paths['dinov3_vitl16'] = str(dino)
    old_cache = torch.hub.get_dir()
    with TemporaryDirectory(prefix='tinymoon-teacher-') as cache:
        directory = Path(cache) / 'checkpoints'
        directory.mkdir()
        (directory / dino.name).symlink_to(dino)
        torch.hub.set_dir(cache)
        try:
            teacher = build_model(config.model).eval().requires_grad_(False)
        finally:
            torch.hub.set_dir(old_cache)
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if weights.keys() != teacher.state_dict().keys():
        raise ValueError('Use the retrained WARG checkpoint compatible with DINOv3 ViT-L/16.')
    teacher.load_state_dict(weights)
    return teacher
