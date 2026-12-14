"""Paths shared by the WARG training and demo scripts."""

from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
WARG = PROJECT / 'warg'
WEIGHTS = PROJECT / 'dinov3/weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth'
ASSETS = ('left_image_path', 'left_depth_path', 'sat_image_path')
