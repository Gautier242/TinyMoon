"""Read the LuSNAR image formats used by the WARG figure scripts."""

import numpy as np
from PIL import Image


SKY = 65504.0


def read_image(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def read_depth(path):
    """Preserve the PFM row order, as the WARG loader does."""
    with path.open("rb") as handle:
        handle.readline()
        width, height = map(int, handle.readline().split())
        scale = float(handle.readline())
        dtype = "<f4" if scale < 0 else ">f4"
        return np.fromfile(handle, dtype).reshape(height, width)
