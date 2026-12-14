"""Tile the two stem convolutions with an input halo aligned to their stride."""


def run_details_by_patches(details, gray, patch_side):
    """Cut in the output grid, with a halo aligned to stride 4.

    Two 3 × 3 stride-2 convolutions give a receptive radius of 3 input pixels.
    A 4-pixel halo keeps these neighbors and aligns the convolution centers
    with those of the full image. At the outer border, the convolution
    applies its own padding, exactly as on the whole image.
    """
    height, width = gray.shape[-2:]
    output_stride = 4
    output_side = patch_side // output_stride
    halo = output_stride
    feature_map = None
    for y in range(0, height // output_stride, output_side):
        y_end = min(y + output_side, height // output_stride)
        top = max(0, output_stride * y - halo)
        bottom = min(height, output_stride * y_end + halo)
        for x in range(0, width // output_stride, output_side):
            x_end = min(x + output_side, width // output_stride)
            left = max(0, output_stride * x - halo)
            right = min(width, output_stride * x_end + halo)
            patched_map = details(gray[..., top:bottom, left:right])
            if feature_map is None:
                feature_map = patched_map.new_empty((gray.shape[0], patched_map.shape[1], height // 4, width // 4))
            offset_y = y - top // output_stride
            offset_x = x - left // output_stride
            feature_map[..., y:y_end, x:x_end] = patched_map[
                ..., offset_y:offset_y + y_end - y, offset_x:offset_x + x_end - x
            ]
    return feature_map
