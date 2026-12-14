import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import torch


MODES = {'terrain': 'Paired artificial terrain', 'synthetic': 'Synthetic', 'lusnar': 'LuSNAR'}


def save_figure(figure, output, name):
    temporary = output / f'.{name}.png'
    figure.savefig(temporary, dpi=150)
    plt.close(figure)
    temporary.replace(output / f'{name}.png')


def plot_training_curves(train, val, mode, output):
    figure, (loss, error) = plt.subplots(2, 1, figsize=(9, 6.4), constrained_layout=True)
    figure.suptitle(f'WARG training · {MODES[mode]}', fontsize=15)
    loss.plot([row['step'] for row in train], [row['loss'] for row in train], color='#3457aa', alpha=.58)
    loss.set(title='Loss per batch', xlabel='Optimization step', ylabel='Total NLL (unitless)')
    if val:
        epochs = [row['epoch'] for row in val]
        for key, label, color in [('mean_m', 'WARG mean', '#047770'),
                                  ('median_m', 'WARG median', '#3457aa'),
                                  ('initial_m', 'Starting point mean', '#6f7580')]:
            error.plot(epochs, [row[key] for row in val], marker='o', color=color, label=label)
        error.legend(fontsize=9)
    error.set(title='Validation localization error', xlabel='Epoch', ylabel='Distance (m)')
    error.xaxis.get_major_locator().set_params(integer=True)
    for axes in (loss, error):
        axes.grid(alpha=.22)
        axes.spines[['top', 'right']].set_visible(False)
    save_figure(figure, output, 'curves')


def plot_localization(batch, predicted, epoch, mode, output, sample=0, name='localization', phase='Validation'):
    from transform import world2image

    inputs = batch['input']
    true = batch['label']['t_left2world'][sample]
    positions = torch.stack((inputs['t_left2world_init'][sample], true, predicted[sample]))
    distances = torch.linalg.vector_norm(positions - true, dim=1)
    # Project the ground footprints using the same convention as LuSNAR augmentation.
    ground = positions.clone()
    ground[:, 2] = 0
    index = slice(sample, sample + 1)
    coords = world2image(ground[None], inputs['K_sat'][index], inputs['R_sat2world'][index],
                         inputs['t_sat2world'][index])[0].numpy()
    figure, (rover, depth_ax, satellite) = plt.subplots(1, 3, figsize=(13.6, 4.6), constrained_layout=True)
    figure.suptitle(f'{phase} · {MODES[mode]} · epoch {epoch}  |  '
                    f'Error on this example {distances[2].item():.2f} m', fontsize=15)
    rover.imshow(inputs['left_image'][sample].permute(1, 2, 0).numpy())
    rover.set_title('Rover left camera')
    depth = np.ma.masked_invalid(inputs['left_depth'][sample].numpy())
    positive = np.ma.masked_less_equal(depth, 0)
    use_log = mode == 'lusnar' and positive.count() and positive.max() > 100 * positive.min()
    depth_map = depth_ax.imshow(positive if use_log else depth, cmap='viridis', norm=LogNorm() if use_log else None)
    depth_ax.set_title('Depth map')
    figure.colorbar(depth_map, ax=depth_ax, fraction=.045, label='m (log scale)' if use_log else 'm')
    image = inputs['sat_image'][sample].permute(1, 2, 0).numpy()
    height, width = image.shape[:2]
    satellite.imshow(image)
    satellite.set_title('Top-down view')
    satellite.set(xlim=(-.5, width - .5), ylim=(height - .5, -.5))
    colors = ('#5ec8ff', '#ffe064', '#ff6c60')
    labels = ('Starting point', 'Ground-truth position', 'Predicted position')
    markers = ('s', '+', 'x')
    for (x, y), color, label, marker in zip(coords, colors, labels, markers, strict=True):
        on_map = np.isfinite([x, y]).all() and -.5 <= x < width - .5 and -.5 <= y < height - .5
        satellite.scatter([x] if on_map else [], [y] if on_map else [], s=85, color=color,
                          marker=marker, linewidths=2, label=label if on_map else f'{label} (out of view)')
    satellite.legend(loc='upper center', bbox_to_anchor=(.5, -.02), ncols=1, facecolor='#242936',
                     labelcolor='white', fontsize=8)
    for axes in (rover, depth_ax, satellite):
        axes.set_axis_off()
    save_figure(figure, output, name)
