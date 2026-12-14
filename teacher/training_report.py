import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt

from plots import save_figure


GIB = 1024**3


def read_rows(path):
    if not path.is_file():
        return []
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def plot_series(axis, rows, x, y, name, factor=1, **style):
    values = [(float(row[x]), float(row[y]) * factor) for row in rows if row.get(x) and row.get(y)]
    if values:
        axis.plot(*zip(*values), label=name, **style)


def finish_axes(axes, x):
    for axis in axes:
        axis.grid(alpha=.18)
        axis.spines[['top', 'right']].set_visible(False)
        handles, labels = axis.get_legend_handles_labels()
        if handles:
            axis.legend(handles, labels, fontsize=9)
    axes[-1].set_xlabel(x)


def performance(output):
    training = read_rows(output / 'training.csv')
    validation = read_rows(output / 'validation.csv')
    tests = read_rows(output / 'test.csv')
    if not (training or validation):
        return
    losses = defaultdict(list)
    for row in training:
        losses[int(row['epoch'])].append(float(row['loss']))
    figure, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, constrained_layout=True)
    axes[0].plot(list(losses), [mean(values) for values in losses.values()], 'o-', label='Mean loss per epoch')
    axes[0].set_ylabel('Unitless loss')
    plot_series(axes[1], validation, 'epoch', 'mean_m', 'Validation · mean', marker='o', color='#047770')
    plot_series(axes[1], validation, 'epoch', 'median_m', 'Validation · median', marker='.', color='#3457aa')
    plot_series(axes[1], validation, 'epoch', 'p95_m', 'Validation · p95', linestyle=':', color='#047770')
    plot_series(axes[1], validation, 'epoch', 'initial_m', 'Starting point · mean', linestyle='--', color='#777777')
    plot_series(axes[1], [row for row in tests if row['type'] == 'test_periodic'], 'epoch', 'mean_m',
          'Intermediate test · mean', marker='D', linestyle='none', color='#b34e28')
    plot_series(axes[1], [row for row in tests if row['type'] == 'test_final'], 'epoch', 'mean_m',
          'Final test · mean', marker='s', linestyle='none', color='#853d91')
    plot_series(axes[1], tests, 'epoch', 'p95_m', 'Test · p95', marker='x', linestyle='none', color='#b34e28')
    axes[1].set_ylabel('Error (m)')
    plot_series(axes[2], validation, 'epoch', 'within_1m_pct', 'Validation', marker='o', color='#047770')
    plot_series(axes[2], tests, 'epoch', 'within_1m_pct', 'Test', marker='D', linestyle='none', color='#b34e28')
    axes[2].set_ylabel('Predictions within 1 m (%)')
    axes[2].set_ylim(0, 100)
    axes[2].xaxis.get_major_locator().set_params(integer=True)
    finish_axes(axes, 'Run epoch')
    figure.suptitle('WARG · training, validation and tests', fontsize=15)
    save_figure(figure, output, 'performance-tracking')


def plot_resources(output):
    samples = read_rows(output / 'resources.csv')
    phases = read_rows(output / 'phases.csv')
    if not samples:
        return
    for row in samples:
        row['time_min'] = str(float(row['time_s']) / 60)
    figure, axes = plt.subplots(6, 1, figsize=(11, 13), sharex=True, constrained_layout=True)
    series = (
        (('vram_card_mio', 'Whole card', 1 / 1024), ('vram_torch_reserved_bytes', 'PyTorch reserved', 1 / GIB),
         ('vram_torch_allocated_bytes', 'PyTorch allocated', 1 / GIB)),
        (('ram_available_bytes', 'Available RAM', 1 / GIB), ('ram_process_bytes', 'Process RAM', 1 / GIB),
         ('swap_used_bytes', 'Swap used', 1 / GIB)),
        (('gpu_pct', 'Total GPU', 1), ('cpu_system_pct', 'System CPU', 1)),
        (('gpu_temperature_c', 'GPU', 1), ('cpu_temperature_c', 'CPU package', 1)),
        (('gpu_card_w', 'GPU card', 1), ('cpu_package_w', 'CPU package if accessible', 1)),
        (('reads_process_bytes', 'Reads', 1 / GIB), ('writes_process_bytes', 'Writes', 1 / GIB)),
    )
    for axis, rows, label in zip(axes, series, ('VRAM (GiB)', 'Memory (GiB)', 'Utilization (%)',
                                                'Temperature (°C)', 'Power (W)', 'Cumulative disk (GiB)'), strict=True):
        for key, name, factor in rows:
            plot_series(axis, samples, 'time_min', key, name, factor)
        axis.set_ylabel(label)
        for phase in phases:
            if phase['phase'] in ('test_periodic', 'test_final'):
                axis.axvspan(float(phase['start_s']) / 60, float(phase['end_s']) / 60, color='#b34e28', alpha=.13)
    finish_axes(axes, 'Elapsed time (min) · orange bands: test computation')
    figure.suptitle('WARG · sampled resources', fontsize=15)
    save_figure(figure, output, 'resources-tracking')

    if phases:
        figure, axis = plt.subplots(figsize=(10, 4.4), constrained_layout=True)
        for name in ('training', 'validation', 'test_periodic', 'test_final'):
            plot_series(axis, [row for row in phases if row['phase'] == name], 'epoch',
                  'vram_torch_peak_allocated_bytes', name.replace('_', ' '), 1 / GIB, marker='o')
        axis.set(ylabel='Peak allocated PyTorch VRAM (GiB)', title='Allocation peaks per phase and epoch')
        axis.xaxis.get_major_locator().set_params(integer=True)
        finish_axes([axis], 'Epoch')
        save_figure(figure, output, 'vram-peaks')

    keys = ('cpu_system_pct', 'cpu_process_cores', 'cpu_temperature_c', 'cpu_package_w',
            'ram_process_peak_bytes', 'swap_used_bytes', 'gpu_pct', 'gpu_temperature_c', 'gpu_card_w', 'vram_card_mio')
    summary = {}
    for key in keys:
        available = [row for row in samples if row.get(key)]
        if available:
            peak = max(available, key=lambda item: float(item[key]))
            summary[key] = {'max': float(peak[key]), 'median': median(float(row[key]) for row in available),
                            **{field: peak[field] for field in ('phase', 'epoch', 'batch', 'time_s')}}
    if phases:
        summary['peak_exact_allocated'] = max(phases, key=lambda row: int(row['vram_torch_peak_allocated_bytes']))
        groups = defaultdict(list)
        for row in phases:
            groups[row['phase']].append(int(row['vram_torch_peak_allocated_bytes']))
        summary['peaks_allocated_per_phase'] = {
            name: {'occurrences': len(values), 'median_bytes': median(values), 'maximum_bytes': max(values),
                  'samples_above_90_pct_of_peak': sum(value >= .90 * max(values) for value in values)}
            for name, values in groups.items()
        }
    batches = read_rows(output / 'batch-peaks.csv')
    if batches:
        groups = defaultdict(list)
        for row in batches:
            groups[row['phase']].append(int(row['vram_torch_peak_allocated_bytes']))
        summary['peaks_allocated_per_batch'] = {
            phase: {'batches': len(values), 'median_bytes': median(values), 'maximum_bytes': max(values),
                    'batches_above_90_pct_of_peak': sum(value >= .90 * max(values) for value in values)}
            for phase, values in groups.items()
        }
        figure, axes = plt.subplots(2, 1, figsize=(11, 7), constrained_layout=True)
        for phase, values in groups.items():
            rows = [row for row in batches if row['phase'] == phase]
            plot_series(axes[0], rows, 'time_s', 'vram_torch_peak_allocated_bytes', phase, 1 / GIB, alpha=.65)
            axes[1].hist([value / GIB for value in values], bins=35, histtype='step', label=phase)
        axes[0].set(xlabel='Elapsed time (s)', ylabel='Peak per batch (GiB)')
        axes[1].set_ylabel('Number of batches')
        finish_axes(axes, 'Peak per batch (GiB)')
        save_figure(figure, output, 'vram-peak-frequency')
    for key in ('gpu_card_w', 'cpu_package_w'):
        if key in summary:
            summary[key]['energy_sampled_wh'] = sum(
                (float(stop['time_s']) - float(start['time_s'])) * (float(start[key]) + float(stop[key])) / 7200
                for start, stop in zip(samples, samples[1:]) if start.get(key) and stop.get(key)
            )
    (output / 'resources-summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')


def plot_localization_history(output):
    examples = defaultdict(list)
    for directory in sorted(output.glob('epoch-*')):
        epoch = int(directory.name.rsplit('-', 1)[-1])
        for row in read_rows(directory / 'positions.csv'):
            identifier = (row['example'], row['rover_image'], row['satellite_image'])
            examples[identifier].append((epoch, float(row['error_m'])))
    if not examples:
        return
    figure, axis = plt.subplots(figsize=(9, 4), constrained_layout=True)
    for (number, _, _), measurements in examples.items():
        axis.plot(*zip(*measurements), marker='o', label=f'Example {number}')
    axis.set(ylabel='Position error (m)', title='Evolution of the same validation examples')
    axis.xaxis.get_major_locator().set_params(integer=True)
    finish_axes([axis], 'Epoch')
    save_figure(figure, output, 'evolution-localizations')


def generate_report(output):
    performance(output)
    plot_resources(output)
    plot_localization_history(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate the charts from the WARG logs.')
    parser.add_argument('output', type=Path)
    generate_report(parser.parse_args().output)
