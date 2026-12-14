"""Resource measurements used by teacher training."""

from pathlib import Path
import subprocess


def process_memory():
    values = {}
    for line in Path('/proc/self/status').read_text().splitlines():
        key, _, value = line.partition(':')
        if key in ('VmRSS', 'VmHWM'):
            values[key] = int(value.split()[0]) * 1024
    return values


def gpu_telemetry(gpu):
    identifier = str(gpu)
    if not identifier.startswith('GPU-'):
        identifier = f'GPU-{identifier}'
    command = ['nvidia-smi', f'--id={identifier}',
               '--query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw',
               '--format=csv,noheader,nounits']
    try:
        reply = subprocess.run(command, check=True, capture_output=True, text=True, timeout=4)
    except (OSError, subprocess.SubprocessError):
        return {}
    fields = ('vram_card_mio', 'occupancy_pct', 'temperature_c', 'power_w')
    return {field: float(value) for field, value in zip(fields, reply.stdout.strip().split(','))
            if value.strip().replace('.', '', 1).isdigit()}


def model_size(model):
    groups = {}
    for name, module in [('dinov3', model.dino), ('model_full', model)]:
        groups[name] = {
            'parameters': sum(param.numel() for param in module.parameters()),
            'parameters_bytes': sum(param.numel() * param.element_size() for param in module.parameters()),
            'buffers_bytes': sum(buf.numel() * buf.element_size() for buf in module.buffers()),
        }
    groups['warg_single'] = {key: groups['model_full'][key] - groups['dinov3'][key]
                           for key in groups['model_full']}
    return groups
