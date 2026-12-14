from contextlib import contextmanager
import csv
import json
import os
from pathlib import Path
import platform
import shutil
from threading import Event, Thread
from time import perf_counter, process_time

import torch

from resources import process_memory, gpu_telemetry


FIELDS = (
    'time_s', 'phase', 'epoch', 'batch', 'cpu_system_pct', 'cpu_process_cores',
    'cpu_temperature_c', 'cpu_package_w', 'ram_available_bytes', 'swap_used_bytes',
    'ram_process_bytes', 'ram_process_peak_bytes', 'disk_free_bytes',
    'reads_process_bytes', 'writes_process_bytes', 'gpu_pct', 'gpu_temperature_c',
    'gpu_card_w', 'vram_card_mio', 'vram_torch_allocated_bytes', 'vram_torch_reserved_bytes',
)


def read_integer(path):
    try:
        return int(path.read_text())
    except (OSError, ValueError):
        return None


def read_counters(path):
    return {key: int(value.split()[0]) for key, value in
            (line.split(':', 1) for line in Path(path).read_text().splitlines())}


def cpu_sensor():
    for label in Path('/sys/class/hwmon').glob('hwmon*/temp*_label'):
        try:
            if label.read_text().strip() in ('Package id 0', 'Tctl', 'Tdie'):
                return label.with_name(label.name.replace('_label', '_input'))
        except OSError:
            continue
    return None


class ResourceMonitor:
    def __init__(self, output, interval, device, gpu):
        self.output = output
        self.interval = interval
        self.device = device
        self.gpu = gpu
        self.marker = ('preparation', 0, 0)
        self.pauses = Event()
        self.error = None
        self.peak = self.batch_peak = self.reserved_peak = 0
        self.previous_cpu = None
        self.previous_energy = None
        self.cpu_sensor = cpu_sensor() if interval else None
        self.rapl = Path('/sys/class/powercap/intel-rapl:0')
        self.rapl_max = read_integer(self.rapl / 'max_energy_range_uj') if interval else None

    def __enter__(self):
        if not self.interval:
            return self
        self.start = perf_counter()
        props = torch.cuda.get_device_properties(self.device)
        mem = read_counters('/proc/meminfo')
        cpu = next((row.split(':', 1)[1].strip() for row in Path('/proc/cpuinfo').read_text().splitlines()
                    if row.startswith('model name')), platform.processor())
        hardware = {'system': platform.platform(), 'torch': str(torch.__version__), 'cuda': torch.version.cuda,
                    'cpu': cpu, 'cpu_logical': os.cpu_count(), 'ram_bytes': mem['MemTotal'] * 1024,
                    'gpu': props.name, 'vram_total_bytes': props.total_memory,
                    'cpu_temperature_sensor': str(self.cpu_sensor) if self.cpu_sensor else None,
                    'cpu_package_w_available': read_integer(self.rapl / 'energy_uj') is not None,
                    'wall_socket_power': 'Not measured. Requires an external wattmeter.'}
        (self.output / 'hardware.json').write_text(json.dumps(hardware, ensure_ascii=False, indent=2) + '\n')
        self.phase_file = (self.output / 'phases.csv').open('w', newline='', encoding='utf-8')
        self.phases = csv.writer(self.phase_file)
        self.phases.writerow(['phase', 'epoch', 'start_s', 'end_s', 'duration_s', 'batch_peak_allocation',
                              'vram_torch_peak_allocated_bytes', 'vram_torch_peak_reserved_bytes'])
        self.phase_file.flush()
        self.batch_file = (self.output / 'batch-peaks.csv').open('w', newline='', encoding='utf-8')
        self.batches = csv.writer(self.batch_file)
        self.batches.writerow(['phase', 'epoch', 'batch', 'time_s', 'vram_torch_peak_allocated_bytes',
                            'vram_torch_peak_reserved_bytes'])
        self.thread = Thread(target=self.sample_resources, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, *_):
        if self.interval:
            self.pauses.set()
            self.thread.join()
            self.phase_file.close()
            self.batch_file.close()
            if exc_type is None:
                self.check_errors()

    def check_errors(self):
        if self.error is not None:
            raise RuntimeError('The resource log stopped working.') from self.error

    def sample_resources(self):
        try:
            with (self.output / 'resources.csv').open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                while not self.pauses.is_set():
                    start = perf_counter()
                    writer.writerow(self.measurement(start))
                    stream.flush()
                    self.pauses.wait(max(0, self.interval - (perf_counter() - start)))
        except Exception as exc:
            self.error = exc

    def measurement(self, now):
        phase, epoch, batch_number = self.marker
        cpu = [int(value) for value in Path('/proc/stat').read_text().splitlines()[0].split()[1:9]]
        total_cpu, cpu_idle, process_cpu = sum(cpu), sum(cpu[3:5]), process_time()
        cpu_pct = cpu_cores = None
        if self.previous_cpu:
            last, total, idle, proc = self.previous_cpu
            if total_cpu > total:
                cpu_pct = 100 * (1 - (cpu_idle - idle) / (total_cpu - total))
            cpu_cores = (process_cpu - proc) / (now - last)
        self.previous_cpu = (now, total_cpu, cpu_idle, process_cpu)
        energy = read_integer(self.rapl / 'energy_uj')
        watts = None
        if energy is not None and self.previous_energy:
            last, prior = self.previous_energy
            delta = energy - prior
            if delta < 0 and self.rapl_max:
                delta += self.rapl_max
            if delta >= 0:
                watts = delta / (now - last) / 1e6
        if energy is not None:
            self.previous_energy = (now, energy)
        mem = read_counters('/proc/meminfo')
        io = read_counters('/proc/self/io')
        rss = process_memory()
        cpu_temperature = read_integer(self.cpu_sensor) if self.cpu_sensor else None
        gpu = gpu_telemetry(self.gpu) if self.gpu else {}
        return dict(time_s=now - self.start, phase=phase, epoch=epoch, batch=batch_number,
                    cpu_system_pct=cpu_pct, cpu_process_cores=cpu_cores,
                    cpu_temperature_c=cpu_temperature / 1000 if cpu_temperature is not None else None,
                    cpu_package_w=watts, ram_available_bytes=mem['MemAvailable'] * 1024,
                    swap_used_bytes=(mem['SwapTotal'] - mem['SwapFree']) * 1024,
                    ram_process_bytes=rss.get('VmRSS'), ram_process_peak_bytes=rss.get('VmHWM'),
                    disk_free_bytes=shutil.disk_usage(self.output).free,
                    reads_process_bytes=io.get('read_bytes'), writes_process_bytes=io.get('write_bytes'),
                    gpu_pct=gpu.get('occupancy_pct'), gpu_temperature_c=gpu.get('temperature_c'),
                    gpu_card_w=gpu.get('power_w'), vram_card_mio=gpu.get('vram_card_mio'),
                    vram_torch_allocated_bytes=torch.cuda.memory_allocated(self.device),
                    vram_torch_reserved_bytes=torch.cuda.memory_reserved(self.device))

    @contextmanager
    def phase(self, name, epoch=0):
        if not self.interval:
            yield
            return
        self.check_errors()
        self.marker = name, epoch, 0
        self.peak = self.batch_peak = self.reserved_peak = 0
        torch.cuda.synchronize(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        start = perf_counter()
        try:
            yield
        finally:
            torch.cuda.synchronize(self.device)
            self.sample_batch_peak()
            self.finish_batch()
            end = perf_counter()
            self.phases.writerow([name, epoch, start - self.start, end - self.start, end - start, self.batch_peak,
                                  self.peak, self.reserved_peak])
            self.phase_file.flush()

    def batch_number(self, index):
        if self.interval:
            self.sample_batch_peak()
            self.finish_batch()
            torch.cuda.reset_peak_memory_stats(self.device)
        self.marker = self.marker[0], self.marker[1], index

    def finish_batch(self):
        if self.marker[2]:
            self.batches.writerow([*self.marker, perf_counter() - self.start,
                                torch.cuda.max_memory_allocated(self.device),
                                torch.cuda.max_memory_reserved(self.device)])
            self.batch_file.flush()

    def sample_batch_peak(self):
        if self.interval:
            peak = torch.cuda.max_memory_allocated(self.device)
            self.reserved_peak = max(self.reserved_peak, torch.cuda.max_memory_reserved(self.device))
            if peak > self.peak:
                self.peak, self.batch_peak = peak, self.marker[2]
