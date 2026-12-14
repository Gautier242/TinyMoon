import subprocess
from time import perf_counter, sleep


class GPUPacer:
    def __init__(self, part, pause_temperature=None, gpu=None):
        self.part = part
        self.pause_temperature = pause_temperature
        self.gpu = gpu
        self.next_read = 0.0
        self.pause_seconds = 0.0

    def temperature(self):
        command = ['nvidia-smi', '--query-gpu=temperature.gpu', '--format=csv,noheader,nounits']
        if self.gpu:
            identifier = str(self.gpu)
            if not identifier.startswith('GPU-'):
                identifier = f'GPU-{identifier}'
            command.append(f'--id={identifier}')
        try:
            result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=5)
            return int(result.stdout.strip())
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise SystemExit(f'Could not read the GPU temperature. Training interrupted: {exc}') from None

    def wait(self, seconds):
        start = perf_counter()
        sleep(seconds)
        self.pause_seconds += perf_counter() - start

    def before_batch(self):
        if self.pause_temperature is not None and perf_counter() >= self.next_read:
            temperature = self.temperature()
            if temperature >= self.pause_temperature:
                resume = self.pause_temperature - 5
                print(f'GPU pause at {temperature} °C. Resuming at {resume} °C or below.', flush=True)
                while temperature > resume:
                    self.wait(15)
                    temperature = self.temperature()
                print(f'GPU resuming at {temperature} °C.', flush=True)
            self.next_read = perf_counter() + 15
        return perf_counter()

    def after_batch(self, start):
        if self.part < 1:
            duration = perf_counter() - start
            self.wait(duration * (1 / self.part - 1))
