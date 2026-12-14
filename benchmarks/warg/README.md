# TinyMoon on Raspberry Pi 5

This benchmark reproduces the two-pair inference protocol in Table 5 of the TinyMoon report. Each export includes a TorchScript model and its preprocessed LuSNAR [[3]](../../README.md#references) inputs. The benchmark does not require the full LuSNAR dataset, the WARG teacher [[1]](../../README.md#references), or DINOv3 [[2]](../../README.md#references). The models are our distilled students of WARG.

## 1. Set up the board

The original measurements used a Raspberry Pi 5 Model B Rev 1.1 (8 GB), 64-bit Debian 13.8, Python 3.13.5, and PyTorch 2.8.0+cpu. The CPU governor was `ondemand`, with configured limits of 1.5–2.4 GHz. Run the following from the repository root on 64-bit Linux.

```bash
uname -m  # aarch64 on the Raspberry Pi
python3 -m venv .venv-pi
source .venv-pi/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
```

## 2. Download and check the benchmark assets

```bash
mkdir -p assets/pi
for model in tinymoon-3M37 tinymoon-1M tinymoon-758k; do
    curl --fail --location --output "assets/pi/$model.tar.gz" \
        "https://github.com/Gautier242/TinyMoon/releases/download/paper-v1/$model.tar.gz"
done
(cd assets/pi && sha256sum -c ../../benchmarks/warg/SHA256SUMS)
```

Only extract files after all three hashes pass. The archives repackage the model and input tensors from the original Raspberry Pi releases. The exported graph and parameters are preserved, and optional TorchScript debugging records with local build paths were removed.

```bash
for model in tinymoon-3M37 tinymoon-1M tinymoon-758k; do
    tar -xzf "assets/pi/$model.tar.gz" -C assets/pi
done
```

## 3. Run the benchmark

Use a separate process for each model so peak memory is measured independently.

```bash
for model in tinymoon-3M37 tinymoon-1M tinymoon-758k; do
    python benchmarks/warg/benchmark.py --threads 4 --folder "assets/pi/$model" \
        > "assets/pi/$model/result.json"
done
```

The exports use 1,024 × 1,024 inputs, a 256 × 256 search grid and blocks of 2,048 candidates. The script runs one FP32 forward call per pair, without a warm-up. Model loading, input decoding and error computation are outside the timed calls. Divide `latencies_ms` by 1,000 to obtain seconds and `peak_ram_bytes` by 1,073,741,824 to obtain GiB. Peak RAM is the Linux resident-memory high-water mark for the whole process. Timings may vary with CPU frequency, temperature and background activity.

## Recorded results

| Measurement | [3.37M](recorded/tinymoon-3m37.json) | [1M](recorded/tinymoon-1m.json) | [758K](recorded/tinymoon-758k-20261203T022100Z.json) |
| --- | ---: | ---: | ---: |
| First pair (s) | 41.9 | 34.7 | 34.2 |
| Second pair (s) | 35.3 | 31.2 | 30.1 |
| Peak process RSS (GiB) | 1.59 | 1.13 | 1.43 |

All six positions matched the saved laptop predictions. Only the 758K archive contains ground-truth positions. Its first two entries are Moon_8 pair indices 0 and 149, with errors of 0.364 m and 0.133 m. The [758K repeat](recorded/tinymoon-758k-20261203T032241Z.json) returned the same positions in 33.5 s and 30.3 s, with peak RSS of 1.40 GiB. These runs check deployment and numerical agreement on two examples. See the report's full Moon_8 evaluation for localization accuracy.

The inputs are derived from [LuSNAR](https://github.com/zqyu9/LuSNAR-dataset), released under the MIT license by the dataset authors. For use and attribution, see the [LuSNAR paper](https://doi.org/10.1109/TGRS.2026.3720373).
