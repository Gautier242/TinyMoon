"""Time two TinyMoon TorchScript forwards on preprocessed LuSNAR inputs."""

import argparse
import json
from pathlib import Path
from platform import machine
from time import perf_counter


def benchmark(folder, threads):
    import torch

    torch.set_num_threads(threads)
    device_tree = Path("/proc/device-tree/model")
    board = device_tree.read_text().rstrip("\x00\n") if device_tree.is_file() else machine()
    model = torch.jit.load(str(folder / "tinymoon.pt"), map_location="cpu").eval()
    pairs = torch.load(folder / "paires.pt", map_location="cpu", weights_only=True)
    if len(pairs) < 2:
        raise ValueError("The benchmark requires at least two input pairs.")

    latencies_ms = []
    laptop_differences_m = []
    ground_truth_errors_m = []
    with torch.inference_mode():
        for pair in pairs[:2]:
            # The 758K archive saves images as uint8 and depth as float16.
            # The other archives already store these inputs in float32.
            inputs = pair["entree"].copy()
            for key in ("left_image", "sat_image"):
                if key in inputs and inputs[key].dtype == torch.uint8:
                    inputs[key] = inputs[key].float() / 255
            if "left_depth" in inputs:
                inputs["left_depth"] = inputs["left_depth"].float()

            start = perf_counter()
            pose = model(inputs)
            latencies_ms.append((perf_counter() - start) * 1000)

            laptop_differences_m.append(float((pose - pair["pose_attendue"]).norm()))
            if "pose_verite" in pair:
                ground_truth_errors_m.append(float((pose - pair["pose_verite"]).norm()))

    peak_rss_kib = next(
        int(line.split()[1])
        for line in Path("/proc/self/status").read_text().splitlines()
        if line.startswith("VmHWM:")
    )
    result = {
        "machine": board,
        "cpu_architecture": machine(),
        "pytorch": str(torch.__version__),
        "threads": threads,
        "pairs": len(latencies_ms),
        "latencies_ms": latencies_ms,
        "peak_ram_bytes": peak_rss_kib * 1024,
        "max_pose_difference_m": max(laptop_differences_m),
    }
    if ground_truth_errors_m:
        result["error_vs_ground_truth_m"] = ground_truth_errors_m
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True, help="Extracted model directory")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be at least 1")
    try:
        result = benchmark(args.folder, args.threads)
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
