"""Train and evaluate the WARG students from the TinyMoon report."""

import argparse
from contextlib import redirect_stdout
from dataclasses import replace
import json
from pathlib import Path
import random
import statistics
import sys
from time import perf_counter

import torch
from omegaconf import OmegaConf

import distill_students as students
from building_blocks import load_teacher
from training_utils import make_loader, load_pairs, move_to_device
import tinynas_search_space as space
import tinynas_supernet as tinynas


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = Path(__file__).with_name("configs")
ARCHITECTURES = {"3.37M": "mcu-warg-m", "1M": "mcu-warg-1m", "758K": "mcu-warg-758k", "973K": "tinynas"}
ENCODER_WIDTHS = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)
DECODER_WIDTHS = (0.375, 0.50, 0.625, 0.75, 0.875, 1.0)


def model_and_config(project, model, checkpoint, device, grid, resolution=1024):
    sys.path.insert(0, str(project / "warg"))
    config = OmegaConf.load(project / "warg/configs/warg_configs/warg_config.yaml")
    if model == "teacher":
        return load_teacher(project, config, checkpoint, grid, device), config
    if model == "973K":
        architecture = tinynas.network_from_dict(json.loads((CONFIGS / "973k.json").read_text())["network"])
        architecture = replace(architecture, resolution=resolution)
        elastic = tinynas.ElasticEncoder(tinynas.largest_network(0.4, resolution, 0.625))
        encoder = tinynas.extract_subnet(elastic, architecture)
        network = tinynas.build_student(encoder, 32, grid, device, config, 0.4, 0.625)
    else:
        architecture = students.ARCHITECTURES[ARCHITECTURES[model]]
        network = students.build_student_warg(None, architecture, 32, grid, device, config=config)
    network.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    return network.eval(), config


def train(args):
    options = [
        "--mode", "full", "--output", str(args.output), "--project", str(args.project.resolve()),
        "--candidates", ARCHITECTURES[args.model], "--image-sizes", "1024", "--patches", "0",
        "--objectives", "maps", "--prefix-budget-mib", "64",
        "--train-grid", "32", "--eval-grid", "256", "--batch-size", "8", "--micro-batch", "1",
        "--augmentation", "--seed", "42",
        "--map-weight", "4", "--workers", str(args.workers),
    ]
    if args.stage == "distill":
        options += ["--warmup", "500", "--lr", "0.0001"]
    else:
        options += ["--warmup", "100", "--lr", "0.00003", "--initial-weights", str(args.initial_weights.resolve()),
                    "--freeze-bn", "--lighting"]
        if args.stage == "occlusion":
            options.append("--occlusion")
    if args.model == "3.37M":
        options += ["--teacher-checkpoint", str(args.teacher), "--epochs", str(args.epochs or 10)]
    else:
        epochs = 3 if args.model == "1M" else 5 if args.stage == "distill" else 4
        options += [
            "--compact-teacher", str(args.teacher), "--epochs", str(args.epochs or epochs),
            "--score-weight", "1", "--temperature", "2",
        ]
        if args.model == "1M":
            options.append("--stop-below-1m")
    students.main(options)


def dataset(split, config, resolution, pairs):
    from utils.dataset import LocDataset

    selected = split if pairs is None else split[:pairs]
    return LocDataset(
        selected, resolution, 1024, aug=False,
        max_init_offset=config.data.max_test_init_offset,
        max_aug_offset=config.data.max_aug_offset, max_aug_rotate=config.data.max_aug_rotate, seed=42,
    )


def profile(model, batches, device, pairs):
    times = []
    for _, batch in batches:
        input_data, _ = move_to_device(batch, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter()
        with torch.inference_mode():
            model(input_data)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append((perf_counter() - start) * 1000)
        if len(times) == pairs:
            break
    return times


def evaluate(args):
    project = args.project.resolve()
    device = torch.device(args.device)
    with redirect_stdout(sys.stderr):
        network, config = model_and_config(project, args.model, args.checkpoint, device, args.grid, args.resolution)
        all_pairs, _ = load_pairs(project, False, 42, {})
    results = {"model": args.model, "device": str(device), "rover_resolution_px": args.resolution,
               "map_resolution_px": 1024, "scenes": {}}
    with torch.inference_mode():
        for scene in args.scenes:
            split = all_pairs["val" if scene == "Moon_7" else "test"]
            data = dataset(split, config, args.resolution, args.pairs)
            batches = make_loader(data, 1, args.workers)
            metrics = students.evaluate_model(network, batches, device, scene, args.grid)
            results["scenes"][scene] = {
                "pairs": metrics["pairs"], "grid_width": metrics["grid_size"],
                "median_m": metrics["median_m"], "mean_m": metrics["mean_m"], "p95_m": metrics["p95_m"],
                "at_most_1m": metrics["at_most_1m"], "below_3m": metrics["below_3m"],
            }
            if args.profile_pairs:
                times = profile(network, batches, device, args.profile_pairs)
                results["scenes"][scene]["forward_ms"] = {"pairs": len(times), "median": statistics.median(times)}
    print(json.dumps(results, indent=2))


def sweep(args):
    budget = space.budget_from_1m_student()
    rows = []
    for decoder in DECODER_WIDTHS:
        for encoder in ENCODER_WIDTHS:
            rng = random.Random(f"20261209-{encoder}-{decoder}-1024")
            costs = [space.compute_cost(space.sample_network(encoder, 1024, rng, decoder)) for _ in range(1000)]
            valid = [cost["macs"] for cost in costs if cost["parameters"] <= budget["parameters"]
                     and cost["sram_bytes"] <= budget["sram_bytes"]]
            row = {"encoder_width": encoder, "decoder_width": decoder, "samples": len(costs),
                   "feasible": len(valid), "mean_gmac": sum(valid) / (len(valid) * 1e9) if valid else None}
            rows.append(row)
    winner = max((row for row in rows if row["feasible"]), key=lambda row: row["mean_gmac"])
    print(json.dumps({"parameter_limit": budget["parameters"], "activation_limit_bytes": budget["sram_bytes"],
                      "winner": winner, "rows": rows}, indent=2))


def search(args):
    phases = (18, 12, 15, 15) if args.schedule == "long" else (2, 1, 1, 1)
    options = tinynas.options([
        "--output", str(args.output), "--teacher", str(args.teacher), "--project", str(args.project.resolve()),
        "--held-out-scene", "6", "--encoder-width", "0.4", "--decoder-width", "0.625", "--workers", str(args.workers),
        "--phase-epochs", *map(str, phases), "--finetune-epochs", "20" if args.schedule == "long" else "5",
        "--device", args.device,
    ])
    torch.set_num_threads(2)
    with tinynas.output_lock(options.output):
        tinynas.run_experiment(options)


def fine_tune(args):
    import finetune_tinynas

    options = finetune_tinynas.options([
        "--source-run", str(args.run), "--output", str(args.output), "--teacher", str(args.teacher),
        "--project", str(args.project.resolve()), "--supernet-checkpoint", str(args.supernet_checkpoint),
        "--architecture", str(args.architecture), "--patience", "8", "--min-epochs", "8",
        "--workers", str(args.workers), "--device", args.device,
    ])
    torch.set_num_threads(2)
    with tinynas.output_lock(options.output):
        finetune_tinynas.run_search(options)


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train", help="Distill the 3.37M, 1M or 758K student on LuSNAR.")
    fit.add_argument("--model", choices=("3.37M", "1M", "758K"), required=True)
    fit.add_argument("--teacher", type=Path, required=True, help="WARG teacher for 3.37M, 3.37M checkpoint for 1M and 758K.")
    fit.add_argument("--stage", choices=("distill", "lighting", "occlusion"), default="distill",
                     help="The 758K student is trained in these three stages.")
    fit.add_argument("--initial-weights", type=Path, help="Student from the previous stage.")
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--epochs", type=int)
    fit.add_argument("--workers", type=int, default=4)
    fit.add_argument("--project", type=Path, default=ROOT, help="Checkout containing warg/ and dinov3/.")
    fit.set_defaults(action=train)
    test = commands.add_parser("evaluate", help="Evaluate a report checkpoint with the LuSNAR paper split.")
    test.add_argument("--model", choices=("teacher", *ARCHITECTURES), required=True)
    test.add_argument("--checkpoint", type=Path, required=True)
    test.add_argument("--scenes", choices=("Moon_7", "Moon_8"), nargs="+", default=("Moon_7", "Moon_8"))
    test.add_argument("--project", type=Path, default=ROOT, help="Checkout with LuSNAR under warg/data/LuSNAR/raw_data/.")
    test.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    test.add_argument("--workers", type=int, default=0)
    test.add_argument("--threads", type=int, default=4)
    test.add_argument("--grid", type=int, default=256)
    test.add_argument("--resolution", type=int, choices=(1024, 768, 512, 384, 256), default=1024,
                      help="Rover image size. The orbital tile stays at 1024 pixels.")
    test.add_argument("--pairs", type=int, help="Use only this many pairs per split for a quick check.")
    test.add_argument("--profile-pairs", type=int, default=0,
                      help="Also time the forward pass on up to this many pairs per scene.")
    test.set_defaults(action=evaluate)
    sizing = commands.add_parser("sweep", help="Run the deterministic 48,000-model TinyNAS width sweep.")
    sizing.set_defaults(action=sweep)
    op_search = commands.add_parser("search", help="Train the TinyNAS supernet and search its architectures.")
    op_search.add_argument("--schedule", choices=("short", "long"), required=True)
    op_search.set_defaults(action=search)
    op_fine_tune = commands.add_parser("fine-tune", help="Fine-tune an extracted TinyNAS architecture.")
    op_fine_tune.add_argument("--run", type=Path, default=CONFIGS, help="Folder containing the long-run protocol.")
    op_fine_tune.add_argument("--supernet-checkpoint", type=Path, required=True)
    op_fine_tune.add_argument("--architecture", type=Path, default=CONFIGS / "973k.json")
    op_fine_tune.set_defaults(action=fine_tune)
    for cmd in (op_search, op_fine_tune):
        cmd.add_argument("--teacher", type=Path, required=True, help="Path to the 3.37M student checkpoint.")
        cmd.add_argument("--output", type=Path, required=True)
        cmd.add_argument("--workers", type=int, default=4)
        cmd.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        cmd.add_argument("--project", type=Path, default=ROOT, help="Checkout containing warg/ and dinov3/.")
    return root


def main():
    root = parser()
    args = root.parse_args()
    if args.command == "train":
        if args.stage != "distill" and args.model != "758K":
            root.error("Only the 758K student has lighting and occlusion stages.")
        if (args.stage == "distill") != (args.initial_weights is None):
            root.error("--initial-weights is required for the lighting and occlusion stages only.")
    if args.command == "evaluate":
        if ((args.pairs is not None and args.pairs < 1) or args.grid < 2 or args.threads < 1
                or args.workers < 0 or args.profile_pairs < 0):
            root.error("Provide positive pair and thread counts, a grid of at least 2, and nonnegative workers.")
        torch.set_num_threads(args.threads)
    args.action(args)


if __name__ == "__main__":
    main()
