# WARG students

Our students are smaller versions of WARG, the model of Chen et al. [[1]](../README.md#references). They use MobileNetV2 blocks [[5]](../README.md#references), and the 973K student comes from a TinyNAS search [[8]](../README.md#references). Numbers in brackets refer to the [reference list](../README.md#references) of the main README.

Run these commands from the repository root after installing the [WARG environment](../README.md#warg-setup) and importing all nine LuSNAR [[3]](../README.md#references) scenes. The compact models run without DINOv3 [[2]](../README.md#references) at evaluation time. Retraining the 3.37M model still requires the approved DINOv3 ViT-L/16 weights.

## Evaluate the report checkpoints

Download the six WARG state dictionaries from the [paper release](https://github.com/Gautier242/TinyMoon/releases/tag/paper-v1). Place them under `checkpoints/` and verify them against the [checkpoint manifest](checkpoints.sha256). We trained all of them ourselves, including `warg-teacher.pth`. The original weights of the WARG authors are not included, see [the credits](../README.md#credit-to-the-warg-authors).

```bash
gh release download paper-v1 --repo Gautier242/TinyMoon --pattern 'warg-*.pth' --dir checkpoints
(cd checkpoints && sha256sum --check ../students/checkpoints.sha256)
```

```bash
python students/run.py evaluate --model 973K --checkpoint checkpoints/warg-973k.pth
python students/run.py evaluate --model teacher --checkpoint checkpoints/warg-teacher.pth
python students/run.py evaluate --model 3.37M --checkpoint checkpoints/warg-3m37.pth
python students/run.py evaluate --model 1M --checkpoint checkpoints/warg-1m.pth
python students/run.py evaluate --model 758K --checkpoint checkpoints/warg-758k.pth
```

Each command writes JSON to standard output. The full evaluation uses 1,625 Moon_7 and 1,346 Moon_8 pairs, 1024 × 1024 inputs, known depth and camera orientation, a ±50 m translation prior, and 256 candidates per axis (65,536 per pair). The Moon_8 split excludes four pairs used in the initial inference check. The loader reads the original LuSNAR split before selecting a subset for `--pairs`. Use `--pairs 1 --scenes Moon_7 --device cpu` for a shorter inference check after the full dataset import. Use `--profile-pairs 30` to also time device forwards after the accuracy pass. The CPU smoke run and device timing depend on the selected hardware.

| Model | Checkpoint epoch | Moon_7 median / mean / P95 (m) | Moon_7 ≤1 m / <3 m | Moon_8 median / mean / P95 (m) | Moon_8 ≤1 m / <3 m |
| --- | ---: | --- | --- | --- | --- |
| WARG [[1]](../README.md#references), retrained by us | 7 | 0.19 / 0.34 / 0.40 | 99.8% / 99.8% | 0.28 / 0.74 / 0.75 | 97.3% / 99.1% |
| MobileNetV2 [[5]](../README.md#references) 3.37M | 5 | 0.25 / 0.50 / 0.66 | 99.4% / 99.6% | 0.37 / 1.57 / 0.97 | 95.3% / 97.7% |
| MobileNetV2 [[5]](../README.md#references) 1M | 2 | 0.23 / 0.63 / 0.57 | 98.8% / 99.3% | 0.31 / 1.15 / 0.85 | 96.2% / 98.4% |
| TinyNAS [[8]](../README.md#references) 973K | 4 | 0.21 / 0.26 / 0.52 | 99.9% / 99.9% | 0.24 / 0.83 / 0.61 | 97.8% / 98.7% |
| MobileNetV2 [[5]](../README.md#references) 758K | 4 | 0.23 / 0.59 / 0.59 | 99.0% / 99.5% | 0.27 / 1.92 / 1.12 | 93.8% / 97.1% |

The 758K student is the one used in our Raspberry Pi tests. It needs 43.0 GMAC per pair. Its epoch number in the table refers to the last of its [three training stages](#retrain-the-758k-student).

## Retrain the 3.37M and 1M students

Train the [WARG teacher](../README.md#3-prepare-lusnar-and-retrain-the-teacher) first. The 3.37M student starts with the teacher’s DPT [[4]](../README.md#references) and prediction heads and imitates its four intermediate feature maps, as in FitNets [[6]](../README.md#references). The 1M student narrows DPT to 40 channels and adds score-distribution distillation [[7]](../README.md#references) with temperature 2. Both use an AdamW [[13]](../README.md#references) learning rate of 0.0001, 500 warm-up steps, a batch of 8 split into micro-batches of 1, seed 42, and a 256 × 256 evaluation grid. Run on CUDA.

```bash
python students/run.py train --model 3.37M \
  --teacher runs/warg-teacher/best-warg.pth --output runs/student-3m37 --workers 3

python students/run.py train --model 1M \
  --teacher runs/student-3m37/mcu-warg-m-1024-distilled/best-student.pth \
  --output runs/student-1m
```

Each run archives its weights under the model folder’s `weights/`, alongside `resume.pth` for the optimizer and scheduler, and writes per-epoch Moon_7 and Moon_8 metrics. Re-run the same command against the same output directory to resume. Training selects on Moon_7. The 1M training recipe allows up to three epochs and can stop when Moon_7 median, mean and P95 all fall below 1 m. The 3.37M code was cleaned up after our original run, so small numerical differences are possible.

## Retrain the 758K student

The 758K student also learns from the 3.37M student. We first distill it for five epochs with the 1M loss. We then fine-tune it twice for four epochs, with a learning rate of 0.00003 and 100 warm-up steps. Before each fine-tuning stage, we compute the batch normalization statistics on 256 training pairs and keep them fixed. The `lighting` stage randomly changes the brightness of the rover image. The `occlusion` stage also hides 10 to 35% of it behind a black rectangle, similar to Cutout [[12]](../README.md#references), for half of the images. The teacher always sees the original image.

```bash
python students/run.py train --model 758K \
  --teacher checkpoints/warg-3m37.pth --output runs/student-758k-distill

python students/run.py train --model 758K --stage lighting \
  --initial-weights runs/student-758k-distill/mcu-warg-758k-1024-distilled/best-student.pth \
  --teacher checkpoints/warg-3m37.pth --output runs/student-758k-lighting

python students/run.py train --model 758K --stage occlusion \
  --initial-weights runs/student-758k-lighting/mcu-warg-758k-1024-distilled/best-student.pth \
  --teacher checkpoints/warg-3m37.pth --output runs/student-758k-occlusion
```

## Repeat the TinyNAS search and fine-tuning

We follow the two steps of TinyNAS from MCUNet [[8]](../README.md#references): choose the search space, then search inside it. The supernet is trained progressively, as in Once-for-All [[9]](../README.md#references).

1. Run the width sweep. It samples 1,000 architectures for each of the 48 encoder/decoder width pairs. The expected winner is 0.4 / 0.625 with 39 feasible architectures and 53.106 mean GMAC per image pair.

   ```bash
   python students/run.py sweep > tinynas-width-sweep.json
   ```

2. Start the short supernet training and evolutionary search, then the long supernet run. Both hold out Moon_6 from supernet training. Evolution ranks architectures on 200 Moon_6 pairs using 16 candidates and eight generations. The two runs use different cosine schedules. The long schedule produces the epoch 11 weight file used by our final model.

   ```bash
   python students/run.py search --schedule short \
     --teacher checkpoints/warg-3m37.pth --output runs/tinynas-short

   python students/run.py search --schedule long \
     --teacher checkpoints/warg-3m37.pth --output runs/tinynas-long
   ```

3. Fine-tune the short-run winning architecture from epoch 11 of the long-run supernet. This step restores Moon_6 to the training set and recalibrates batch normalization before validation. Our published architecture has 973,118 parameters. The configuration directory contains the architecture and the recorded options for using the historical checkpoints directly.

   ```bash
   python students/run.py fine-tune --run runs/tinynas-long \
     --teacher checkpoints/warg-3m37.pth \
     --supernet-checkpoint runs/tinynas-long/supernet/weights/supernet-e11-full.pth \
     --architecture runs/tinynas-short/search/search.json \
     --output runs/tinynas-973k
   ```

   The archived report checkpoint corresponds to `finetune/weights/epoch-04.pth`. TinyNAS reports metrics separately for Moon_7 and Moon_8. Cross-scene checkpoint rankings are exploratory.

## Repeat the microcontroller estimates

Profile CPU simulation of the tiled rover branch with the 973K checkpoint. Inference by tiles follows MCUNetV2 [[10]](../README.md#references). The reported peak counts one byte per live activation and uses up to 80% of each target’s SRAM. The orbital map branch and alignment are outside this activation estimate.

```bash
python students/tile_profile.py --checkpoint checkpoints/warg-973k.pth > tile-estimates.json

for size in 1024 768 512 256; do
  python students/run.py evaluate --model 973K \
    --checkpoint checkpoints/warg-973k.pth --resolution "$size" > "accuracy-${size}.json"
done
```

These accuracy runs keep the orbital image at 1024 pixels and change the rover image resolution. The smaller settings use the same 973K weights. The table reports simulated accuracy and estimated SRAM, with no physical MCU measurements.

## References

The papers behind every method used here are listed in the [main README](../README.md#references).
