# TinyMoon: Efficient Cross-View Localization for Lunar Rovers

**Andy Li · Gautier Bardi de Fourtou · Paris Myers**<br>
MIT 6.5940 TinyML and Efficient Deep Learning, Fall 2026, Group 3

There is no GPS on the Moon. A rover can find its position by matching what its camera sees with an orbital map, but the models that do this well are too large for a rover. We start from [WARG](https://github.com/maochen-casia/warg), a model with 304.7 million parameters created by Mao Chen and co-authors, and distill it into students of 3.37M to 758K parameters.

**Our 973K student has 313 times fewer parameters than the teacher and runs about 4 times faster on a GPU, with a similar median error: 0.24 m, against 0.28 m for the teacher.**

![Size, compute, latency and errors of the teacher and the four students](docs/images/model-comparison.png)

*Errors on 1,346 Moon_8 test pairs. Lower is better in every panel.*

**Contents:** [What we did](#what-we-did) · [Results](#results) · [Credit to the WARG authors](#credit-to-the-warg-authors) · [How to use this repository](#how-to-use-this-repository) · [References](#references)

## What we did

### The task

The model receives a rover image with its depth, the camera orientation, an orbital image and an approximate position. It compares 256 × 256 candidate positions in a ±50 m window and returns the best one.

![Inputs and output of WARG](docs/images/inputs-output.png)

*Example from the Moon_8 test scene. Yellow cross: approximate position given to the model. Cyan circle: true position. Green cross: prediction, 0.30 m away.*

### Step 1: distillation

Almost all the parameters of WARG (303.2M) are in its DINOv3 image encoder. We replace this encoder with a small MobileNetV2 network and train it to reproduce the DINOv3 features at four depths, while also learning to find the correct position. This gives the 3.37M student, which then teaches the smaller ones.

![Distillation of the WARG teacher into the 3.37M student](docs/images/distillation.png)

### Step 2: architecture search

We designed the 3.37M, 1M and 758K students by hand. For the 973K student, we used a TinyNAS search: we train one large network that contains many smaller ones, then an evolutionary search picks the best one that fits our size and memory limits. The orange blocks were chosen by the search.

![Architecture of the 973K student](docs/images/student-973k.png)

### What the encoders see

The three main directions of the encoder features are shown here as colors. The students also separate the craters and their shadows from the ground. Colors cannot be compared between models, only the shapes can.

![Encoder features of the teacher and two students on two orbital images](docs/images/encoder-features.png)

## Results

| Model | Parameters | GMAC | GPU latency | Median error | Mean error | P95 error | Within 1 m | Below 3 m |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WARG teacher | 304.7M | 2,608 | 271 ms | 0.28 m | **0.74 m** | 0.75 m | 97.3% | **99.1%** |
| MobileNetV2 3.37M | 3.37M | 141.3 | 79 ms | 0.37 m | 1.57 m | 0.97 m | 95.3% | 97.7% |
| MobileNetV2 1M | 1.01M | 53.6 | **64 ms** | 0.31 m | 1.15 m | 0.85 m | 96.2% | 98.4% |
| **TinyNAS 973K** | 973K | 53.1 | 65 ms | **0.24 m** | 0.83 m | **0.61 m** | **97.8%** | 98.7% |
| MobileNetV2 758K | **758K** | **43.0** | 65 ms | 0.27 m | 1.92 m | 1.12 m | 93.8% | 97.1% |

*Moon_8, 1,346 test pairs. The teacher is the original WARG architecture, which we retrained ourselves. GMACs count convolutions and linear layers for one pair. Latency is measured on a laptop RTX 5090. The [student guide](students/) also gives the Moon_7 validation results.*

The 973K student is the best compromise. The 758K student is the smallest and keeps a low median error, but it makes more large errors, which is why its mean error is higher. We trained each model once, so small differences between models should be read with care.

Here are the five models on the same test example. Bright areas are the positions that the model finds most likely.

![Score maps of the five models on the same example](docs/images/score-maps.png)

*Moon_8 pair 1104. Yellow cross: approximate position. Cyan circle: true position. Green cross: prediction.*

On a Raspberry Pi 5, the 3.37M, 1M and 758K students take 30 to 42 seconds per pair on the CPU and give the same positions as on our laptop. See the [benchmark](benchmarks/warg/).

### Other parts of the project

This repository covers the WARG experiments. The report also includes CCVPE-Eq, which estimates the position and heading from a panorama ([code](https://github.com/liqyn/ccvpe_eq), maintained by Andy Li), and the Raspberry Pi tests ([code](https://github.com/parism328/tinymoon_pi), maintained by Paris Myers).

## Credit to the WARG authors

WARG is not our work. The method, the original code and the original checkpoint were created by Mao Chen and co-authors, in [*Globally Localizing Lunar Rover in Pixels via Graph Alignment*](https://arxiv.org/abs/2606.10602) ([code](https://github.com/maochen-casia/warg)). Our contribution is to make the model smaller. If you use WARG, please cite their paper.

**The authors' WARG weights are not in this repository or in its releases.** The authors share them on their own page: [huggingface.co/maochen-casia/warg_demo](https://huggingface.co/maochen-casia/warg_demo). Please download them from there (the command is in [step 2](#2-run-the-ten-example-warg-demo)). If that page is no longer available, please contact the authors. You can also retrain WARG with [step 3](#3-prepare-lusnar-and-retrain-the-teacher).

The `warg-teacher.pth` file in our release is a different model: we trained it ourselves from the authors' public code, and it is the teacher used in our report.

The images in this README are our own figures. They use rover and orbital images from the [LuSNAR dataset](https://github.com/zqyu9/LuSNAR-dataset), released by its authors under the MIT license.

## How to use this repository

| What you want to do | Guide |
| --- | --- |
| Try WARG on ten examples | [Setup](#warg-setup), then steps 1 and 2 |
| Retrain the WARG teacher | [Step 3](#3-prepare-lusnar-and-retrain-the-teacher) |
| Evaluate or retrain the students | [Student guide](students/) |
| Run the Raspberry Pi benchmark | [Benchmark guide](benchmarks/warg/) |
| Draw the figures again | [Figure scripts](figures/) |

### Repository layout

```text
teacher/      download LuSNAR, train the WARG teacher, run the authors' demo
students/     distillation, TinyNAS search, evaluation, tiled inference
benchmarks/   Raspberry Pi benchmark for the exported WARG students
figures/      scripts for Figures 2-4 of the report and the README images
docs/images/  images used in this README
warg/         original WARG code (git submodule)
dinov3/       original DINOv3 code (git submodule) and the weights you download
```

## WARG setup

Use Linux, Python 3.12, and a CUDA-compatible NVIDIA GPU for WARG training and the author demo. The Raspberry Pi benchmark runs on the CPU and has separate setup instructions. Run commands from the repository root.

```bash
git clone --recurse-submodules https://github.com/Gautier242/TinyMoon.git
cd TinyMoon
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.8.0 torchvision==0.23.0
python -m pip install -r requirements.txt
```

If the checkout already exists, initialize dependencies with `git submodule update --init --recursive`. The submodules pin [WARG](https://github.com/maochen-casia/warg/tree/a42a1b6585060044147ba3e42d2ec06f2b2df96c) and [DINOv3](https://github.com/facebookresearch/dinov3/tree/6876159a11b4df116f30f667f8c9888617df0751) to specific source revisions.

### 1. Request DINOv3 weights from Meta

We cannot redistribute the DINOv3 weights, so each user has to request them from Meta:

1. Fill in [Meta’s DINOv3 access form](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/) and accept the license.
2. Wait for the approval email. It contains personal download links, please do not share them.
3. In that email, find **ViT-L/16 pretrained on LVD-1689M** and download `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` with `wget` (put the URL in quotes).
4. Move the file to `dinov3/weights/`. Its SHA-256 should be `8aa4cbddda325040fc78db2c272754af6ebe8ff2c55f6ec4f1964d8890f66035`.

The compact students do not need these weights for evaluation. You only need them for the WARG teacher, the authors' demo and the distillation of the 3.37M student.

```bash
mkdir -p dinov3/weights   # put the .pth file here
python teacher/check_setup.py cuda
python teacher/check_setup.py dinov3
```

### 2. Run the ten-example WARG demo

The WARG authors share their checkpoint (epoch 6) and ten Moon_8 examples on [their Hugging Face page](https://huggingface.co/maochen-casia/warg_demo). No account is needed. The commands below download both directly from that page. The page also contains the DINOv3 weights, but please request those from Meta as explained in step 1, since they have their own license.

```bash
hf download maochen-casia/warg_demo \
  --revision 40ac08aec73f6f1842d964fa156f9a1b5b8e3b3d \
  --include 'data/LuSNAR/Moon_8/*' 'checkpoints/warg_pretrain/checkpoint.pth' \
  --local-dir data/author-demo
python teacher/run_author_demo.py \
  --author-checkpoint data/author-demo/checkpoints/warg_pretrain/checkpoint.pth \
  --output-dir runs/author-demo
```

The script verifies the checkpoint before loading its tensors and writes predictions and errors in meters to `runs/author-demo/predictions.json`.
On a machine without CUDA, append `--device cpu --limit 1` for a slower one-pair smoke run.

### 3. Prepare LuSNAR and retrain the teacher

For a two-pair smoke run, import the first pairs for one training scene and the two evaluation scenes. The full [LuSNAR acquisition](https://luoxubo.github.io/LuSNAR-dataset/#download) downloads about 52 GB of archives plus the top-down tiles. Allow additional disk space for the extracted data. The importer uses the pair lists in the pinned WARG submodule and puts the images, depths and tiles in `warg/data/LuSNAR/raw_data/`.

```bash
python teacher/download_lusnar.py --scenes 1 7 8 --pairs 2
python teacher/train_teacher.py --train-scenes 1 \
  --epochs 1 --train-pairs 2 --validation-pairs 2 --test-pairs 2 \
  --final-test --test-every 1 --output-dir runs/warg-smoke
```

For the full teacher run, import all scenes. This uses our original 10-epoch schedule, a frozen DINOv3 backbone, batch size 8 (micro-batches of 2), 1024 × 1024 inputs, 64 nodes per scale, 32 training candidates per axis, 256 evaluation candidates per axis, and 500 warm-up steps. The pinned WARG configuration supplies seed 42 and the AdamW hyperparameters. Training uses Moon_1–6 and Moon_9 (10,020 pairs). Selection uses the Moon_7 median (1,625 pairs). Moon_8 scores are descriptive.

```bash
python teacher/download_lusnar.py --scenes 1 2 3 4 5 6 7 8 9 --full
python teacher/train_teacher.py --epochs 10 --batch-size 8 \
  --workers 2 --micro-batch-size 2 --image-size 1024 --nodes-per-scale 64 \
  --train-grid 32 --evaluation-grid 256 --augmentation --warmup 500 \
  --final-test --test-every 1 --validation-selection median \
  --plot-every-steps 600 --output-dir runs/warg-teacher
```

Keep `runs/warg-teacher/best-warg.pth` for distillation. `weights/` contains the per-epoch weights and `resume.pth` stores the latest model, optimizer and learning-rate scheduler state. `validation.csv` and `test.csv` report mean, median, P95, the percentage at or below 1 m, the percentage below 3 m, and pair counts. The teacher training script can evaluate all 1,350 upstream-indexed Moon_8 pairs. The paper’s common final evaluation uses 1,346 pairs. Use the paper evaluation recipe in the student guide when comparing with Table 3.

### References

- Mao Chen et al., [*Globally Localizing Lunar Rover in Pixels via Graph Alignment*](https://arxiv.org/abs/2606.10602). See the [original code and training instructions](https://github.com/maochen-casia/warg).
- Oriane Siméoni et al., [*DINOv3*](https://arxiv.org/abs/2508.10104). The source and weights are governed by the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/LICENSE.md).
- Jiayi Liu et al., [*LuSNAR: A Lunar Segmentation, Navigation, and Reconstruction Dataset Based on Multisensor for Autonomous Exploration*](https://luoxubo.github.io/LuSNAR-dataset/).
- Qingyuan (Andy) Li, Gautier Bardi de Fourtou, and Paris Myers, *TinyMoon: Efficient Cross-View Localization for Lunar Rovers*, MIT 6.5940, Fall 2026.

## Reading the code

Start with `students/run.py`, which has one subcommand per experiment. The other files are:

- `distill_students.py`: the two MobileNetV2 students, the distillation losses and the training loop
- `tinynas_search_space.py` and `tinynas_supernet.py`: TinyNAS search space, supernet training and evolutionary search
- `finetune_tinynas.py`: fine-tuning of the architecture found by the search
- `tiled_inference.py` and `tile_profile.py`: inference by tiles and the memory estimates for microcontrollers
- `teacher/train_teacher.py`: training loop of the WARG teacher (the model itself is in the `warg/` submodule)

We suggest running the demo on one pair, then evaluating a student on one pair, before launching a full training. Use a new output directory for each run.
