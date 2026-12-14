# TinyMoon: Efficient Cross-View Localization for Lunar Rovers

**Andy Li · Gautier Bardi de Fourtou · Paris Myers**<br>
MIT 6.5940 TinyML and Efficient Deep Learning, Fall 2026, Group 3

**The work in this repository is entirely based on WARG, an existing model by Mao Chen, Xu Yang, Chuankai Liu, Xiangkai Zhang, Xiaoxue Wang, Zheng Bo, Zuoyu Zhang and Zhiyong Liu [[1]](#references)** ([paper](https://arxiv.org/abs/2606.10602) · [code](https://github.com/maochen-casia/warg) · [weights](https://huggingface.co/maochen-casia/warg_demo)). WARG finds the position of a lunar rover by matching its camera image with an orbital map. The localization method, the architecture and the original training code are theirs, not ours.

WARG is accurate, but its 304.7 million parameters are a lot for a rover computer. **Our contribution is to make it smaller:** we use WARG as a teacher and distill it [[7]](#references) into students of 3.37M to 758K parameters, built with [MobileNetV2](https://arxiv.org/abs/1801.04381) blocks [[5]](#references) and, for one of them, the [TinyNAS](https://arxiv.org/abs/2007.10319) architecture search [[8]](#references).

Our 973K student has 313 times fewer parameters than our WARG teacher and runs about 4 times faster on a GPU, with a similar median error (0.24 m, against 0.28 m).

![Size, compute, latency and errors of the teacher and the four students](docs/images/model-comparison.png)

*Errors on 1,346 test pairs from the Moon_8 scene of LuSNAR [[3]](#references). Lower is better in every panel. "WARG teacher" is the WARG model [[1]](#references) that we retrained with the authors' code.*

**Contents:** [Background](#background-the-warg-model) · [Our work](#our-work-making-warg-smaller) · [Results](#results) · [Credits and weights](#credit-to-the-warg-authors) · [How to use this repository](#how-to-use-this-repository) · [References](#references)

## Background: the WARG model

*This section describes the previous work of Chen et al. [[1]](#references), which we reuse.*

WARG receives a rover image with its depth, the camera orientation, an orbital image and an approximate position. It extracts features from both images with a frozen [DINOv3](https://arxiv.org/abs/2508.10104) encoder [[2]](#references) and a [DPT](https://arxiv.org/abs/2103.13413) decoder [[4]](#references), then selects reliable points in the rover image and compares them with the map for many candidate positions. Here it tests 256 × 256 positions in a ±50 m window and returns the best one.

![Inputs and output of WARG](docs/images/inputs-output.png)

*Inputs and output of WARG [[1]](#references) on a LuSNAR example [[3]](#references), drawn by us with our retrained teacher. Yellow cross: approximate position given to the model. Cyan circle: true position. Green cross: prediction, 0.30 m away.*

## Our work: making WARG smaller

### Step 1: distillation

Almost all the parameters of WARG (303.2M) are in the [DINOv3](https://arxiv.org/abs/2508.10104) encoder [[2]](#references). We replace this encoder with a small network made of [MobileNetV2](https://arxiv.org/abs/1801.04381) blocks [[5]](#references). Following [FitNets](https://arxiv.org/abs/1412.6550) [[6]](#references), we train it to reproduce the DINOv3 features at four depths, while also learning to find the correct position. We keep the decoder, the prediction heads and the position search of WARG [[1]](#references). This gives the 3.37M student, which then teaches the smaller ones with an additional [distillation loss](https://arxiv.org/abs/1503.02531) on the position scores [[7]](#references).

![Distillation of the WARG teacher into the 3.37M student](docs/images/distillation.png)

*Blue: the WARG teacher [[1]](#references) with its DINOv3 encoder [[2]](#references) and DPT decoder [[4]](#references), not modified. Red: our student, with a MobileNetV2 encoder [[5]](#references). The feature loss follows FitNets [[6]](#references).*

### Step 2: architecture search

We chose the sizes of the 3.37M, 1M and 758K students by hand. The 758K student is also trained with random occlusions, similar to [Cutout](https://arxiv.org/abs/1708.04552) [[12]](#references). For the 973K student, we used the TinyNAS method of [MCUNet](https://arxiv.org/abs/2007.10319) [[8]](#references) with a [Once-for-All](https://arxiv.org/abs/1908.09791) supernet [[9]](#references): we train one large network that contains many smaller ones, then an evolutionary search picks the best one that fits our size and memory limits. The orange blocks were chosen by the search.

![Architecture of the 973K student](docs/images/student-973k.png)

*Our 973K student. Encoder: MobileNetV2 blocks [[5]](#references) chosen with TinyNAS [[8]](#references). The DPT decoder [[4]](#references), heads and position search follow WARG [[1]](#references), with fewer channels.*

### What the encoders see

The three main directions of the encoder features are shown here as colors. The students also separate the craters and their shadows from the ground. Colors cannot be compared between models, only the shapes can.

![Encoder features of the teacher and two students on two orbital images](docs/images/encoder-features.png)

*From left to right: an orbital image from LuSNAR [[3]](#references), the DINOv3 encoder [[2]](#references) of WARG [[1]](#references), and the MobileNetV2 encoders [[5]](#references) of two of our students.*

## Results

| Model | Parameters | GMAC | GPU latency | Median error | Mean error | P95 error | Within 1 m | Below 3 m |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WARG [[1]](#references), retrained by us (teacher) | 304.7M | 2,608 | 271 ms | 0.28 m | **0.74 m** | 0.75 m | 97.3% | **99.1%** |
| Our student 3.37M (MobileNetV2 [[5]](#references)) | 3.37M | 141.3 | 79 ms | 0.37 m | 1.57 m | 0.97 m | 95.3% | 97.7% |
| Our student 1M (MobileNetV2 [[5]](#references)) | 1.01M | 53.6 | **64 ms** | 0.31 m | 1.15 m | 0.85 m | 96.2% | 98.4% |
| **Our student 973K** (TinyNAS [[8]](#references)) | 973K | 53.1 | 65 ms | **0.24 m** | 0.83 m | **0.61 m** | **97.8%** | 98.7% |
| Our student 758K (MobileNetV2 [[5]](#references)) | **758K** | **43.0** | 65 ms | 0.27 m | 1.92 m | 1.12 m | 93.8% | 97.1% |

*Moon_8 scene of LuSNAR [[3]](#references), 1,346 test pairs. GMACs count convolutions and linear layers for one pair. Latency is measured on a laptop RTX 5090. The [student guide](students/) also gives the Moon_7 validation results.*

> **The original WARG is better than our retrained teacher.** Chen et al. [[1]](#references) report a mean error of 0.32 m on Moon_8. We obtained 0.74 m after retraining their code for 10 epochs. All our comparisons use our own teacher, so they do not show that a student is better than the published WARG model.

The 973K student is the best compromise. The 758K student is the smallest and keeps a low median error, but it makes more large errors, which is why its mean error is higher. We trained each model once, so small differences between models should be read with care.

Here are the five models on the same test example. Bright areas are the positions that the model finds most likely.

![Score maps of the five models on the same example](docs/images/score-maps.png)

*Moon_8 pair 1104 of LuSNAR [[3]](#references). Yellow cross: approximate position. Cyan circle: true position. Green cross: prediction.*

On a Raspberry Pi 5, the 3.37M, 1M and 758K students take 30 to 42 seconds per pair on the CPU and give the same positions as on our laptop. See the [benchmark](benchmarks/warg/).

### Other parts of the project

This repository covers the WARG experiments. The report also includes CCVPE-Eq, an adaptation of CCVPE [[11]](#references) that estimates the position and heading from a panorama ([code](https://github.com/liqyn/ccvpe_eq), maintained by Andy Li), and the Raspberry Pi tests ([code](https://github.com/parism328/tinymoon_pi), maintained by Paris Myers).

## Credit to the WARG authors

If you use WARG or this repository, please cite the paper of Chen et al. [[1]](#references).

**The authors' WARG weights are not in this repository or in its releases.** The authors share them on their own page: [huggingface.co/maochen-casia/warg_demo](https://huggingface.co/maochen-casia/warg_demo). Please download them from there (the command is in [step 2](#2-run-the-ten-example-warg-demo)). If that page is no longer available, please contact the authors. You can also retrain WARG with [step 3](#3-prepare-lusnar-and-retrain-the-teacher).

The `warg-teacher.pth` file in our release is the WARG architecture retrained by us with the authors' public code. It is the teacher used in our report, not the authors' checkpoint.

The figures in this README were drawn by us. They use rover and orbital images from the [LuSNAR dataset](https://github.com/zqyu9/LuSNAR-dataset) [[3]](#references), released by its authors under the MIT license.

## How to use this repository

| What you want to do | Guide |
| --- | --- |
| Try the authors' WARG model [[1]](#references) on ten examples | [Setup](#warg-setup), then steps 1 and 2 |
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

If the checkout already exists, initialize dependencies with `git submodule update --init --recursive`. The submodules contain the original code of WARG [[1]](#references) and DINOv3 [[2]](#references). They pin [WARG](https://github.com/maochen-casia/warg/tree/a42a1b6585060044147ba3e42d2ec06f2b2df96c) and [DINOv3](https://github.com/facebookresearch/dinov3/tree/6876159a11b4df116f30f667f8c9888617df0751) to specific source revisions.

### 1. Request DINOv3 weights from Meta

We cannot redistribute the DINOv3 weights [[2]](#references), so each user has to request them from Meta:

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

The WARG authors [[1]](#references) share their checkpoint (epoch 6) and ten Moon_8 examples on [their Hugging Face page](https://huggingface.co/maochen-casia/warg_demo). No account is needed. The commands below download both directly from that page. The page also contains the DINOv3 weights, but please request those from Meta as explained in step 1, since they have their own license.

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

For a two-pair smoke run, import the first pairs for one training scene and the two evaluation scenes. The full [LuSNAR acquisition](https://luoxubo.github.io/LuSNAR-dataset/#download) [[3]](#references) downloads about 52 GB of archives plus the top-down tiles. Allow additional disk space for the extracted data. The importer uses the pair lists in the pinned WARG submodule and puts the images, depths and tiles in `warg/data/LuSNAR/raw_data/`.

```bash
python teacher/download_lusnar.py --scenes 1 7 8 --pairs 2
python teacher/train_teacher.py --train-scenes 1 \
  --epochs 1 --train-pairs 2 --validation-pairs 2 --test-pairs 2 \
  --final-test --test-every 1 --output-dir runs/warg-smoke
```

For the full teacher run, import all scenes. This uses our original 10-epoch schedule, a frozen DINOv3 backbone, batch size 8 (micro-batches of 2), 1024 × 1024 inputs, 64 nodes per scale, 32 training candidates per axis, 256 evaluation candidates per axis, and 500 warm-up steps. The pinned WARG configuration supplies seed 42 and the AdamW [[13]](#references) hyperparameters. Training uses Moon_1–6 and Moon_9 (10,020 pairs). Selection uses the Moon_7 median (1,625 pairs). Moon_8 scores are descriptive.

```bash
python teacher/download_lusnar.py --scenes 1 2 3 4 5 6 7 8 9 --full
python teacher/train_teacher.py --epochs 10 --batch-size 8 \
  --workers 2 --micro-batch-size 2 --image-size 1024 --nodes-per-scale 64 \
  --train-grid 32 --evaluation-grid 256 --augmentation --warmup 500 \
  --final-test --test-every 1 --validation-selection median \
  --plot-every-steps 600 --output-dir runs/warg-teacher
```

Keep `runs/warg-teacher/best-warg.pth` for distillation. `weights/` contains the per-epoch weights and `resume.pth` stores the latest model, optimizer and learning-rate scheduler state. `validation.csv` and `test.csv` report mean, median, P95, the percentage at or below 1 m, the percentage below 3 m, and pair counts. The teacher training script can evaluate all 1,350 upstream-indexed Moon_8 pairs. The paper’s common final evaluation uses 1,346 pairs. Use the paper evaluation recipe in the student guide when comparing with Table 3.

## Reading the code

Start with `students/run.py`, which has one subcommand per experiment. The other files are:

- `distill_students.py`: the MobileNetV2 [[5]](#references) students, the distillation losses [[6]](#references)[[7]](#references) and the training loop
- `tinynas_search_space.py` and `tinynas_supernet.py`: TinyNAS search space [[8]](#references), Once-for-All supernet training [[9]](#references) and evolutionary search
- `finetune_tinynas.py`: fine-tuning of the architecture found by the search
- `tiled_inference.py` and `tile_profile.py`: inference by tiles, following MCUNetV2 [[10]](#references), and the memory estimates for microcontrollers
- `teacher/train_teacher.py`: training loop of the WARG teacher [[1]](#references) (the model itself is in the `warg/` submodule)

We suggest running the demo on one pair, then evaluating a student on one pair, before launching a full training. Use a new output directory for each run.

## References

1. Mao Chen, Xu Yang, Chuankai Liu, Xiangkai Zhang, Xiaoxue Wang, Zheng Bo, Zuoyu Zhang and Zhiyong Liu. **Globally Localizing Lunar Rover in Pixels via Graph Alignment (WARG).** arXiv:2606.10602, 2026. [Paper](https://arxiv.org/abs/2606.10602) · [Code](https://github.com/maochen-casia/warg) · [Weights and demo](https://huggingface.co/maochen-casia/warg_demo)
2. Oriane Siméoni, Huy V. Vo, Maximilian Seitzer, Federico Baldassarre, Maxime Oquab, et al. **DINOv3.** arXiv:2508.10104, 2025. [Paper](https://arxiv.org/abs/2508.10104) · [License](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/LICENSE.md)
3. Jiayi Liu, Xubo Luo, Qianyu Zhang, Xue Wan, et al. **LuSNAR: A Lunar Segmentation, Navigation, and Reconstruction Dataset Based on Multisensor for Autonomous Exploration.** IEEE TGRS, 64, 2026. [Paper](https://doi.org/10.1109/TGRS.2026.3720373) · [Dataset](https://luoxubo.github.io/LuSNAR-dataset/)
4. René Ranftl, Alexey Bochkovskiy and Vladlen Koltun. **Vision Transformers for Dense Prediction (DPT).** ICCV, 2021. [Paper](https://arxiv.org/abs/2103.13413)
5. Mark Sandler, Andrew Howard, Menglong Zhu, Andrey Zhmoginov and Liang-Chieh Chen. **MobileNetV2: Inverted Residuals and Linear Bottlenecks.** CVPR, 2018. [Paper](https://arxiv.org/abs/1801.04381)
6. Adriana Romero, Nicolas Ballas, Samira Ebrahimi Kahou, Antoine Chassang, Carlo Gatta and Yoshua Bengio. **FitNets: Hints for Thin Deep Nets.** ICLR, 2015. [Paper](https://arxiv.org/abs/1412.6550)
7. Geoffrey Hinton, Oriol Vinyals and Jeff Dean. **Distilling the Knowledge in a Neural Network.** arXiv:1503.02531, 2015. [Paper](https://arxiv.org/abs/1503.02531)
8. Ji Lin, Wei-Ming Chen, Yujun Lin, John Cohn, Chuang Gan and Song Han. **MCUNet: Tiny Deep Learning on IoT Devices.** NeurIPS, 2020. [Paper](https://arxiv.org/abs/2007.10319)
9. Han Cai, Chuang Gan, Tianzhe Wang, Zhekai Zhang and Song Han. **Once-for-All: Train One Network and Specialize it for Efficient Deployment.** ICLR, 2020. [Paper](https://arxiv.org/abs/1908.09791)
10. Ji Lin, Wei-Ming Chen, Han Cai, Chuang Gan and Song Han. **MCUNetV2: Memory-Efficient Patch-based Inference for Tiny Deep Learning.** NeurIPS, 2021. [Paper](https://arxiv.org/abs/2110.15352)
11. Zimin Xia, Olaf Booij and Julian F. P. Kooij. **Convolutional Cross-View Pose Estimation (CCVPE).** IEEE TPAMI, 46(5), 2024. [Paper](https://doi.org/10.1109/TPAMI.2023.3346924)
12. Terrance DeVries and Graham W. Taylor. **Improved Regularization of Convolutional Neural Networks with Cutout.** arXiv:1708.04552, 2017. [Paper](https://arxiv.org/abs/1708.04552)
13. Ilya Loshchilov and Frank Hutter. **Decoupled Weight Decay Regularization (AdamW).** ICLR, 2019. [Paper](https://arxiv.org/abs/1711.05101)

Our report: Qingyuan (Andy) Li, Gautier Bardi de Fourtou and Paris Myers. *TinyMoon: Efficient Cross-View Localization for Lunar Rovers.* MIT 6.5940, Fall 2026.
