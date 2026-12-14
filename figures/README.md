# Reproduce the WARG figures

Run these commands from the repository root after preparing LuSNAR [[3]](../README.md#references) as described in the [WARG setup](../README.md#warg-setup). The figures use three LuSNAR files per example. The exact paths for the rover image, depth map and orbital tile are recorded in the corresponding JSON file.

```sh
python -m pip install matplotlib==3.10.8 numpy==1.26.4 Pillow==13.0.0
python figures/render_teacher.py --lusnar-root warg/data/LuSNAR/raw_data --out runs/figures
python figures/render_distillation.py --lusnar-root warg/data/LuSNAR/raw_data --out runs/figures
python figures/render_student.py --lusnar-root warg/data/LuSNAR/raw_data --out runs/figures
```

Each script writes a PNG and PDF. The examples use archived predictions and the distillation schematic uses the recorded layer widths. All three render from the original LuSNAR imagery without a model checkpoint or GPU. Rerunning inference requires the checkpoints and environment from the WARG setup.

| Report figure | Inputs and result | Source of the prediction |
| --- | --- | --- |
| 2. WARG teacher [[1]](../README.md#references) | Moon_8 pair 1104. The full 256 × 256 grid peaks 0.30295 m from ground truth at 0.39216 m grid spacing. [Camera and pose metadata](data/teacher-moon8-1104.json) · [Score grid](data/teacher-moon8-1104.npz) | The TinyMoon teacher checkpoint selected at epoch 7 of the 10-epoch replication (`warg-teacher.pth`, SHA-256 `7536c1bbf96df3077492ba2695473bb7716b8df3f4fbd31a240d308d73095232`) and the gated DINOv3 ViT-L/16 LVD-1689M weights. |
| 3. Distillation schematic | The rover and orbital thumbnails are the same as in Figure 2. | The 3.37M recipe matches the teacher’s four DINOv3 [[2]](../README.md#references) feature maps and optimizes the position likelihood. The candidate-score bars are illustrative. |
| 4. MobileNetV2 [[5]](../README.md#references) 973K, found with TinyNAS [[8]](../README.md#references) | Moon_8 pair 862. The full 256 × 256 grid peaks 0.11410 m from ground truth. [Measured tensor shapes and pose metadata](data/student-moon8-862.json) · [Score grid](data/student-moon8-862.npz) | The 973,118-parameter architecture from the short search, initialized from epoch 11 of the longer supernet run and fine-tuned for four epochs with recalibrated batch normalization. Fine-tuning checkpoint SHA-256 `f9f683fb31330d16468079999da705ac3174c51d1ee1d7158081fda559f856ed`. [Training and evaluation](../students/run.py) · [Architecture](../students/configs/973k.json) |

Pair numbers refer to the order of the prepared 1,346-pair Moon_8 split. The archive stores the exact files and prior for each example, so rendering does not depend on the order in which files were extracted.

## README comparison figures

`render_comparison.py` draws the model comparison and the five score maps shown in the main README. The score maps were saved from the released checkpoints on Moon_8 pair 1104 (`data/comparison-moon8-1104.npz`, log probabilities).

```sh
python figures/render_comparison.py --lusnar-root warg/data/LuSNAR/raw_data --out runs/figures
```
