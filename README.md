# SFMformer: A Spatial–Frequency Modulation Transformer for Lightweight Image Super-Resolution


[![Python](https://img.shields.io/badge/Python-3.9-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8.0-red)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.8-green)](https://developer.nvidia.com/cuda-downloads)
[![License](https://img.shields.io/badge/License-Apache_2.0-yellow)](LICENSE)

---

## 🔍 Overview

SFMformer is a lightweight image super-resolution network built on the Progressive Focused Transformer (PFT). It combines existing modules and adapts how they are connected:

- **DFE** (Dual Feature Extraction, from HiT-SR) is placed before the attention in every layer. Its output passes through a linear projection that gives separate Q, K, and V.
- **PFA** (Progressive Focused Attention, from PFT) is unchanged.
- **WMA** (Wavelet-domain Modulation self-Attention, from DMNet) is placed after the attention, only in the last layer of each block.

### Overall Architecture

<p align="center">
  <img src="figures/SFMformer_arch_1.png" width="900"/>
</p>

### SFM Layer Detail

<p align="center">
  <img src="figures/SFMformer_arch_2.png" width="900"/>
</p>

---

## 🛠️ Requirements

| Component   | Version          |
| ----------- | ---------------- |
| **OS**      | Windows 11 / Ubuntu 20.04+ |
| **Python**  | 3.9              |
| **PyTorch** | 2.8.0 + cu128    |
| **CUDA**    | 12.8             |

The installation is based on [PFT-SR](https://github.com/CVL-UESTC/PFT-SR/tree/master) and [BasicSR](https://github.com/XPixelGroup/BasicSR).

---

## 📦 Installation

```bash
# 1. Clone this repository
git clone https://github.com/JoeyYCH/SFMformer.git
cd SFMformer

# 2. Create and activate conda environment
conda create -n SFM python=3.9 -y
conda activate SFM

# 3. Install PyTorch (CUDA 12.8 build)
pip install torch==2.8.0 torchvision==0.23.0 \
    --index-url https://download.pytorch.org/whl/cu128

# 4. Install other dependencies
pip install -r requirements.txt

# 5. Install BasicSR framework (in develop mode)
python setup.py develop

# 6. Compile custom CUDA kernel for sparse matrix multiplication
cd ./ops_smm
python setup.py install
cd ..
```

---

## 📂 Dataset Preparation

### Test sets

Download the test sets (Set5, Set14, BSD100, Urban100, Manga109) from the link in the [Testing section of PFT-SR](https://github.com/CVL-UESTC/PFT-SR#testing) and unpack `TestDataSR.zip` into the folder `datasets/`. The configuration files use the folder structure of this package:

```
datasets/TestDataSR/
├── HR/{Set5,Set14,B100,Urban100,Manga109}/{x2,x3,x4}/
└── LR/LRBI/{Set5,Set14,B100,Urban100,Manga109}/{x2,x3,x4}/
```

BSD100 is stored in the folder `B100`. Each LR image must have the same file name as its HR image, for example `HR/Set5/x4/baby.png` and `LR/LRBI/Set5/x4/baby.png`. Test sets with other names, such as `babyx4.png` in the package of HiT-SR, must be renamed first.

### Training set

The models are trained on DF2K, that is, [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) (800 images) and [Flickr2K](https://cv.snu.ac.kr/research/EDSR/Flickr2K.tar) (2,650 images). Put the images of both datasets together in the folder named `DIV2K`:

```
datasets/DIV2K/
├── DIV2K_train_HR/                  # 000001.png, ...
└── DIV2K_train_LR_bicubic/
    ├── X2/                          # 000001x2.png, ...
    ├── X3/                          # 000001x3.png, ...
    └── X4/                          # 000001x4.png, ...
```

The file names are free, but each LR image must have the name of its HR image followed by `x2`, `x3`, or `x4`.

---

## 📁 Pretrained Models

The weights are attached to the release [v1.1-neurocomputing](https://github.com/JoeyYCH/SFMformer/releases/tag/v1.1-neurocomputing). Download the files and save them under `experiments/pretrained_models/` with these names:

| Release file | Save as |
|:--|:--|
| `SFMformer_x2.pth` | `101_SFMformer_SRx2_scratch.pth` |
| `SFMformer_x3.pth` | `102_SFMformer_SRx3_finetune.pth` |
| `SFMformer_x4.pth` | `103_SFMformer_SRx4_finetune.pth` |

The release also contains the ablation variants, the capacity-matched PFT-light, the seed repetitions, and the training logs. [REPRODUCE.md](REPRODUCE.md) maps each model to its checkpoint and configuration file, and lists the scripts of Tables 4, 7, 8, and 9.

---

## 🚀 Training

We train SFMformer from scratch at ×2 scale, then finetune for ×3 and ×4 using the ×2 weights as initialization (following the SwinIR convention).

```bash
# ×2 training (from scratch)
python basicsr/train.py -opt options/train/101_SFMformer_SRx2_scratch.yml

# ×3 training (finetune from x2)
python basicsr/train.py -opt options/train/102_SFMformer_SRx3_finetune.yml

# ×4 training (finetune from x2)
python basicsr/train.py -opt options/train/103_SFMformer_SRx4_finetune.yml
```

---

## 🧪 Testing

```bash
# ×2 testing
python basicsr/test.py -opt options/test/101_SFMformer_SRx2_scratch.yml

# ×3 testing
python basicsr/test.py -opt options/test/102_SFMformer_SRx3_finetune.yml

# ×4 testing
python basicsr/test.py -opt options/test/103_SFMformer_SRx4_finetune.yml
```

Reconstructed SR images will be saved under `results/`.

To run the model on your own images:

```bash
python inference.py -i path/to/image_or_folder -o results/test/ --scale 4
```

---

## 🍓 Deployment

The GUI and the CPU version for the Raspberry Pi 5 are in [sfmformer-sr-deploy](https://github.com/JoeyYCH/sfmformer-sr-deploy).

---

## 📊 Results

PSNR (dB) / SSIM on the Y channel, with bicubic downsampling. "Retrained" is PFT-light trained by us under the same data and batch size as SFMformer. "Published" is quoted from the PFT paper. The FLOPs of the retrained PFT-light and SFMformer are computed with `model.flops()` at an output resolution of 1280x720. The comparison with other methods is given in Table 1 of the paper.

| Scale | Method | Params | FLOPs | Set5 | Set14 | BSD100 | Urban100 | Manga109 |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| x2 | PFT-light (published) | 776K | 278.3G | 38.36 / 0.9620 | 34.19 / 0.9232 | 32.43 / 0.9030 | 33.67 / 0.9411 | 39.55 / 0.9792 |
| x2 | PFT-light (retrained) | 776K | 278.0G | 38.33 / 0.9618 | 34.06 / 0.9218 | 32.41 / 0.9026 | 33.36 / 0.9385 | 39.50 / 0.9790 |
| x2 | **SFMformer** | 970K | 312.5G | 38.40 / 0.9620 | 34.20 / 0.9227 | 32.45 / 0.9032 | 33.53 / 0.9397 | 39.73 / 0.9794 |
| x3 | PFT-light (published) | 783K | 123.5G | 34.81 / 0.9305 | 30.75 / 0.8493 | 29.33 / 0.8116 | 29.43 / 0.8759 | 34.60 / 0.9510 |
| x3 | PFT-light (retrained) | 783K | 123.4G | 34.78 / 0.9303 | 30.70 / 0.8481 | 29.32 / 0.8112 | 29.22 / 0.8728 | 34.57 / 0.9505 |
| x3 | **SFMformer** | 977K | 139.4G | 34.88 / 0.9311 | 30.79 / 0.8500 | 29.38 / 0.8125 | 29.37 / 0.8744 | 34.88 / 0.9516 |
| x4 | PFT-light (published) | 792K | 69.6G | 32.63 / 0.9005 | 28.92 / 0.7891 | 27.79 / 0.7445 | 27.20 / 0.8171 | 31.51 / 0.9204 |
| x4 | PFT-light (retrained) | 792K | 69.5G | 32.55 / 0.8992 | 28.91 / 0.7887 | 27.77 / 0.7435 | 26.98 / 0.8120 | 31.45 / 0.9192 |
| x4 | **SFMformer** | 987K | 79.1G | 32.70 / 0.9008 | 28.98 / 0.7900 | 27.82 / 0.7450 | 27.13 / 0.8158 | 31.65 / 0.9212 |

---

## 📝 Citation

The paper is under review. Citation information will be added after publication.

---

## 🙏 Acknowledgements

This implementation is built upon the following excellent works:

- [PFT-SR](https://github.com/CVL-UESTC/PFT-SR) — Progressive Focused Transformer
- [BasicSR](https://github.com/XPixelGroup/BasicSR) — Image / video restoration toolbox
- [HiT-SR](https://github.com/XiangZ-0/HiT-SR) — Hierarchical Transformer for Super-Resolution
- [DMNet](https://github.com/PRIS-CV/DMNet) — Dual-domain Modulation Network

We sincerely thank the authors for releasing their code.
