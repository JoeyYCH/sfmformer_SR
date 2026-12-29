# Reproducing the tables of the SFMformer paper

This file lists, for every model that we trained for Tables 1 and 3 to 7 of the paper, the checkpoint, the configuration file, and the code used to evaluate it. All checkpoints are attached to the GitHub release `v1.1-neurocomputing` (see `checksums_md5.txt` in the release). The models of Table 2 (batch size of 32) are not included.

## 1. SFMformer (Tables 1 and 3, complete model)

Code: this repository (`basicsr/archs/sfm_arch.py`). Training configurations: `options/train/`. These are the configurations used for training, and they agree with the training logs (`training_logs.zip` in the release).

| Model | Release asset | Configuration | Initialization | Loss |
|---|---|---|---|---|
| SFMformer x2 | `SFMformer_x2.pth` | `options/train/101_SFMformer_SRx2_scratch.yml` | random, 500K iterations, lr 5e-4 | L1 + 0.1 x Fourier loss |
| SFMformer x3 | `SFMformer_x3.pth` | `options/train/102_SFMformer_SRx3_finetune.yml` | fine-tuned from x2, 250K iterations, lr 2e-4 | L1 + 0.1 x Fourier loss |
| SFMformer x4 | `SFMformer_x4.pth` | `options/train/103_SFMformer_SRx4_finetune.yml` | fine-tuned from x2, 250K iterations, lr 2e-4 | L1 |

All models use AdamW, batch size 8, an LR patch size of 64 (HR patch sizes of 128, 192, and 256 at x2, x3, and x4), and seed 0. The x2 models use a warm-up of 20K iterations, and the x3 and x4 models use 10K. The training set is DF2K (3,450 images), which the configurations store under the folder name `DIV2K`.

Two entries in the configuration files have no effect. The training code does not read `wave_opt`, so the only losses are those listed in the tables of this file. SFMformer does not use `wma_num_heads`, and the code sets 4 WMA heads for an embedding dimension of 52.

## 2. Ablation variants (Tables 3 and 4)

The ablation variants were trained with the PFT-SR code base (https://github.com/CVL-UESTC/PFT-SR). To evaluate one, copy the corresponding file from `ablation/archs/` to `basicsr/archs/pft_arch.py` of a PFT-SR checkout, and run `basicsr/test.py` with the configuration below (change the validation datasets to the test sets). The WMA-only variant also needs `basicsr/archs/idynamicdwconv_util.py` of this repository in the same folder, together with the packages `PyWavelets`, `einops`, and `cupy`. Each checkpoint loads into its architecture file with `strict=True`.

| Model | Release asset | Architecture file | Configuration | Initialization | Loss |
|---|---|---|---|---|---|
| Baseline (retrained PFT-light) x2 | `ablation_baseline_PFT-light_retrained_x2.pth` | pft_arch_baseline.py | ablation/options/train/ablation_baseline_PFT-light_retrained_x2.yml | random | L1 |
| Baseline (retrained PFT-light) x3 | `ablation_baseline_PFT-light_retrained_x3.pth` | pft_arch_baseline.py | ablation/options/train/ablation_baseline_PFT-light_retrained_x3.yml | from x2 | L1 |
| Baseline (retrained PFT-light) x4 | `ablation_baseline_PFT-light_retrained_x4.pth` | pft_arch_baseline.py | not retained (see note) | from x2 | L1 |
| DFE only x2 | `ablation_DFE_only_x2.pth` | pft_arch_dfe.py | ablation/options/train/ablation_DFE_only_x2.yml | random | L1 |
| DFE only x3 | `ablation_DFE_only_x3.pth` | pft_arch_dfe.py | ablation/options/train/ablation_DFE_only_x3.yml | from x2 | L1 |
| DFE only x4 | `ablation_DFE_only_x4.pth` | pft_arch_dfe.py | ablation/options/train/ablation_DFE_only_x4.yml | from x2 | L1 |
| WMA only x2 | `ablation_WMA_only_x2.pth` | pft_arch_wma.py | ablation/options/train/ablation_WMA_only_x2.yml | random | L1 + 0.1 x Fourier loss |
| WMA only x3 | `ablation_WMA_only_x3.pth` | pft_arch_wma.py | ablation/options/train/ablation_WMA_only_x3.yml | from x2 | L1 + 0.1 x Fourier loss |
| WMA only x4 | `ablation_WMA_only_x4.pth` | pft_arch_wma.py | ablation/options/train/ablation_WMA_only_x4.yml | from x2 | L1 + 0.1 x Fourier loss |

The Fourier loss is the `FFTLoss` class in `basicsr/losses/basic_loss.py` of this repository. To train a model with this loss in a PFT-SR checkout, copy the class into that checkout and add the `fft_opt` lines of `basicsr/models/sr_model.py` of this repository. The x2 models are trained for 500K iterations with lr 5e-4, and the x3 and x4 models are fine-tuned from the x2 model of the same variant for 250K iterations with lr 2e-4. The `pretrain_network_g` paths in the configurations refer to the local file names used during training. Replace them with the corresponding release assets. The training configuration and log of the baseline at x4 were not retained. It was fine-tuned from the baseline x2 model under the same protocol as the other x4 models, and its TensorBoard events record only the L1 loss.

## 3. Capacity-matched PFT-light and seed repetitions (Tables 5 and 6)

The capacity-matched PFT-light and the baseline seed repetitions use `ablation/archs/pft_arch_baseline.py` (the embedding dimension is set in the configuration). The SFMformer seed repetitions use this repository.

| Model | Release asset | Configuration | Initialization | Loss |
|---|---|---|---|---|
| Capacity-matched PFT-light (width 60) x2 | `capacity_matched_PFT-light_w60_x2.pth` | revision/options/train/capacity_matched_PFT-light_w60_x2.yml | random | L1 + 0.1 x Fourier loss |
| Capacity-matched PFT-light (width 60) x4 | `capacity_matched_PFT-light_w60_x4.pth` | revision/options/train/capacity_matched_PFT-light_w60_x4.yml | from width-60 x2 | L1 |
| SFMformer x4, seed 1 | `SFMformer_x4_seed1.pth` | revision/options/train/SFMformer_x4_seed1.yml | from `SFMformer_x2.pth` | L1 |
| SFMformer x4, seed 2 | `SFMformer_x4_seed2.pth` | revision/options/train/SFMformer_x4_seed2.yml | from `SFMformer_x2.pth` | L1 |
| Baseline x4, seed 1 | `ablation_baseline_PFT-light_retrained_x4_seed1.pth` | revision/options/train/ablation_baseline_PFT-light_retrained_x4_seed1.yml | from `ablation_baseline_PFT-light_retrained_x2.pth` | L1 |
| Baseline x4, seed 2 | `ablation_baseline_PFT-light_retrained_x4_seed2.pth` | revision/options/train/ablation_baseline_PFT-light_retrained_x4_seed2.yml | from `ablation_baseline_PFT-light_retrained_x2.pth` | L1 |

Seed 0 of Table 6 is `SFMformer_x4.pth` and `ablation_baseline_PFT-light_retrained_x4.pth`.

## 4. Selection-set diagnostic (Table 7)

Table 7 needs no additional training. It compares the baseline (retrained PFT-light) and the DFE-only variant of Section 2 at x2 and x4, with the checkpoints below.

| Scale | Baseline | With DFE |
|---|---|---|
| x2 | `ablation_baseline_PFT-light_retrained_x2.pth` | `ablation_DFE_only_x2.pth` |
| x4 | `ablation_baseline_PFT-light_retrained_x4.pth` | `ablation_DFE_only_x4.pth` |

The script `revision/selection_diagnostic.py` runs in this repository and does not need a PFT-SR checkout. It was added to the main branch after the `v1.1-neurocomputing` tag. Save the checkpoints under `experiments/pretrained_models/` and run:

```bash
python revision/selection_diagnostic.py --scale 4 --base_ckpt experiments/pretrained_models/ablation_baseline_PFT-light_retrained_x4.pth --dfe_ckpt experiments/pretrained_models/ablation_DFE_only_x4.pth
```

It prints the rows of Table 7 and saves the per-image and per-layer values as CSV files. `B100` is the folder name of BSD100. The columns with random indices depend on the random number generator of the device and can change slightly.

## 5. Evaluation protocol

PSNR and SSIM are computed on the Y channel after cropping a border equal to the scale factor, with the tiled test of `SFMformerModel.test` / `PFTModel.test`.

## 6. Checksums (MD5)

| Release asset | MD5 |
|---|---|
| `SFMformer_x2.pth` | `3249e4cf0ea63d719291057f040073e7` |
| `SFMformer_x3.pth` | `bc84ccdc39d8586a79b0a901be6dcb1d` |
| `SFMformer_x4.pth` | `f109117eb99f47abd4527d760d89c733` |
| `SFMformer_x4_seed1.pth` | `36018fa3b65acde379057dc55ecf1267` |
| `SFMformer_x4_seed2.pth` | `9401e5417a44e823cf19b58d4cdd5ca8` |
| `ablation_DFE_only_x2.pth` | `fceb3f3e1f8bd918a694beda386ece64` |
| `ablation_DFE_only_x3.pth` | `9a5cee483be3146e40e2c67c1fe3a8e2` |
| `ablation_DFE_only_x4.pth` | `3a08915b1121b237c17448d5c03d0f57` |
| `ablation_WMA_only_x2.pth` | `5765a752191f005af7d4a0ca98619904` |
| `ablation_WMA_only_x3.pth` | `77a3afd532306918e9bd9e4d4648b5a9` |
| `ablation_WMA_only_x4.pth` | `96ae3dc1d6bb2532656ef139c39cd7ae` |
| `ablation_baseline_PFT-light_retrained_x2.pth` | `2562d77dcb45a276351f84f8dca2258b` |
| `ablation_baseline_PFT-light_retrained_x3.pth` | `7c71a6328da16b3db8c0bb1517ca1b02` |
| `ablation_baseline_PFT-light_retrained_x4.pth` | `51c999901fb6bf244f724a43f9d2acfc` |
| `ablation_baseline_PFT-light_retrained_x4_seed1.pth` | `0f0a2597b38cb3204597f0955eb77904` |
| `ablation_baseline_PFT-light_retrained_x4_seed2.pth` | `e6e4379de39cf97a41faf7a7473a96fe` |
| `capacity_matched_PFT-light_w60_x2.pth` | `5543c69cab49c1921f96ffccacfc8c1d` |
| `capacity_matched_PFT-light_w60_x4.pth` | `088e031e2954824b23a022a5cf3ca577` |
