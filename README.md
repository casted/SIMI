# SIMI: Self-Information Mining Network for Low-Light Image Enhancement

Official implementation of **SIMI: Self-Information Mining Network for Low-Light Image Enhancement**.

SIMI is an unsupervised low-light image enhancement framework that mines intrinsic information from low-light images via **bit-plane decomposition**. Instead of relying on paired training data or external priors, SIMI extracts hidden structural and textural cues from the input image itself, enabling efficient and adaptive enhancement under real-world low-light conditions.

---

## Highlights

- **Self-Information Mining**
  - Decomposes RGB images into bit-plane maps.
  - Reveals hidden boundaries, textures, and subtle intensity variations.

- **Unsupervised / Zero-Reference Training**
  - Does not require paired low-light / normal-light images.
  - Suitable for real-world low-light enhancement scenarios.

- **Lightweight Architecture**
  - Uses a compact enhancement network with attention and cascaded DEA blocks.
  - Achieves strong performance with low computational overhead.

- **Strong Generalization**
  - Trained on SCIE Part I and evaluated directly on LOLV1, LSRW, and SCIE Part II.
  - Demonstrates competitive or state-of-the-art performance across datasets.

---

## Method Overview

SIMI consists of two main modules:

### 1. Self-Information Mining Module

Given a low-light RGB image, each 8-bit channel is decomposed into bit-plane maps. These maps expose information that is difficult to perceive in the original low-light image.

Higher bit planes mainly encode coarse structural information, while lower bit planes capture fine details and noise. The decomposed maps are refined by smoothing modules and concatenated with the original RGB image.

### 2. Enhancement Module

The concatenated features are passed into an enhancement network containing:

- a spatio-channel attention module,
- cascaded DEA blocks,
- recursive illumination and structure-aware enhancement updates.

The final output is an enhanced RGB image with improved brightness, contrast, and perceptual quality.

---

## Architecture

The overall pipeline is:

```text
Low-light RGB Image
        |
        v
Bit-plane Decomposition
        |
        v
Smoothing Modules
        |
        v
Concatenate with Original Image
        |
        v
Spatio-Channel Attention
        |
        v
Cascaded DEA Blocks
        |
        v
Enhanced Image
```

---

## Results

SIMI is evaluated on standard low-light image enhancement benchmarks, including:

- LOLV1
- LSRW
- SCIE Part II

All models are trained on SCIE Part I and evaluated directly on the target datasets without fine-tuning.

### Quantitative Performance

| Dataset | Metric | SIMI |
|---|---:|---:|
| LOLV1 | PSNR ↑ | 18.89 |
| LOLV1 | SSIM ↑ | 0.60 |
| LOLV1 | LPIPS ↓ | 0.25 |
| LSRW | PSNR ↑ | 17.35 |
| LSRW | SSIM ↑ | 0.46 |
| LSRW | LPIPS ↓ | 0.26 |
| SCIE Part II | PSNR ↑ | 20.00 |
| SCIE Part II | SSIM ↑ | 0.73 |
| SCIE Part II | LPIPS ↓ | 0.16 |

### Efficiency

| Method | FLOPs | Params |
|---|---:|---:|
| SIMI | 31.845 G | 0.122 M |

SIMI provides a good balance between enhancement quality and computational efficiency.

---

## Installation

```bash
git clone https://github.com/your-username/SIMI.git
cd SIMI

conda create -n simi python=3.9
conda activate simi

pip install -r requirements.txt
```

---

## Requirements

```text
torch
torchvision
numpy
opencv-python
Pillow
tqdm
scikit-image
lpips
```

You can install them with:

```bash
pip install torch torchvision numpy opencv-python Pillow tqdm scikit-image lpips
```

---

## Dataset Preparation

Please organize the dataset as follows:

```text
datasets/
├── SCIE/
│   ├── Part1/
│   │   ├── train/
│   │   └── ...
│   └── Part2/
│       ├── test/
│       └── ...
├── LOLV1/
│   └── test/
└── LSRW/
    └── test/
```

Update the dataset paths in the configuration file before training or testing.

---

## Implementation Details

Default experimental settings:

- Optimizer: AdamW
- Learning rate: `1e-5`
- Weight decay: `1e-4`
- Batch size: `8`
- DEA block number: `D = 7`
- Smoothing module number: `S = 2`

---

## Evaluation

To compute PSNR, SSIM, and LPIPS:

```bash
python eval.py \
  --pred_dir ./results/LOLV1 \
  --gt_dir ./datasets/LOLV1/test/high
```

---

## Ablation Study

The self-information mining module significantly improves both performance and convergence speed.

| SIM Module | PSNR ↑ | SSIM ↑ | Iterations ↓ |
|---|---:|---:|---:|
| With SIMM | 18.8945 | 0.6016 | 7,400 |
| Without SIMM | 18.3774 | 0.5602 | 423,000 |

Bit-plane decomposition also outperforms alternative decomposition strategies:

| Method | PSNR ↑ | SSIM ↑ |
|---|---:|---:|
| Bit-plane decomposition | 18.8945 | 0.6016 |
| Log-threshold decomposition | 17.9786 | 0.5816 |
| Quant-threshold decomposition | 18.2782 | 0.5687 |

---

## Citation

If you find this work useful, please consider citing:

```bibtex
@inproceedings{fu2026simi,
  title={SIMI: Self-Information Mining Network for Low-Light Image Enhancement},
  author={Fu, Xuanshuo and Kang, Lei and Vazquez-Corral, Javier},
  booktitle={ICIP},
  year={2026}
}
```

---

## Acknowledgements

This project is based on the paper **SIMI: Self-Information Mining Network for Low-Light Image Enhancement**.

The method builds on ideas from low-light image enhancement, zero-reference learning, bit-plane decomposition, attention mechanisms, and adaptive curve estimation.

---

## License

This project is released for academic and research purposes.

Please refer to the repository license for more details.
