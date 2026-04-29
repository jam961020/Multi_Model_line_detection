# Multi-Model Line Detection with Risk-Aware Bayesian Optimization

This repository provides the source code for the paper:

> **Bayesian Optimization-Based Parameter Search for Environmental Robustness in Multi-Model Integrated Line Detection**

## Overview

We propose a risk-aware Bayesian optimization framework that finds **a single robust parameter set** for multi-model welding line detection across varying environmental conditions. The system integrates deep learning-based AirLine algorithms with traditional line detectors (LSD, FLD, Hough) through pixel-level weighted RANSAC consensus.

**Key contributions:**
- Application of BoRisk (CVaR-based Bayesian optimization) to computer vision parameter tuning
- Multi-algorithm integration via weighted RANSAC with per-algorithm weight optimization
- Environmental robustness validated through worst-case (CVaR) performance guarantees

## Architecture

```
Input Image
    │
    ▼
┌─────────┐
│  YOLO   │──── ROI Detection (welding regions)
└────┬────┘
     │
     ▼
┌──────────────────────────────┐
│  Multi-Algorithm Detection   │
│  ├─ AirLine-Q  (params 1-3) │
│  ├─ AirLine-QG (params 4-6) │
│  ├─ LSD                     │
│  ├─ FLD                     │
│  └─ Hough                   │
└──────────────┬───────────────┘
               │
               ▼
┌──────────────────────────────┐
│  Weighted RANSAC Consensus   │
│  weights: [w_Q, w_QG]       │
│  (params 7-8)                │
└──────────────┬───────────────┘
               │
               ▼
       Detected Line Coordinates
```

**Optimization (8D parameter space):**

| # | Parameter | Range | Description |
|---|-----------|-------|-------------|
| 1 | edgeThresh1 | [-23, 7] | AirLine-Q edge threshold |
| 2 | simThresh1 | [0.5, 0.99] | AirLine-Q similarity threshold |
| 3 | pixelRatio1 | [0.01, 0.15] | AirLine-Q pixel ratio |
| 4 | edgeThresh2 | [-23, 7] | AirLine-QG edge threshold |
| 5 | simThresh2 | [0.5, 0.99] | AirLine-QG similarity threshold |
| 6 | pixelRatio2 | [0.01, 0.15] | AirLine-QG pixel ratio |
| 7 | ransac_weight_q | [1, 20] | RANSAC weight for AirLine-Q |
| 8 | ransac_weight_qg | [1, 20] | RANSAC weight for AirLine-QG |

## Requirements

- Python >= 3.8
- PyTorch >= 1.13
- BoTorch >= 0.8.0
- GPyTorch >= 1.9.0
- OpenCV >= 4.5
- ultralytics (YOLOv8)
- scikit-learn
- scipy
- tqdm

```bash
pip install torch botorch gpytorch opencv-python ultralytics scikit-learn scipy tqdm
```

### External Dependencies

This project uses the following open-source components:

- **AirLine** (BSD-3-Clause): [sair-lab/AirLine](https://github.com/sair-lab/AirLine)
  - Lin, X. and Wang, C., "AirLine: Efficient Learnable Line Detection with Local Edge Voting," IROS 2023.
  - Provides `CRG311` (C++ extension for conditional region-grow) and orientation detection.
- **DexiNed** (MIT): [xavysp/DexiNed](https://github.com/xavysp/DexiNed)
  - Soria, X. et al., "Dense Extreme Inception Network for Edge Detection," WACV 2020.
  - Used for edge map generation in the AirLine pipeline.

**Note:** A CUDA-capable GPU is required. The AirLine module initializes DexiNed on GPU at import time.

## Setup

```bash
# 1. Clone this repository
git clone https://github.com/jam961020/Multi_Model_line_detection.git
cd Multi_Model_line_detection

# 2. Install dependencies
pip install -r requirements.txt

# 3. Clone external dependencies
git clone https://github.com/sair-lab/AirLine.git external/AirLine
git clone https://github.com/xavysp/DexiNed.git external/DexiNed

# 4. Build CRG311 C++ extension (from AirLine repo)
cd external/AirLine
python setup.py build_ext --inplace
cp CRG311*.pyd ../../src/   # Windows
# cp CRG311*.so ../../src/  # Linux
cd ../..

# 5. Copy DexiNed model wrapper
cp external/DexiNed/model.py src/deximodel.py  # Adjust path as needed

# 6. Download pre-trained model weights
#    - YOLO welding detector: place at models/yolo_best.pt
#    - DexiNed edge weights:  place at models/ (see external/DexiNed/README.md)
```

## Directory Structure

```
Multi_Model_line_detection/
├── README.md
├── requirements.txt
├── src/
│   ├── optimization.py           # Main BoRisk optimization (entry point)
│   ├── full_pipeline.py          # YOLO + AirLine + RANSAC detection pipeline
│   ├── yolo_detector.py          # YOLO wrapper for ROI detection
│   ├── evaluation.py             # LP-based evaluation metrics
│   ├── environment_independent.py # Parameter-independent env feature extraction
│   └── AirLine_assemble_test.py  # AirLine algorithm integration
├── configs/
│   └── default_params.json       # Optimized parameters from the paper
├── external/                     # Third-party code (see Setup)
│   ├── AirLine/
│   └── DexiNed/
├── models/                       # Pre-trained model weights (not included)
└── data/                         # Dataset (not included, see below)
    ├── images/
    └── ground_truth.json
```

## Usage

### Running the Optimization

```bash
cd src
python optimization.py \
    --data_dir ../data/images \
    --gt_file ../data/ground_truth.json \
    --yolo_model ../models/yolo_best.pt \
    --iterations 100 \
    --n_initial 10 \
    --alpha 0.3 \
    --n_w 15 \
    --env_file ../data/environment_top4.json
```

**Arguments:**
- `--iterations`: Number of BO iterations (default: 100)
- `--n_initial`: Initial Sobol samples (default: 10)
- `--alpha`: CVaR risk level; optimizes worst α fraction (default: 0.3 = worst 30%)
- `--n_w`: Environment samples per iteration (default: 15)
- `--env_file`: Pre-extracted environment features JSON

### Using Optimized Parameters

The best parameters found in the paper are provided in `configs/default_params.json`. To evaluate with these parameters:

```python
from src.full_pipeline import detect_with_full_pipeline
from src.yolo_detector import YOLODetector
import json, cv2

# Load optimized parameters
with open("configs/default_params.json") as f:
    config = json.load(f)

params = {k: v for k, v in config["parameters"].items() 
          if k.startswith("edge") or k.startswith("sim") or k.startswith("pixel")}
ransac_weights = (config["parameters"]["ransac_weight_q"], 
                  config["parameters"]["ransac_weight_qg"])

# Detect
yolo = YOLODetector("models/yolo_best.pt")
image = cv2.imread("test_image.jpg")
coords = detect_with_full_pipeline(image, params, yolo, ransac_weights)
```

## Dataset

The welding images used in this study are proprietary to Samsung Heavy Industries and cannot be publicly distributed. Representative samples are shown in the paper.

**Data format for custom datasets:**

Ground truth JSON structure:
```json
{
  "image_name": {
    "coordinates": {
      "longi_left_lower_x": 100, "longi_left_lower_y": 400,
      "longi_left_upper_x": 105, "longi_left_upper_y": 50,
      "longi_right_lower_x": 300, "longi_right_lower_y": 400,
      "longi_right_upper_x": 295, "longi_right_upper_y": 50,
      "collar_left_lower_x": 80, "collar_left_lower_y": 350,
      "collar_left_upper_x": 75, "collar_left_upper_y": 100
    }
  }
}
```

Environment features JSON (`environment_top4.json`) can be generated using:
```bash
python src/environment_independent.py data/images --output data/environment_top4.json
```

## Results

Optimization was run for 100 iterations with 600 training images. The best parameters were selected at iteration 85 based on training CVaR. Validation was performed on a separate 179-image set.

| Method | Mean | CVaR (α=0.3) |
|--------|------|--------------|
| Default (AirLine) | 0.744 | 0.626 |
| AirLine Model 1 only | 0.701 | 0.533 |
| AirLine Model 2 only | 0.704 | 0.521 |
| Multi-Model + Conv. RANSAC | — | 0.667 |
| **Multi-Model + Weighted RANSAC (Ours)** | **0.749** | **0.703** |

Training CVaR converged to 0.7745 over 85 BO iterations, representing a 33.5% improvement over initial Sobol samples.

## Citation

If you use this code, please cite:

```bibtex
@article{kim2025multimodel,
  title={Multi-Model Integrated Line Detection Robust to Environmental Variations 
         Using Bayesian Optimization},
  author={Kim, Jeong-Ho and Kim, Min-Jae and Lee, Chang-Ju and Ko, Eun-Seong 
          and Jung, Seung-Hwan and Jeon, Do-Hyung and Kim, Hyung-Jin 
          and Choi, Doo-Jin and Kim, Won-Suk},
  year={2026}
}
```

## Acknowledgments

- AirLine: [sair-lab/AirLine](https://github.com/sair-lab/AirLine) (BSD-3-Clause)
- DexiNed: [xavysp/DexiNed](https://github.com/xavysp/DexiNed) (MIT License)
- BoTorch: [pytorch/botorch](https://github.com/pytorch/botorch)

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.

Third-party components retain their original licenses (see `external/` directories).
