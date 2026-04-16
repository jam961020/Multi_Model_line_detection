#!/bin/bash
# Setup script for Multi-Model Line Detection
# Downloads external dependencies and verifies installation

set -e

echo "=========================================="
echo "Multi-Model Line Detection - Setup"
echo "=========================================="

# 1. Install Python dependencies
echo ""
echo "[1/3] Installing Python dependencies..."
pip install -r requirements.txt

# 2. Clone external repositories
echo ""
echo "[2/3] Cloning external dependencies..."

mkdir -p external

if [ ! -d "external/AirLine" ]; then
    echo "  Cloning AirLine (BSD-3-Clause)..."
    git clone https://github.com/sair-lab/AirLine.git external/AirLine
else
    echo "  AirLine already exists, skipping."
fi

if [ ! -d "external/DexiNed" ]; then
    echo "  Cloning DexiNed (MIT)..."
    git clone https://github.com/xavysp/DexiNed.git external/DexiNed
else
    echo "  DexiNed already exists, skipping."
fi

# 3. Verify
echo ""
echo "[3/3] Verifying installation..."
python -c "
import torch, botorch, gpytorch, cv2, numpy, scipy
print(f'  PyTorch:  {torch.__version__}')
print(f'  BoTorch:  {botorch.__version__}')
print(f'  GPyTorch: {gpytorch.__version__}')
print(f'  OpenCV:   {cv2.__version__}')
print(f'  NumPy:    {numpy.__version__}')
print(f'  SciPy:    {scipy.__version__}')
print()
print('  All dependencies OK!')
"

echo ""
echo "=========================================="
echo "Setup complete!"
echo ""
echo "Next steps:"
echo "  1. Place YOLO model at: models/yolo_best.pt"
echo "  2. Place dataset at:    data/images/ + data/ground_truth.json"
echo "  3. Generate env features: python src/environment_independent.py data/images"
echo "  4. Run optimization:     cd src && python optimization.py --help"
echo "=========================================="
