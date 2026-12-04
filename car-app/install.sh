#!/usr/bin/env bash
# Install the JetRacer app for this car's account (run as that account, not with sudo):
#   - the jetracer-car command (~/.local/bin/jetracer-car -> this folder, so `git pull` updates it)
#   - the pretrained weights it starts from (ImageNet ResNet-18, COCO Faster R-CNN), so training works offline
#   - the students' folder ~/jetracer/notebooks
# With --remove-jupyter it also removes the Jupyter Lab service the notebooks used (asks for the sudo password)
# and moves the old notebooks to ~/jetracer/jupyter-notebooks.
#
#   bash car-app/install.sh [--remove-jupyter]
set -euo pipefail
HERE="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
PY="${JETRACER_PY:-$HOME/jr/bin/python}"
[ "$(id -u)" -ne 0 ] || { echo "Run this as the car's account, not with sudo." >&2; exit 1; }
[ -x "$PY" ] || { echo "No $PY: set the car up first (scripts/ in this repo)." >&2; exit 1; }

echo "== 1. Command: jetracer-car"
chmod +x "$HERE/jetracer-car"
mkdir -p "$HOME/.local/bin"
ln -sfn "$HERE/jetracer-car" "$HOME/.local/bin/jetracer-car"
mkdir -p "$HOME/jetracer/notebooks"

echo "== 2. Pretrained weights (downloaded once)"
"$PY" - <<'EOF'
import torchvision
torchvision.models.resnet18(weights="DEFAULT")
torchvision.models.detection.fasterrcnn_mobilenet_v3_large_320_fpn(weights="DEFAULT")
print("   ResNet-18 (ImageNet) and Faster R-CNN MobileNetV3-320 (COCO) are in ~/.cache/torch")
EOF

echo "== 3. Checks (nothing moves)"
PYTHONNOUSERSITE=1 "$PY" - "$HERE" <<'EOF'
import sys
sys.path.insert(0, sys.argv[1])
import torch
import jetracer_car.app.server  # noqa: F401  (all imports resolve)
from jetracer_car.hardware import camera_kind, camera_label
print(f"   PyTorch {torch.__version__}, CUDA {torch.cuda.is_available()}")
print(f"   camera: {camera_label(camera_kind())}")
EOF
i2c="$(/usr/sbin/i2cdetect -y -r 7 2>/dev/null || true)"   # (grep -q in a pipe + pipefail = false alarm)
if grep -q "^40: 40" <<<"$i2c"; then
  echo "   servo driver (PCA9685) found on I2C bus 7"
else
  echo "   WARNING: no servo driver at 0x40 on I2C bus 7: check the wiring"
fi

if [ "${1:-}" = "--remove-jupyter" ]; then
  echo "== 4. Remove the Jupyter Lab service"
  if systemctl list-unit-files jetracer-jupyter.service >/dev/null 2>&1 && \
     systemctl list-unit-files jetracer-jupyter.service | grep -q jetracer-jupyter; then
    sudo systemctl disable --now jetracer-jupyter.service
    sudo rm -f /etc/systemd/system/jetracer-jupyter.service
    sudo systemctl daemon-reload
    echo "   jetracer-jupyter removed"
  else
    echo "   no jetracer-jupyter service"
  fi
  shopt -s nullglob
  old=("$HOME"/jetracer/notebooks/*.ipynb "$HOME"/jetracer/notebooks/utils.py "$HOME"/jetracer/notebooks/xy_dataset.py)
  if [ ${#old[@]} -gt 0 ]; then
    mkdir -p "$HOME/jetracer/jupyter-notebooks"
    mv "${old[@]}" "$HOME/jetracer/jupyter-notebooks/"
    echo "   old notebooks moved to ~/jetracer/jupyter-notebooks"
  fi
fi

echo
echo "Done. Students start the app with: jetracer-car   (then open http://localhost:8765 through their SSH tunnel)"
