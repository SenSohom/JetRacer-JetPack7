#!/bin/bash
# JetRacer software setup for the JetPack 6.2 RC cars (rc4, rc5, rc6): Tamiya TBLE-02S ESC, and a Logitech USB
# webcam (rc5, rc6) or the IMX219 ribbon camera (rc4). Students use the JetRacer app (car-app/), not Jupyter.
#
#   git clone https://github.com/SenSohom/JetRacer-JetPack7 ~/JetRacer-JetPack7
#   bash ~/JetRacer-JetPack7/Tamiya-ESC02S/scripts/setup_jp6.sh
#
# Run it as the car's normal user (not with sudo). It asks for the sudo password once.
# It stops straight away on a JetPack 7 Jetson: use the main guide there.
# Safe to run again: finished steps are skipped or repeated harmlessly.
# It does NOT move the car. The ESC calibration (staff) and the drive tests come afterwards (see README).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HERE="$REPO/Tamiya-ESC02S/scripts"
SUDO=${SUDO:-sudo}          # automated runs can use SUDO="sudo -A" with SUDO_ASKPASS
CUDSS=0.7.1.4
TORCH=2.11.0
TORCHVISION=0.26.0
TORCH_INDEX=https://pypi.jetson-ai-lab.io/jp6/cu126

step() { echo; echo "=== $*"; }

release=$(head -1 /etc/nv_tegra_release)
case "$release" in
  "# R36 "*) echo "JetPack 6 detected: ${release#\# }" ;;
  "# R39 "*) echo "This Jetson runs JetPack 7 (${release#\# })."
             echo "These cars use the IMX219 camera: follow the main guide, $REPO/README.md."; exit 1 ;;
  *)         echo "Unknown Jetson software: $release"; exit 1 ;;
esac
if [ "$(id -u)" = 0 ]; then echo "Run this as the car's user, not with sudo."; exit 1; fi

step "1/7  System packages and JetPack libraries (about 2.4 GB download)"
$SUDO DEBIAN_FRONTEND=noninteractive apt-get update
$SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y python3-pip python3-venv python3-dev git i2c-tools v4l-utils
$SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y nvidia-jetpack
$SUDO usermod -aG i2c,gpio,video "$USER"

step "2/7  cuDSS $CUDSS (NVIDIA's JetPack 6 PyTorch builds need libcudss.so.0)"
if ldconfig -p | grep -q 'libcudss.so.0 '; then
  echo "already installed"
else
  tmp=$(mktemp -d); f=libcudss-linux-aarch64-${CUDSS}_cuda12-archive
  curl -fL --retry 3 -o "$tmp/$f.tar.xz" \
    "https://developer.download.nvidia.com/compute/cudss/redist/libcudss/linux-aarch64/$f.tar.xz"
  tar -xf "$tmp/$f.tar.xz" -C "$tmp"
  $SUDO mkdir -p /usr/local/cudss-$CUDSS
  $SUDO cp -a "$tmp/$f/lib" "$tmp/$f/include" /usr/local/cudss-$CUDSS/
  echo /usr/local/cudss-$CUDSS/lib | $SUDO tee /etc/ld.so.conf.d/cudss.conf >/dev/null
  $SUDO ldconfig
  rm -rf "$tmp"
fi

step "3/7  Python environment ~/jr"
echo "numpy<2" > ~/jr-constraints.txt       # NVIDIA's OpenCV 4.8 is built against numpy 1.x
export PIP_CONSTRAINT=~/jr-constraints.txt PIP_DEFAULT_TIMEOUT=120
[ -d ~/jr ] || python3 -m venv --system-site-packages ~/jr
source ~/jr/bin/activate
pip install --upgrade pip
# Ubuntu 22.04's setuptools 59 can't do editable installs, and newer setuptools needs a newer packaging
pip install "setuptools>=64" wheel "packaging>=24.2"
pip install adafruit-blinka==9.2.0 adafruit-circuitpython-servokit==1.3.24 traitlets

step "4/7  JetRacer code, JetPack patch and steering direction"
[ -d ~/jetracer ] || git clone https://github.com/NVIDIA-AI-IOT/jetracer ~/jetracer
pip install --no-build-isolation -e ~/jetracer
python3 "$REPO/scripts/jetracer_jp7_patch.py" ~/jetracer
# The RC cars' steering servo turns the other way than the original JetRacer's (rc4, rc5 and rc6 all did):
# positive steering must turn right, as the app and the lane model expect. Check A = left / D = right in the app.
sed -i 's/steering_gain = traitlets.Float(default_value=-0.65)/steering_gain = traitlets.Float(default_value=0.65)  # RC cars: the servo turns the other way/' \
  ~/jetracer/jetracer/nvidia_racecar.py
grep -o "steering_gain = traitlets.Float(default_value=[-0-9.]*)" ~/jetracer/jetracer/nvidia_racecar.py

step "5/7  PyTorch $TORCH for JetPack 6 (CUDA 12.6)"
pip install "torch==$TORCH" "torchvision==$TORCHVISION" --index-url "$TORCH_INDEX"

step "6/7  JetRacer app (jetracer-car) instead of Jupyter"
if systemctl list-unit-files jetracer-jupyter.service 2>/dev/null | grep -q jetracer-jupyter; then
  $SUDO systemctl disable --now jetracer-jupyter.service   # from an older version of this script
  $SUDO rm -f /etc/systemd/system/jetracer-jupyter.service
  $SUDO systemctl daemon-reload
  echo "old Jupyter Lab service removed"
fi
bash "$REPO/car-app/install.sh"      # jetracer-command, pretrained weights, camera and servo-driver checks

step "7/7  GPU check (nothing moves)"
python - <<'EOF'
import time, torch, torchvision
print("PyTorch", torch.__version__, "CUDA", torch.cuda.is_available(), torch.cuda.get_device_name(0))
m = torchvision.models.resnet18(weights=None); m.fc = torch.nn.Linear(512, 2); m = m.cuda().eval().half()
d = torch.zeros((1, 3, 224, 224)).cuda().half()
with torch.no_grad():
    m(d); torch.cuda.synchronize(); t0 = time.time()
    for _ in range(100): out = m(d)
    torch.cuda.synchronize()
print(f"GPU check: {100 / (time.time() - t0):.0f} FPS (rc5: 105), finite: {bool(torch.isfinite(out).all())}")
EOF
python -c "from adafruit_platformdetect import Detector; print('Board:', Detector().board.id)" 2>&1 | grep Board || true

echo
echo "Done. Next (see Tamiya-ESC02S/README.md): log out and back in once for the new groups, have staff"
echo "calibrate the ESC (section 5), then run the drive tests (section 6) with the wheels off the ground."
