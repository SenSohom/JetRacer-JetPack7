#!/bin/bash
# JetRacer software setup for the JetPack 6.2 cars (Logitech USB webcam + Tamiya TBLE-02S ESC).
#
#   git clone https://github.com/SenSohom/JetRacer-JetPack7 ~/JetRacer-JetPack7
#   bash ~/JetRacer-JetPack7/Tamiya-ESC02S/scripts/setup_jp6.sh
#
# Run it as the car's normal user (not with sudo). It asks for the sudo password once.
# It stops straight away on a JetPack 7 Jetson: use the main guide there.
# Safe to run again: finished steps are skipped or repeated harmlessly.
# It does NOT move the car. Drive tests and the ESC calibration come afterwards (see README).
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

step "1/8  System packages and JetPack libraries (about 2.4 GB download)"
$SUDO DEBIAN_FRONTEND=noninteractive apt-get update
$SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y python3-pip python3-venv python3-dev git i2c-tools v4l-utils
$SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y nvidia-jetpack
$SUDO usermod -aG i2c,gpio,video "$USER"

step "2/8  cuDSS $CUDSS (NVIDIA's JetPack 6 PyTorch builds need libcudss.so.0)"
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

step "3/8  Python environment ~/jr"
echo "numpy<2" > ~/jr-constraints.txt       # NVIDIA's OpenCV 4.8 is built against numpy 1.x
export PIP_CONSTRAINT=~/jr-constraints.txt PIP_DEFAULT_TIMEOUT=120
[ -d ~/jr ] || python3 -m venv --system-site-packages ~/jr
source ~/jr/bin/activate
pip install --upgrade pip
# Ubuntu 22.04's setuptools 59 can't do editable installs, and newer setuptools needs a newer packaging
pip install "setuptools>=64" wheel "packaging>=24.2"
pip install adafruit-blinka==9.2.0 adafruit-circuitpython-servokit==1.3.24 traitlets

step "4/8  JetRacer code, JetPack patch and USB webcam patch"
[ -d ~/jetracer ] || git clone https://github.com/NVIDIA-AI-IOT/jetracer ~/jetracer
pip install --no-build-isolation -e ~/jetracer
python3 "$REPO/scripts/jetracer_jp7_patch.py" ~/jetracer
python3 "$HERE/usb_camera_patch.py" ~/jetracer

step "5/8  PyTorch $TORCH for JetPack 6 (CUDA 12.6)"
pip install "torch==$TORCH" "torchvision==$TORCHVISION" --index-url "$TORCH_INDEX"

step "6/8  JetCam, Jupyter Lab, click events"
[ -d ~/jetcam ] || git clone https://github.com/NVIDIA-AI-IOT/jetcam ~/jetcam
pip install --no-build-isolation -e ~/jetcam
pip install jupyterlab ipywidgets ipyevents

step "7/8  Jupyter Lab service on port 8888 (password: jetson)"
mkdir -p ~/.jupyter
HASH=$(python3 -c "from jupyter_server.auth import passwd; print(passwd('jetson'))")
cat > ~/.jupyter/jupyter_server_config.py <<EOF
c.ServerApp.ip = "0.0.0.0"
c.ServerApp.port = 8888
c.ServerApp.open_browser = False
c.ServerApp.root_dir = "$HOME"
c.PasswordIdentityProvider.hashed_password = "$HASH"
EOF
cat > /tmp/jetracer-jupyter.service <<EOF
[Unit]
Description=JetRacer Jupyter Lab
After=network.target

[Service]
User=$USER
WorkingDirectory=$HOME
Environment=PATH=$HOME/jr/bin:/usr/local/cuda/bin:/usr/bin:/bin:/usr/sbin
ExecStart=$HOME/jr/bin/jupyter lab
Restart=on-failure

[Install]
WantedBy=multi-user.target
EOF
$SUDO cp /tmp/jetracer-jupyter.service /etc/systemd/system/
$SUDO systemctl daemon-reload
$SUDO systemctl enable jetracer-jupyter
$SUDO systemctl restart jetracer-jupyter

step "8/8  Checks (nothing moves)"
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
/usr/sbin/i2cdetect -y -r 7 | grep -E '^(40|70):' || echo "Servo driver: NOT FOUND on I2C bus 7 (check wiring)"
python - <<'EOF' 2>&1 | grep -v -E 'WARN|GStreamer warning' || true
import time
from jetcam.usb_camera import USBCamera
try:
    camera = USBCamera(width=224, height=224, capture_width=640, capture_height=360, capture_fps=30, capture_device=0)
except Exception as e:
    print("Webcam: NOT WORKING:", e, "(plugged in? another notebook using it?)")
else:
    t0, n = time.time(), 0
    while time.time() - t0 < 3:
        camera.read(); n += 1
    print(f"Webcam: {camera.read().shape} at {n / (time.time() - t0):.0f} FPS (rc5: 30)")
    camera.cap.release()
EOF
echo "Jupyter: $(systemctl is-active jetracer-jupyter), open http://192.168.55.1:8888 (password jetson)"

echo
echo "Done. Next (see Tamiya-ESC02S/README.md): log out and back in once for the new groups,"
echo "then calibrate the ESC (staff, section 5) and run the drive tests (section 6) with the wheels off the ground."
