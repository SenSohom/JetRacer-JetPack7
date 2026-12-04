<div align="center">

# 🏎️ RC cars rc4, rc5, rc6: Tamiya TBLE-02S (JetPack 6.2)

**JetRacer setup for the RC cars (rc4, rc5, rc6): Jetson on JetPack 6.2, Tamiya TBLE-02S ESC, Logitech USB webcam or IMX219**

[![JetPack](https://img.shields.io/badge/JetPack-6.2-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/embedded/jetpack)
[![CUDA](https://img.shields.io/badge/CUDA-12.6-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Ubuntu](https://img.shields.io/badge/Ubuntu-22.04-E95420?logo=ubuntu&logoColor=white)](https://ubuntu.com)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11.0-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![ESC](https://img.shields.io/badge/ESC-Tamiya%20TBLE--02S-0055A4)](#5-tamiya-tble-02s-esc-calibration-staff-only)

[Which car?](#0-which-car-is-this) · [Quick setup](#2-quick-setup) · [Webcam](#4-usb-webcam) · [ESC calibration](#5-tamiya-tble-02s-esc-calibration-staff-only) · [Drive tests](#6-drive-tests) · [Troubleshooting](#7-troubleshooting) · [Checklist](#8-per-car-checklist)

</div>

---

Most of the [main guide](../README.md) applies to these cars unchanged: the wiring and the servo driver channels. Students use the **JetRacer app** ([`car-app/`](../car-app/)), which the setup script installs; there is no Jupyter. This folder covers only what's different:

- 🧩 **JetPack 6.2** instead of 7.2.1. PyTorch, OpenCV and the Python environment are installed differently.
- 📷 **Logitech Brio 105 USB webcam** on rc5 and rc6; rc4 has the IMX219 ribbon camera like the ECE cars. The app finds either.
- 🔄 **Steering servo turns the other way**: the setup script sets `steering_gain` to **+0.65** (all three cars needed it).
- ⚡ **Tamiya TBLE-02S ESC** with a brushed motor. It has to be calibrated to the Jetson once, by staff, before the car is used.

> [!IMPORTANT]
> **Students never need [section 5](#5-tamiya-tble-02s-esc-calibration-staff-only).** Staff calibrate the ESC before the car goes out. If a car ever drives at full speed when it should be stopped, **switch the ESC off** and tell your instructor.

## Contents

0. [Which car is this?](#0-which-car-is-this)
1. [What's different from the main guide](#1-whats-different-from-the-main-guide)
2. [Quick setup](#2-quick-setup)
3. [Step by step (what the script does)](#3-step-by-step-what-the-script-does)
4. [USB webcam](#4-usb-webcam)
5. [Tamiya TBLE-02S ESC calibration (staff only)](#5-tamiya-tble-02s-esc-calibration-staff-only)
6. [Drive tests](#6-drive-tests)
7. [Troubleshooting](#7-troubleshooting)
8. [Per-car checklist](#8-per-car-checklist)
9. [Scripts in this folder](#9-scripts-in-this-folder)
10. [Tested configuration](#10-tested-configuration)
11. [References](#11-references)

## 0. Which car is this?

Connect over USB as in the main guide ([section 4](../README.md#4-first-connection-to-the-jetson)) and run:

```bash
head -1 /etc/nv_tegra_release
```

| Output | JetPack | Follow |
|---|---|---|
| `# R39 (release), REVISION: 2.1, ...` | 7.2.1 | The [main guide](../README.md) (IMX219 camera) |
| `# R36 (release), REVISION: 5.x, ...` | **6.2** | **This folder**: the RC cars, Tamiya TBLE-02S |

The setup script in [section 2](#2-quick-setup) checks this itself and stops on a JetPack 7 Jetson.

## 1. What's different from the main guide

| | Main guide (car #1) | These cars (tested on rc4, rc5, rc6) |
|---|---|---|
| **JetPack / L4T** | 7.2.1 / R39.2.1 | **6.2 / R36.5.2** (`nvidia-jetpack` 6.2.3) |
| **Ubuntu / Python** | 24.04 / 3.12 | 22.04 / 3.10 |
| **CUDA / cuDNN / TensorRT** | 13.2 / – / 10.16 | 12.6 / 9.3 / 10.3 |
| **PyTorch** | 2.14.1+cu132 from `download.pytorch.org` | **2.11.0** + torchvision 0.26.0 from NVIDIA's Jetson index `pypi.jetson-ai-lab.io/jp6/cu126`, plus **cuDSS 0.7.1** |
| **OpenCV** | Ubuntu `python3-opencv` 4.6 | NVIDIA's 4.8 (comes with `nvidia-jetpack`, GStreamer enabled). **Don't** install `python3-opencv`. |
| **Python environment** | `~/jr` | `~/jr` plus newer `setuptools` and `packaging`, and `numpy<2` |
| **Camera** | IMX219 on CAM0, 1280×720 @ 60 fps | **Logitech Brio 105** (USB 2.0), 640×360 @ 30 fps on rc5 and rc6; IMX219 on rc4 (60 fps) |
| **ESC** | Tamiya ESC, worked as-is | **Tamiya TBLE-02S**, brushed motor. Needs a High Point Setup with the Jetson (staff). |
| **Steering** | `steering_gain` −0.65 | **+0.65** (the servo turns the other way) |
| **Students use** | | The JetRacer app ([`car-app/`](../car-app/)): `jetracer-car` through an SSH tunnel |
| **Same as main guide** | | Wiring ([3.1](../README.md#31-jetson--servo-driver-pca9685), [3.2](../README.md#32-servo-driver--car)), JetRacer patch |

## 2. Quick setup

**Before you start:** wiring as in the main guide ([3.1](../README.md#31-jetson--servo-driver-pca9685), [3.2](../README.md#32-servo-driver--car)): steering servo on PCA9685 **ch0**, ESC on **ch1**. Webcam in a USB port (or the IMX219 on CAM0). Jetson online ([main guide 4](../README.md#4-first-connection-to-the-jetson)).

On the Jetson, as the car's normal user (not `sudo`):

```bash
git clone https://github.com/SenSohom/JetRacer-JetPack7 ~/JetRacer-JetPack7
bash ~/JetRacer-JetPack7/Tamiya-ESC02S/scripts/setup_jp6.sh
```

It asks for the sudo password once, downloads about 2.4 GB, and takes roughly 20–30 minutes. It doesn't move the car. It's safe to run again; finished steps are skipped.

<details>
<summary>Expected end of the output</summary>

```
=== 6/7  JetRacer app (jetracer-car) instead of Jupyter
== 1. Command: jetracer-car
== 2. Pretrained weights (downloaded once)
   ResNet-18 (ImageNet) and Faster R-CNN MobileNetV3-320 (COCO) are in ~/.cache/torch
== 3. Checks (nothing moves)
   PyTorch 2.11.0, CUDA True
   camera: USB camera (Brio 105)            (rc4: CSI camera)
   servo driver (PCA9685) found on I2C bus 7
...
=== 7/7  GPU check (nothing moves)
PyTorch 2.11.0 CUDA True Orin
GPU check: 108 FPS (rc5: 105), finite: True
Board: JETSON_ORIN_NANO
```

</details>

Then **log out and back in once** (new group memberships), have staff [calibrate the ESC](#5-tamiya-tble-02s-esc-calibration-staff-only), and run the [drive tests](#6-drive-tests). Give the car its name (`sudo hostnamectl set-hostname rc4` and the `127.0.1.1` line in `/etc/hosts`), so students can reach it as `rc4.local`.

## 3. Step by step (what the script does)

For reference, or if the script stops part-way. Each block matches one step of `setup_jp6.sh`.

<details>
<summary><b>3.1</b> System packages and JetPack libraries</summary>

```bash
sudo apt update
sudo apt install -y python3-pip python3-venv python3-dev git i2c-tools v4l-utils
sudo apt install -y nvidia-jetpack         # CUDA 12.6, cuDNN 9.3, TensorRT 10.3, NVIDIA OpenCV 4.8 (~2.4 GB)
sudo usermod -aG i2c,gpio,video $USER
```

</details>

<details>
<summary><b>3.2</b> cuDSS (needed by the JetPack 6 PyTorch builds)</summary>

NVIDIA's JetPack 6 PyTorch wheels link against `libcudss.so.0`, which JetPack doesn't include. Without it, `import torch` fails with `ImportError: libcudss.so.0: cannot open shared object file`.

Use NVIDIA's **Jetson** build (`linux-aarch64`):

```bash
V=0.7.1.4; F=libcudss-linux-aarch64-${V}_cuda12-archive
curl -fLO https://developer.download.nvidia.com/compute/cudss/redist/libcudss/linux-aarch64/$F.tar.xz
tar xf $F.tar.xz
sudo mkdir -p /usr/local/cudss-$V && sudo cp -a $F/lib $F/include /usr/local/cudss-$V/
echo /usr/local/cudss-$V/lib | sudo tee /etc/ld.so.conf.d/cudss.conf
sudo ldconfig
```

> [!WARNING]
> Don't `pip install nvidia-cudss-cu12`. It's the build for server-class ARM GPUs, its newest version ships `libcudss.so.1` (the wrong one), and it pulls in a second cuBLAS (12.9) that doesn't belong on a Jetson.

</details>

<details>
<summary><b>3.3</b> Python environment <code>~/jr</code></summary>

```bash
echo "numpy<2" > ~/jr-constraints.txt
export PIP_CONSTRAINT=~/jr-constraints.txt
python3 -m venv --system-site-packages ~/jr
source ~/jr/bin/activate
pip install --upgrade pip
pip install "setuptools>=64" wheel "packaging>=24.2"
pip install --default-timeout=120 adafruit-blinka==9.2.0 adafruit-circuitpython-servokit==1.3.24 traitlets
```

Why the extras:
- **`numpy<2`**: NVIDIA's OpenCV 4.8 is built against numpy 1.x, so numpy 2 breaks `import cv2`.
- **`setuptools>=64`**: Ubuntu 22.04's setuptools 59 can't do editable installs (`pip install -e`). Error: *"missing the 'build_editable' hook"*.
- **`packaging>=24.2`**: the newer setuptools needs it. With Ubuntu's old one: *"canonicalize_version() got an unexpected keyword argument 'strip_trailing_zero'"*.

Keep `PIP_CONSTRAINT` set (or pass `-c ~/jr-constraints.txt`) whenever you `pip install` into `~/jr` later.

</details>

<details>
<summary><b>3.4</b> JetRacer code, patch and steering direction</summary>

```bash
git clone https://github.com/NVIDIA-AI-IOT/jetracer ~/jetracer
pip install --no-build-isolation -e ~/jetracer
python3 ~/JetRacer-JetPack7/scripts/jetracer_jp7_patch.py ~/jetracer                 # same patch as JetPack 7
sed -i 's/steering_gain = traitlets.Float(default_value=-0.65)/steering_gain = traitlets.Float(default_value=0.65)/' \
  ~/jetracer/jetracer/nvidia_racecar.py                                              # RC cars: servo turns the other way
```

The JetPack 7 patch works unchanged on JetPack 6. With `steering_gain` +0.65, positive steering turns right, as
the app and the lane model expect (A = left, D = right in the app).

</details>

<details>
<summary><b>3.5</b> PyTorch and the GPU check</summary>

```bash
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://pypi.jetson-ai-lab.io/jp6/cu126
```

> [!CAUTION]
> Don't use the main guide's `download.pytorch.org/whl/cu132` here. Those wheels need CUDA 13 (JetPack 7). Plain `pip install torch` installs a build that isn't made for the Jetson.

Run the GPU check from the [main guide 7.2](../README.md#72-pytorch). rc5: `2.11.0 True Orin (8, 7)`, **105–108 FPS**.

</details>

<details>
<summary><b>3.6</b> JetRacer app instead of Jupyter</summary>

```bash
bash ~/JetRacer-JetPack7/car-app/install.sh      # jetracer-car command, pretrained weights, checks
```

On a car set up with an older version of this script, the script also removes the old Jupyter Lab service. See
[`car-app/`](../car-app/README.md).

</details>

## 4. USB webcam

rc5 and rc6 use a **Logitech Brio 105** on a USB port instead of the IMX219 on CAM0 (rc4 has the IMX219: nothing to do, the app finds it). Nothing needs enabling with `jetson-io`; the webcam appears as `/dev/video0` (and `/dev/video1`, its metadata node).

### 4.1 Why 640×360 @ 30 fps

The Brio 105 is a **USB 2.0** camera. Over USB 2.0 it only sends uncompressed 1280×720 at 5 fps. **640×360 runs at 30 fps** and has the same 16:9 shape as the IMX219's 1280×720, so the 224×224 image the model uses is framed the same way. The app captures 640×360 from either camera.

```bash
v4l2-ctl --list-devices
v4l2-ctl -d /dev/video0 --list-formats-ext      # YUYV 640x360: 30 fps; YUYV 1280x720: 5 fps
```

### 4.2 Camera check

Start the app (`jetracer-car`) and look at the car card: the camera line shows `USB camera (Brio 105)` (or `CSI
camera` on rc4) with a green dot and about 30 fps (60 on rc4). `usb_camera_patch.py` only matters for the old
Jupyter notebooks.

> [!NOTE]
> - The webcam's colours and field of view differ from the IMX219's, so **datasets and trained models don't transfer between webcam and IMX219 cars**. Collect and train on the car that will drive.
> - The control loop runs at 30 Hz (camera-limited) instead of 60 Hz.
> - Only one program can use the camera at a time: run one `jetracer-car` per car.

## 5. Tamiya TBLE-02S ESC calibration (staff only)

> [!CAUTION]
> **Until this is done, the car can drive off at full speed as soon as the app or any test starts.** The JetRacer code sends "stop" (1500 µs) at startup, and an uncalibrated TBLE-02S may read that as full throttle. Do this with the **motor unplugged from the ESC** and the **wheels off the ground**.

### 5.1 Why it's needed

The TBLE-02S doesn't have a fixed stop point. In its **High Point Setup** it learns three points from whatever transmitter it's paired with, and keeps them:

| Point | Standard RC transmitter | Jetson (JetRacer) |
|---|---|---|
| Stop (neutral) | 1500 µs | `throttle = 0.0` → 1500 µs |
| Full throttle | 2000 µs | `throttle ≈ 0.83` → 2000 µs |
| Full brake / reverse | 1000 µs | `throttle ≈ −0.83` → 1000 µs |

If the ESC was set up with a different transmitter, its points don't match the Jetson's. What we saw on rc5's car:

| Symptom | Reason |
|---|---|
| Car runs **full speed forward at stop** (1500 µs) | The ESC's learned stop point is somewhere else |
| 0.5 throttle does almost nothing, or wheels start late | Same: 0.5 is near the ESC's learned stop |

Calibrating with the Jetson as the "transmitter" fixes it. Afterwards the JetRacer's throttle values mean the same as on the other cars (0.2 → 1615 µs, 0.3 → 1679 µs), with no code changes. The setting is stored in this ESC only.

### 5.2 Check the motor and the wiring first

| Motor | Wires | ESC motor mode | Connect |
|---|---|---|---|
| **Brushed** (stock TT-02 motor) | **2** | **Brushed** | ESC **blue** → motor **−**, **yellow** → motor **+**, **orange** unused (insulate it) |
| Brushless, sensored | 3 + flat sensor cable | Brushless | Blue / yellow / orange to the motor, plus the sensor cable |

> [!WARNING]
> The manual says never to run a brushed motor with the ESC in brushless mode, or the reverse. In the wrong mode the ESC blinks red and won't drive the motor.

ESC signal lead → PCA9685 **ch1**, signal wire on the PWM row (main guide [3.2](../README.md#32-servo-driver--car)).

### 5.3 The set button: two ways in

The **way you press the set button** decides which menu opens. Mixing these up was our biggest time sink:

| How | Release when the LED shows | Menu |
|---|---|---|
| **ESC already on**, then press and **hold** set | **red** (after red → green → orange → red) | ✅ **High Point Setup** (5.5) |
| Hold set **while switching the ESC on** | red | Reverse on/off. *Each entry flips it.* |
| Hold set **while switching the ESC on** | green | Low-voltage protection on/off. *Each entry flips it.* |
| Hold set **while switching the ESC on** | orange | Motor mode (brushed/brushless), see 5.4 |

If you end up in the wrong menu, **switch the ESC off without pressing set**. The reverse and low-voltage menus flip their setting on entry, so if you entered one by mistake, enter it once more to flip it back.

### 5.4 Set brushed mode (only if needed)

Needed if the ESC blinks red and won't drive a 2-wire motor (wrong mode).

1. ESC off, **motor unplugged**, wheels off the ground. The Jetson sends stop: `~/jr/bin/python esc_pulse.py 1500`
2. Hold **set** and switch the ESC on. Release when the LED is **orange**. The LED now alternates **orange / green**.
3. Press **set** while it shows **green** (brushed). The LED now **blinks green**.
4. Press **set** once more to save.
5. Switch the ESC off.

> [!WARNING]
> Keep the motor **unplugged** here. As soon as brushed mode is saved, the ESC drives the motor using its **old** throttle points. On rc5's car that meant full speed forward at stop. Do the High Point Setup (5.5) next.

### 5.5 High Point Setup with the Jetson

**Guided (recommended):** the script sends each pulse and asks you to confirm the LED before going on. It cuts the signal if anything goes wrong.

```bash
cd ~/JetRacer-JetPack7/Tamiya-ESC02S/scripts
~/jr/bin/python esc_high_point_setup.py --dry-run     # optional: practice run, sends nothing
~/jr/bin/python esc_high_point_setup.py
```

**By hand:** the same steps with `esc_pulse.py` (it holds the pulse after it exits):

| Step | Jetson | You | LED must be |
|:---:|---|---|---|
| 0 | — | ESC **off**, **motor unplugged**, battery charged, wheels off the ground | — |
| 1 | `esc_pulse.py 1500` | Switch the ESC **on without touching set**. Wait ~3 s. **Then** press and **hold** set: red → green → orange → **red**. Release on that red. | **single red flash** |
| 2 | `esc_pulse.py 2000` | Press set **once** | **double red flash** |
| 3 | `esc_pulse.py 1000` | Press set **once** | **off** = saved |
| 4 | `esc_pulse.py 1500` | ESC off, **plug the motor in**, wheels up, ESC on | 2 green flashes (settings), then **off**; wheels **still** |

If the LED doesn't match at any step: switch the ESC off (nothing is saved) and start again from step 1. A low battery makes the ESC blink red and refuse setup, so charge it first.

> [!TIP]
> Two people make this easy: one at the keyboard, one at the ESC calling out **exactly** what the LED does ("single red flash", not "ok"). A wrong colour caught early saves a lot of time.

### 5.6 Emergency stop

```bash
~/jr/bin/python ~/JetRacer-JetPack7/Tamiya-ESC02S/scripts/esc_pulse.py off    # no pulses: the ESC stops
```

Or switch the ESC off. `pca_status.py` shows what the ESC is receiving right now.

## 6. Drive tests

**Wheels off the ground**, ESC on, after the ESC calibration.

```bash
cd ~/JetRacer-JetPack7/scripts
~/jr/bin/python manual_control_test.py throttle                  # stop 3 s, then 0.2 and 0.3 for 3 s each, then stop
~/jr/bin/python manual_control_test.py steering --seconds 15     # left/right sweep, starts LEFT

cd ~/JetRacer-JetPack7/Tamiya-ESC02S/scripts
~/jr/bin/python motor_test.py                                    # stop 3 s, then 0.5 for 27 s, then stop
```

| Check | Expected | If not |
|---|---|---|
| At stop | Wheels still, ESC LED off | Switch the ESC off, redo [5.5](#55-high-point-setup-with-the-jetson) |
| Throttle 0.2 / 0.3 / 0.5 | Wheels spin **forward** | Backwards: flip the sign of `throttle_gain` in `~/jetracer/jetracer/nvidia_racecar.py` |
| End of every test | Wheels stop | Switch the ESC off, then `esc_pulse.py off` |
| First steering swing | **Left** | Right: flip the sign of `steering_gain` |

Pulses measured on rc5 (same as car #1 in the [main guide 5.6](../README.md#56-values-measured-on-car-1)):

| Command | ch1 pulse |
|---|---|
| `throttle = 0.0` | 1498 µs |
| `throttle = 0.2` | 1615 µs |
| `throttle = 0.3` | 1679 µs |
| `throttle = 0.5` | 1796 µs |

## 7. Troubleshooting

<details>
<summary><b>⚡ TBLE-02S ESC</b></summary>

| Symptom | Cause | Fix |
|---|---|---|
| Car runs **full speed at stop** | ESC's learned throttle points don't match the Jetson | ESC off; staff redo [5.5](#55-high-point-setup-with-the-jetson) |
| LED **blinks red** right after power-on, nothing works | Low battery (low-voltage protection) | Charge the battery |
| LED blinks **fast red**, motor never spins | Motor mode doesn't match the motor (e.g. brushless mode with a 2-wire motor), or overload/overheating | Check [5.2](#52-check-the-motor-and-the-wiring-first); set brushed mode ([5.4](#54-set-brushed-mode-only-if-needed)); power-cycle the ESC |
| After pressing set, LED alternates **orange/green** | You're in the motor mode menu (held set while switching on, released on orange) | ESC off without pressing set, unless you meant to change the mode ([5.4](#54-set-brushed-mode-only-if-needed)) |
| After pressing set, LED **solid or blinking green** | A power-on menu, not High Point Setup | ESC off. For High Point Setup, switch on **first**, then hold set ([5.3](#53-the-set-button-two-ways-in)) |
| Two green flashes at power-on, then off | Normal: the ESC shows its settings | — |
| Steering doesn't move | ESC off or in protection (the servo is powered through the ESC) | Switch the ESC on; fix the LED state first |
| A turns right, D turns left in the app | `steering_gain` still −0.65 | Set it to +0.65 in `~/jetracer/jetracer/nvidia_racecar.py` ([3.4](#3-step-by-step-what-the-script-does)) |

</details>

<details>
<summary><b>🧩 JetPack 6 software</b></summary>

| Symptom | Cause | Fix |
|---|---|---|
| `ImportError: libcudss.so.0` on `import torch` | cuDSS missing | [3.2](#3-step-by-step-what-the-script-does) (Jetson build, not pip) |
| `missing the 'build_editable' hook` | Ubuntu 22.04's old setuptools | `pip install "setuptools>=64"` |
| `canonicalize_version() got an unexpected keyword argument 'strip_trailing_zero'` | Old system `packaging` with new setuptools | `pip install "packaging>=24.2"` |
| `import cv2` fails: `numpy.core.multiarray failed to import` | numpy 2 in `~/jr` | `pip install "numpy<2"` |
| `torch.cuda.is_available()` is `False` | Wrong PyTorch build (from PyPI or `cu132`) | Reinstall from the Jetson index ([3.5](#3-step-by-step-what-the-script-does)) |

</details>

<details>
<summary><b>📷 Webcam and USB</b></summary>

| Symptom | Cause | Fix |
|---|---|---|
| Red camera dot in the app: `camera not found` | Webcam unplugged, another program using it, or not `/dev/video0` | Plug it in; stop the other program; check `v4l2-ctl --list-devices` |
| Only ~5 fps | Capturing 1280×720 over USB 2.0 | Use 640×360 ([4.1](#41-why-640360--30-fps)) |
| Jetson's USB connection keeps dropping; laptop `dmesg`: `error -71` | Bad laptop USB port or cable | Use another USB port or a different USB-C data cable |

</details>

## 8. Per-car checklist

**🔧 Hardware**

- [ ] Jetson pins 1 / 3 / 5 / 6 → PCA9685 `VCC` / `SDA` / `SCL` / `GND` ([main 3.1](../README.md#31-jetson--servo-driver-pca9685))
- [ ] Steering servo → PCA9685 **ch0**, ESC → **ch1**
- [ ] Brushed motor: ESC **blue → −**, **yellow → +**, orange unused
- [ ] Logitech webcam in a USB port (rc4: IMX219 on CAM0)
- [ ] Jetson power 9–20 V; charged car battery to the ESC

**💻 Software**

- [ ] `head -1 /etc/nv_tegra_release` → **R36** (JetPack 6.2)
- [ ] `bash ~/JetRacer-JetPack7/Tamiya-ESC02S/scripts/setup_jp6.sh` finishes with all checks OK
- [ ] Logged out and back in once
- [ ] Hostname set to the car's name (`rc4.local` etc. resolves)
- [ ] Wi-Fi: the network the students' laptops use

**⚡ ESC (staff)**

- [ ] Motor mode = brushed for a 2-wire motor ([5.4](#54-set-brushed-mode-only-if-needed))
- [ ] High Point Setup done ([5.5](#55-high-point-setup-with-the-jetson)): at stop the wheels stay still and the LED is off

**🏎️ Drive tests** (wheels up)

- [ ] Throttle: forward at 0.2/0.3, stops at the end
- [ ] `motor_test.py`: forward at 0.5 for 27 s, stops at the end
- [ ] Steering: first swing left
- [ ] In the app (`jetracer-car` through `ssh -L 8765:localhost:8765`): W forward, **A left, D right**, a short Collect → Train → Self-Drive
- [ ] Test data deleted afterwards (`~/jetracer/notebooks` empty except `car_app_settings.json`)

## 9. Scripts in this folder

| Script | Use | Moves the car? |
|---|---|:---:|
| [`scripts/setup_jp6.sh`](scripts/setup_jp6.sh) | Complete software setup on a JetPack 6.2 Jetson (stops on JetPack 7) | No |
| [`scripts/usb_camera_patch.py`](scripts/usb_camera_patch.py) | Old Jupyter notebooks only: switches them to the USB webcam | No |
| [`scripts/esc_high_point_setup.py`](scripts/esc_high_point_setup.py) | Guided ESC calibration (staff); `--dry-run` to practise | ESC signal only, motor unplugged |
| [`scripts/esc_pulse.py`](scripts/esc_pulse.py) | Hold the ESC signal at a pulse (`1500`, `2000`, `1000`) or cut it (`off`) | Yes, if the motor is connected |
| [`scripts/pca_status.py`](scripts/pca_status.py) | Show what the servo driver is sending right now (read-only) | No |
| [`scripts/motor_test.py`](scripts/motor_test.py) | Constant throttle test: stop 3 s, then 0.5 (or a value up to 0.6) for 27 s, then stop | Yes (wheels up) |

All Python scripts run with `~/jr/bin/python` on the Jetson.

## 10. Tested configuration

Car **rc5**, December 2026 (rc4 and rc6 the same; rc4 with the IMX219 at 60 fps):

| Item | Version / result |
|---|---|
| Jetson | Orin Nano Engineering Reference Developer Kit Super, 25 W mode |
| JetPack / L4T | 6.2 (`nvidia-jetpack` 6.2.3) / R36.5.2, Ubuntu 22.04.5 |
| Python / CUDA / cuDNN / TensorRT | 3.10.12 / 12.6 / 9.3.0 / 10.3.0 |
| PyTorch / torchvision / cuDSS | 2.11.0 / 0.26.0 / 0.7.1.4 |
| OpenCV / numpy | 4.8.0 (GStreamer 1.20.3) / 1.21.5 |
| Blinka / ServoKit / Jetson.GPIO | 9.2.0 / 1.3.24 / 2.1.9 |
| Camera | Logitech Brio 105, USB 2.0, 640×360 YUYV @ 30 fps |
| ESC / motor | Tamiya TBLE-02S, brushed (2-wire) motor |
| **GPU check** | ResNet-18 FP16: **105–108 FPS** |
| **Webcam** | **29.9 FPS** at 224×224 |
| **JetRacer app** | rc4, rc5, rc6: drive, collect, train (40 images × 3 epochs in 3 s), self-drive |

## 11. References

- 📘 Tamiya TBLE-02S manual (item 45057): [full manual](https://www.manualslib.com/manual/3987729/Tamiya-Tble-025.html) · [quick start](https://www.manualslib.com/manual/4212575/Tamiya-Tble-025.html)
- 🔥 NVIDIA's PyTorch wheels for JetPack 6: <https://pypi.jetson-ai-lab.io/jp6/cu126>
- 🧮 NVIDIA cuDSS downloads (Jetson build: `linux-aarch64`): <https://developer.download.nvidia.com/compute/cudss/redist/libcudss/>
- 📷 JetCam (`USBCamera`): <https://github.com/NVIDIA-AI-IOT/jetcam>
- 🏎️ Main guide for JetPack 7: [../README.md](../README.md)
