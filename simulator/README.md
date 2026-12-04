# JetRacer Simulator

> [!NOTE]
> This folder is the simulator's source as it runs on the course's DGX Spark computers (December 2026). The ready-made student packages, their build script (`tools/build_bundle.py`) and the Windows/macOS setup scripts mentioned below are not part of this repository. How the simulator and the car app fit together: [SOFTWARE_OVERVIEW.md](../SOFTWARE_OVERVIEW.md).

Practise the JetRacer road-following workflow without a car or a track: **collect images, train the model,
and watch it drive**, all in a simulator. Then run the same notebooks on the real JetRacer.

It is built on the **RoboRacer (F1TENTH) gym** (`f1tenth_gym`, vendored in `third_party/`). Its vehicle dynamics,
collisions, lap timing, Frenet track coordinates, maps and multi-car racing are unchanged. The gym's lidar
is replaced by a **simulated CSI camera** (the JetRacer's IMX219).

| | What is simulated |
|---|---|
| Car | Tamiya TT-02 (0.257 m wheelbase, about 24° steering lock) on the F1TENTH single-track dynamics model |
| Wiring | PCA9685 channel 0: steering servo; channel 1: ESC, as on the real car |
| ESC | Tamiya TBLE-02S behaviour: dead band, low throttle can't move the car, half-power reverse, **reverse only after brake → neutral → reverse** |
| Camera | 224×224 BGR at 60 fps: wide-angle lens with barrel distortion, the IMX219's purple tint, sensor noise and blur, the car's bumper in view. Lighting, colours and textures vary randomly so models don't overfit one look |
| Track | White walls with dark tape along their base, a shiny speckled floor with ceiling-light glare, and the room behind the walls. Optional dashed or solid centre line |
| Walls | Bumper contact: the car stops at a wall and can back or steer away (the drive loop's reverse recovery works) |
| Faults (optional) | Camera stalls and I²C errors, to practise robust code |

## Students: start here

Follow **[STUDENT_SETUP.md](STUDENT_SETUP.md)**: download the ready-made package, unzip it, and double-click
**Start JetRacer Simulator**. Python and every library are inside, so there is nothing to install.

## Instructors: building and sharing the packages

```bash
python tools/build_bundle.py --platform windows   # -> ../dist/JetRacerSim-Windows.zip  (~3 GB)
python tools/build_bundle.py --platform linux     # -> ../dist/JetRacerSim-Linux.tar.gz
```

Each package contains a portable Python 3.12 ([python-build-standalone](https://github.com/astral-sh/python-build-standalone)),
PyTorch with CUDA 12.8, every library, the simulator with ready-made tracks, and the ResNet-18/34/50/101/152 starting weights,
so students need no install and no internet. The Windows package is built from Windows binaries on any OS.
Students' images and models are never included.

1. **Pilot it on one student-type Windows laptop** before the class.
2. Put the ZIP on your course page (Canvas, Google Drive, OneDrive) with `STUDENT_SETUP.md`.
3. **Collect work:** students hand in `notebooks/road_following_model.pth` (and their image folders), plus a
   screenshot of the Self-Drive stats (laps, best lap, wall hits).

For Macs, or as a fallback, `setup_windows.bat` / `setup_mac_linux.sh` install everything into a Miniforge
environment instead.

## ARM64 / NVIDIA DGX Spark, used over SSH

The bundled `python/` folder is x86-64 only. On ARM64 Linux (DGX Spark / GB10, CUDA 13 driver) run once:

```bash
./setup-arm64.sh        # makes .venv/ with PyTorch cu130 + requirements.txt, then runs tools/check_install.py
```

All launch scripts (`start-jetracer-simulator.sh`, `check-my-laptop.sh`, `open-notebooks.sh`) then use `.venv/`
automatically (see `tools/pick_python.sh`). Over SSH they don't try to open a browser on the server; they print the
tunnel command instead:

```bash
./start-jetracer-simulator.sh                       # on the DGX (listens on 127.0.0.1:8765 only)
ssh -N -L 8765:localhost:8765 <user>@<dgx-address>  # on your own computer, then open http://localhost:8765
```

JupyterLab works the same way on port 8888 (`./open-notebooks.sh`, then open the printed `?token=` link).
`--host 0.0.0.0` exposes the simulator to the whole network instead; it has no password, so prefer the tunnel.

**Several users at once:** from a shared read-only install (e.g. `/home/share/jetracer-sim`) each user's work goes to
`~/jetracer/notebooks`; accounts `finalproject-groupNN` get fixed ports 8700+NN (simulator) and 8800+NN (JupyterLab).
A launcher only reattaches to a simulator owned by the same user. See `FINAL_PROJECT_STUDENTS.md`.

## Manual install (any OS)

1. Install [Miniforge](https://github.com/conda-forge/miniforge) (or Anaconda), then open a terminal (on Windows: *Miniforge Prompt*).
2. In the `jetracer-sim` folder:

```bash
conda create -n jetracer-sim python=3.12 -y
conda activate jetracer-sim
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python start_simulator.py
```

Check the GPU with `python -c "import torch; print(torch.cuda.is_available())"`; it should print `True`.
The first time you train a network, PyTorch downloads its ImageNet weights (45–240 MB; `tools/check_install.py` fetches all five).

## Using the simulator

```bash
conda activate jetracer-sim
python start_simulator.py          # opens http://localhost:8765 in your browser
```

The app walks through four steps, plus an obstacle challenge (switch with the tabs at the top or the keys `1`–`5`;
`?` shows every shortcut):

| Step | What you do |
|---|---|
| **1 · Drive** | Drive with the arrow keys or W A S D. Get a feel for steering, speed and how the ESC brakes before it reverses |
| **2 · Collect** | **Click the camera where the car should go**: the lane centre about 1 m ahead. The car moves forward after each click. Use `R` (random spot) and `F` (recovery spot), or click the map, to cover the whole track. Aim for about 200 images, a third of them recovery shots. The map shows where you have collected |
| **3 · Train** | One click. The loss chart should end below the dashed 0.02 line. Pick the network (ResNet-18, 34, 50, 101 or 152) and open **Hyperparameters** to change everything else (see below). **Training runs** lists every run's settings, losses and best lap |
| **4 · Self‑Drive** | Start and watch your model drive: its target on the camera, laps, lap times, wall hits. Tune speed, steering strength and smoothness live. *Challenge mode* adds real-car problems (camera stalls, I²C glitches) |
| **5 · Obstacles** | Cones, boxes and barrels at random spots. The road-following model (trained in steps 2–3 on the *empty* track) keeps the lane; an object detector trained here finds the obstacles, and the car steers around them on the free side. See [Obstacles tab](#obstacles-tab) |

Images and the model are saved in `notebooks/` in exactly the JetRacer format (`road_following_A/apex/…jpg`,
`road_following_model.pth`), so they work with the notebooks below and on the real car.

## The code (Jupyter notebooks)

The same steps as code, identical to the real car's notebooks except for the car and camera imports.
Open them with `jupyter lab notebooks` once students are comfortable with the app.

| Notebook | What you do |
|---|---|
| `01_basic_motion.ipynb` | Steer and drive with code and the keyboard. Learn the gains, the offset and how the ESC brakes and reverses |
| `02_interactive_regression.ipynb` | Move the car around the track with the **Move the car** buttons and **click where it should go** (the lane centre about 1 m ahead). Collect 150–200 images, a third of them recovery shots, and train. The model saves automatically |
| `03_road_following.ipynb` | Drive with your model: camera view with the predicted target, top-down map, laps, lap times, wall contacts. The drive loop recovers from stalls and backs up off walls |

Run **one notebook at a time**: use *Kernel → Shut Down Kernel* before switching (as on the car, where only
one notebook can use the camera).

**Tips for a good model**
- Recovery shots matter most: the car near a wall or angled badly, clicked back toward the lane centre.
- Press `new lighting` every 20 or so clicks.
- Loss below about 0.02 after 25 epochs. If the car misses a corner, add 15–20 images there and train again.
- `world.summary()` scores a run: laps, best lap, wall contacts, mean distance from the lane centre.

## Moving to the real JetRacer

Only these lines differ; the training and driving code is the same.

| Simulator | Real JetRacer |
|---|---|
| `from jetracer_sim import SimRacecar as NvidiaRacecar` | `from jetracer.nvidia_racecar import NvidiaRacecar` |
| `from jetracer_sim import SimCamera as CSICamera` | `from jetcam.csi_camera import CSICamera` |
| `from jetracer_sim import bgr8_to_jpeg` | `from jetcam.utils import bgr8_to_jpeg` |
| `world = SimWorld.shared(...)`, map and placement widgets | (none: you are the world) |

A model trained in the simulator is a starting point, not a finished real-track model. Real floors, lighting
and tape look different, so **collect real images on the real track** and train again. The skills transfer:
where to click, recovery shots, gains, smoothing and the recovery logic.

## Training options (Train tab)

The defaults are the car notebook's recipe: ResNet-18 from ImageNet weights, Adam (learning rate 0.001), batch 8,
mean squared error, colour jitter 0.2 and mirroring. Students can change:

| Group | Settings |
|---|---|
| Network | ResNet-18 / 34 / 50 / 101 / 152 · start from ImageNet weights or from scratch · layers to train (all, blocks 2–4, 3–4, 4, or only the output layer) · dropout |
| Optimizer | Adam, AdamW, SGD or RMSprop · learning rate · momentum (SGD, RMSprop) · weight decay · schedule (constant, step, cosine, one-cycle) · batch size · epochs |
| Loss and validation | mean squared error, mean absolute error or Huber · validation share (0–30 %) · keep the epoch with the lowest validation error |
| Augmentation | mirroring · brightness, contrast, saturation and hue jitter |
| Speed | mixed precision (float16 on the GPU) |

Self-Drive adds **Slow down in corners** and a speed range up to 1.0, shows the model's time per image, and credits each
self-driven lap to the training run that made the model. Laps are timed from where Start is pressed.

Every model is saved as plain torchvision weights (`fc = Linear(in_features, 2)`, no extra keys), so the car can load
it. `03_road_following.ipynb` picks the matching ResNet from the file. On the car, replace the model-loading cell with
that one for networks other than ResNet-18. `tools/benchmark_networks.py` measures each network's speed (run it on
the Jetson to see what the real car can keep up with).

Files in the workspace: `road_following_model.json` (how the current model was trained),
`road_following_runs.jsonl` (all runs), `road_following_settings.json` (the form).

## Obstacles tab

Steps 1–4 always use the empty track, so the road-following model never sees an obstacle. Tab 5 adds them, and the
students do the rest themselves, in the UI:

| Sub-step | What the students do |
|---|---|
| **1 Course** | Choose how many obstacle spots, the patterns and the kinds (cone, box, barrel); new layout on `N` or every lap. Patterns: **single** (one obstacle across the lane centre), **gap** (a row across the road with one gap the car fits through, on a random side), **chicane** (two rows 2.5–3.5 m apart, gaps on opposite sides); optionally also in gentle bends (singles toward the inside, gaps to the outside, where lane followers cut corners). All block the lane centre, so lane following alone hits them |
| **2 Photos** | Move the car (map, `W A S D Q E`, `O` = a spot in front of an obstacle) and click the camera to take pictures. The simulator draws the boxes (exact, from the renderer's per-pixel object ids; obstacles under 8 px tall, beyond about 3 m, are left out). 448 × 252 frames (16:9, like the camera's 1280 × 720 capture; the lane model keeps its 224 × 224). Aim: 200–300 |
| **3 Detector** | Fine-tune a COCO-pretrained torchvision detector: Faster R-CNN MobileNetV3-320 (default, 20 epochs ≈ 45 s, ~5 ms per image) or SSDlite MobileNetV3 (~3 ms, ~30 epochs). Reports mAP@0.5 on held-back pictures |
| **4 Teach** | With obstacles ahead, click the floor where the car should drive (like step 2), through the whole manoeuvre. Optional guide (a good spot from the simulator) and live preview of the trained model. **Train avoidance** fits the avoidance model (about a minute) and reports how often it agrees with clicks it didn't train on |
| **5 Drive** | *Lane model only* (the baseline: it hits the first obstacle) or *+ detector + avoidance*. Counts spots passed and hit; sliders for speed, when to start avoiding, speed while avoiding, detector confidence; Back to start |

How the taught avoidance works (`jetracer_sim/avoidance.py`): each click is saved with both camera frames. Training
runs the student's detector and lane model on those frames, projects every box's bottom corners onto the floor (camera
geometry) and builds a free-space profile across the road: 32 strips of 10 cm, for the nearest row of obstacles, the
obstacles further ahead, and outside the lane (lane centre from the lane model ± lane width). A small network learns
which strip the student would drive through, as a choice between strips (an average of "left of it" and "right of it"
would be the obstacle itself), with mirrored and sideways-shifted copies of each click. While driving: when an
obstacle is closer than *Start avoiding at*, the network picks the strip (keeping to the side it chose), pure pursuit
steers there (never aiming more than 35° to the side); once the obstacles are out of view, the car goes straight on a
little and hands the steering back to the lane model. The network never sees the image, only the detector's boxes,
so it works wherever the obstacles are.

Tested on IROS 2026 with a simulated student (ResNet-18 lane model trained on the empty track, 300 pictures,
250 clicks from the guide, throttle 0.35, 200 s per run): the lane model alone hit the first obstacle spot and stayed
stuck there. With detector + taught avoidance, over five random layouts (also in bends):

| Pattern | Passed | Hit |
|---|---|---|
| Single | 12 | 0 |
| Gap | 11 | 1 |
| Chicane | 9 | 4 |
| All | 32 (86 %) | 5 |

with 1–6 light wall touches per 200 s run. Chicanes are the hard part: more clicks around them and a lower speed
help. Real students' clicks will be less consistent than the guide's.

One group alone gets about 40 frames per second (both camera views, lane model and detector); with six groups
driving around obstacles on one DGX Spark at the same moment, about 7 each, so keep the speed at 0.35 or below then.
The practice tracks are narrow with short straights and hold only 1–3 spots; IROS 2026 (the default) holds up to 30.

Files in the workspace: `obstacle_detection/` (pictures + `labels.jsonl`), `obstacle_detector.pth` / `.json`,
`obstacle_avoidance/` (clicks: both frames + `examples.jsonl`), `obstacle_avoidance.pth` / `.json`,
`obstacle_settings.json`.

## Tracks

**`'iros2026'`** (the default in the app and the notebooks): the IROS 2026 RoboRacer race track at real size
(51.8 × 31.5 m, 209 m lap, 1.6–3.5 m lane, hairpins down to 0.76 m radius). Simpler practice tracks:
`'rectangle'` (5.0 × 3.6 m room-style circuit, 0.8 m lane), `'oval'` and `'l_shape'` (includes a right turn).
Pick the track in the app's menu, or `python start_simulator.py --track rectangle`.

**Add a race map** (any F1TENTH/ROS map: YAML plus an image of the walls). The importer removes grid dots and specks,
keeps the enclosed lane, computes the centerline (counter-clockwise, starting on the longest straight) and writes
the simulator's track files:

```python
from jetracer_sim.tracks import import_map
import_map('mytrack', 'path/to/mytrack.yaml')                 # reverse=True for clockwise, scale=0.5 to shrink
world = SimWorld.shared(track='jetracer_sim/track_files/mytrack/mytrack')
```

To list it in the app's menu, add it to `IMPORTED_TRACKS` in `jetracer_sim/tracks.py` (as `iros2026` is).

```python
world = SimWorld.shared(track='oval')
world = SimWorld.shared(track='Spielberg')          # any F1TENTH race track (downloaded by the gym)
world = SimWorld.shared(track='path/to/mymap')      # your own F1TENTH map: mymap_map.yaml, image, mymap_centerline.csv
```

Make a new track from a centerline:

```python
from jetracer_sim.tracks import fillet, write_track
centerline = fillet([(0, 0), (5, 0), (5, 3), (0, 3)], radius=0.9)     # counter-clockwise corners, rounded
write_track('big_rect', centerline, lane_width=0.9, outer_box=True)  # -> jetracer_sim/track_files/big_rect/
world = SimWorld.shared(track='jetracer_sim/track_files/big_rect/big_rect')
```

Change the look with `TrackStyle` (wall height and colour, tape, centre line, glare) and the camera with
`CameraConfig` (field of view, mounting height and tilt, distortion, noise, randomisation):

```python
from jetracer_sim import SimWorld, TrackStyle, CameraConfig
world = SimWorld.shared(track='rectangle', style=TrackStyle(center_line='dashed', wall_height=0.2),
                        camera=CameraConfig(pitch_deg=25))
```

## More

- **Faults:** `world.faults.camera_freeze_rate = 0.1` (stalls per second) and `world.faults.i2c_error_rate = 0.01`.
- **Racing a bot:** `SimWorld.shared(track='rectangle', num_agents=2)`, then
  `from jetracer_sim.bots import CenterlineBot; CenterlineBot(world, agent=1)`. Other cars appear in the camera.
- **Gymnasium API** (reinforcement learning, custom controllers): `make_env()` returns the F1TENTH environment with
  `obs['agent_0']['image']` added. F1TENTH semantics are kept: the episode ends on a crash, the action is
  [steering angle, speed], and `keep_scan=True` keeps the lidar too. See `examples/gym_camera_demo.py`.

```python
from jetracer_sim import make_env
env = make_env('rectangle')
obs, info = env.reset()
obs, reward, done, truncated, info = env.step(np.array([[0.1, 1.0]]))   # steer 0.1 rad left, 1 m/s
image = obs['agent_0']['image']                                       # 224 x 224 x 3 BGR
```

## For instructors

- `python -m pytest`: physics, ESC, bumper, camera and gym API tests (about 10 s).
- `python tools/selftest_pipeline.py`: end-to-end check of the student workflow. It collects 300 images (labelled
  with the ideal click), trains, then runs `03_road_following.ipynb` in a real kernel and prints the lap summary.
  On an RTX 4060 laptop it completes 2 laps in 75 s.
- `python tools/build_notebooks.py`: regenerates the notebooks from the car's notebooks in
  `reference_car_notebooks/`. Update those when the car's notebooks change, so both stay identical.

## Credits

- [RoboRacer / F1TENTH gym](https://github.com/f1tenth/f1tenth_gym) (MIT), `dev-humble` branch, commit `bdaec14`,
  vendored in `third_party/f1tenth_gym`.
- [NVIDIA JetRacer](https://github.com/NVIDIA-AI-IOT/jetracer) notebooks, adapted for JetPack 7 in
  [JetRacer-JetPack7](https://github.com/SenSohom/JetRacer-JetPack7).
