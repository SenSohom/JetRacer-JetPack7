# RoboRacer software: how it works

This repository holds the software behind the course's RoboRacer (JetRacer) cars. Students learn end-to-end
driving the same way in two places:

| | Where | Code |
|---|---|---|
| **JetRacer Simulator** | Students' laptops, or the course's shared DGX Spark computers | [`simulator/`](simulator/) |
| **JetRacer app** | The real cars (Jetson Orin Nano), opened in a browser on the student's laptop | [`car-app/`](car-app/) |
| Car setup guides | JetPack, camera, servo driver, ESC, per-car checklists (staff) | [`README.md`](README.md), [`Tamiya-ESC02S/`](Tamiya-ESC02S/) |

Both apps have **the same user interface and the same workflow**. Students practise in the simulator first, then
repeat everything on a real car on a real track. The car app was built from the simulator's code: the
simulated car and camera were replaced with the Jetson's camera and servo driver.

---

## 1. The workflow students follow

```mermaid
flowchart LR
  D[1 Drive<br/>W A S D] --> C[2 Collect<br/>click where to drive]
  C --> T[3 Train<br/>ResNet regression]
  T --> S[4 Self-Drive<br/>model steers]
  S --> O[5 Obstacles<br/>detector + taught avoidance]
```

1. **Drive.** The student drives the car with the keyboard to get a feel for the steering, the throttle and the ESC.
2. **Collect** (behaviour cloning by clicking). The student stops the car anywhere on the track and **clicks the
   camera image where the car should drive**, about 1 m ahead in the middle of the lane. Each click saves the
   224 × 224 image with the clicked point as its label. About 200 images make a dataset, a third of them
   "recovery" shots taken with the car off-centre or at an angle.
3. **Train.** A ResNet is fine-tuned to predict the clicked point (x, y) from the image. It is a regression with
   two outputs in −1…1.
4. **Self-Drive.** Every camera frame, the model predicts the point and the car steers toward it. Students tune
   speed, steering strength, smoothness and more, and time their laps.
5. **Obstacles.** Boxes are placed on the track:
   - Students label pictures and train an object detector.
   - They then **teach** the car where to drive around obstacles, again by clicking.
   - The lane model, the detector and the taught avoidance then drive together.

## 2. Architecture (both apps)

```mermaid
flowchart LR
  subgraph Laptop["Student's laptop"]
    B[Browser: single-page app<br/>HTML + CSS + JavaScript]
  end
  subgraph Host["Car (Jetson) or simulator computer"]
    S[Web server<br/>Python standard library<br/>JSON API + MJPEG video]
    A[App state<br/>collect / train / drive]
    M[PyTorch models<br/>lane ResNet, detector, avoidance net]
    H[Camera + car<br/>real or simulated]
  end
  B <-->|SSH tunnel: ssh -L 8765:localhost:8765| S
  S --> A --> M
  A <--> H
```

- **No web framework.**
  - The server is Python's `http.server` serving a JSON API: `/api/state`, `/api/drive`, `/api/collect`,
    `/api/train`, `/api/selfdrive/*`, `/api/obstacles/*`.
  - It also serves the camera as an MJPEG stream.
  - The UI is plain HTML, CSS and JavaScript (`app/static/`).
- **Access.** The app listens on the host itself only (`127.0.0.1:8765`), and students reach it through an SSH
  tunnel. The same command works over the USB‑C cable or any Wi‑Fi, and only someone with the account password
  can drive the car.
- **Files.** Datasets and models use exactly the original NVIDIA JetRacer notebook format, so data and models move
  between the simulator, the car app and the old notebooks:
  - images: `road_following_A/apex/<x>_<y>_<uuid>.jpg`
  - lane model: `road_following_model.pth`
  - obstacle data: `obstacle_detection/`, `obstacle_detector.pth`, `obstacle_avoidance.pth`

## 3. The real car

| Part | What | Software interface |
|---|---|---|
| Computer | NVIDIA Jetson Orin Nano: JetPack 7.2.1 on the `ece381-…` cars, 6.2 on `rc4`–`rc6` | PyTorch + torchvision on the GPU, OpenCV with GStreamer |
| Chassis | Tamiya TT-02 (4WD, 0.257 m wheelbase, about 24° steering lock) | — |
| Servo driver | PCA9685 on I²C bus 7, address 0x40. **Channel 0: steering servo, channel 1: ESC** | NVIDIA's `jetracer` library (`NvidiaRacecar`), patched for JetPack 7 ([`scripts/jetracer_jp7_patch.py`](scripts/jetracer_jp7_patch.py)) |
| ESC | Tamiya TBLE-02S (RC cars). It **reverses only after brake → neutral → reverse**, like any RC car | calibrated once to the Jetson's pulses (staff, [`Tamiya-ESC02S/`](Tamiya-ESC02S/README.md)) |
| Camera | IMX219 CSI camera with a wide-angle lens, or a Logitech Brio 105 USB webcam. Captured at 640 × 360 | GStreamer (CSI) or V4L2 (USB), detected automatically |

Steering and throttle are values in −1…1. The servo gets `steering × 0.65` and the ESC `throttle × 0.8`
(steering −1 / 0 / +1 ≈ 1011 / 1499 / 1987 µs; throttle 0.2 ≈ 1615 µs, while the motor needs about 0.11–0.12 to move).

## 4. Self-driving: the control loop

[`car-app/jetracer_car/driver.py`](car-app/jetracer_car/driver.py) (the simulator's
[`driver.py`](simulator/jetracer_sim/driver.py) is the same loop).

```mermaid
flowchart TD
  F[camera frame<br/>newest only, background thread] --> P[ResNet: point x, y]
  P --> St["aim = x − turn still coming from steering already sent (Smith predictor)<br/>steering = smooth( clip(gain·aim + trim, ±limit) ), dead zone 0.05"]
  P --> Th["throttle = Speed × (1 − slowdown × abs steering)"]
  St --> W[servo, ESC]
  Th --> W
  F --> Mo[picture change over 0.5 s<br/>56×56 grey]
  Mo -->|barely changes for a while| R["stuck → stop, centre the wheels,<br/>then back straight out:<br/>brake → neutral → reverse"]
  R --> F
```

- **Steering** follows the model's x: a dead zone, a gain ("steering strength"), a trim, a limit and
  exponential smoothing. All are sliders students tune live.
- **Delay compensation** (real car, a Smith predictor): the car sees and steers late (about 0.25 s on rc5), so
  the steering it sent during the last *delay* seconds has not shown up in the picture yet. The driver adds up
  that steering, turns it into how far the picture will still turn (speed × tan(wheel angle) / wheelbase, times
  how far x moves per radian for this camera) and takes it off the model's x before steering. It uses only its own
  commands, so a jumpy model can't make it flick. Default off. On the track rc5 drove best with it off once its
  steering centre was set (the off-centre wheels had been the bigger error); it stays for cars that weave. (A first version extrapolated x
  from its recent slope; it amplified the model's jumps into flicks at turn exits and was replaced.)
- **Speed** can drop in corners ("slow down in corners").
- **Recovery instead of stopping**, because real cars hit walls:
  - **Stuck** (the picture barely changes although the throttle is on, e.g. after hitting a wall): stop,
    centre the wheels (0.5 s), then back straight out, at the Reverse speed for the Reverse time (sliders), then the model
    takes over again. The ESC needs brake → neutral → reverse to go backwards. It gives up after 6 back-ups in a row.
  - **Camera stall** (no new frame for 0.4 s): wait at neutral and drive on when frames return. It stops if the
    camera is gone for 5 s.
  - **I²C glitches** are retried. It stops only after 40 failures in a row.
- **Safety:**
  - Manual driving: the browser re-sends the held keys every 150 ms, and the car goes to neutral 0.4 s after
    they stop coming.
  - Self-driving stops when the browser stops checking in for 3 s (closed tab, Wi‑Fi drop), after 10 minutes,
    and when the app exits. Ctrl+C, SSH logout and `kill` all put the car at neutral first.
  - **Esc** or the red Stop button stops everything.

## 5. Training

[`car-app/jetracer_car/dataset.py`](car-app/jetracer_car/dataset.py), the same as the simulator's.

- **Model:** torchvision ResNet, ImageNet-pretrained, with the last layer replaced by `Linear(features, 2)`. The
  car uses ResNet-18, about 8 ms per frame on the Orin Nano. The simulator also offers ResNet-34/50/101/152.
- **Default recipe** (the original JetRacer notebook):
  - Adam, learning rate 1e‑3, batch 8, 25 epochs, MSE loss;
  - augmentation: random mirroring (which mirrors the target too) and colour jitter.
- **Students can change everything:** network, pretrained or not, frozen stages, dropout,
  Adam/AdamW/SGD/RMSprop, learning rate, momentum, weight decay, schedule, batch size, MSE/L1/Huber, validation
  split with keep-best, augmentation and mixed precision.
- Every run is logged with its settings, losses and the best lap driven with it.
- Training runs in a background thread on the Jetson's GPU: 105–230 images/s, so about a minute for 200 images
  and 25 epochs.

## 6. Obstacles

[`car-app/jetracer_car/geometry.py`](car-app/jetracer_car/geometry.py),
[`detection.py`](car-app/jetracer_car/detection.py) and [`avoidance.py`](car-app/jetracer_car/avoidance.py).

| Step | What happens |
|---|---|
| **Setup** | Camera geometry: a pinhole with radial distortion, plus the camera's tilt and height. Students put a box 1 m in front of the bumper and move the tilt slider until the drawn 1 m line touches the box. Pixels can then be mapped to the floor (the floor is flat). |
| **Photos** | Students take 448 × 252 pictures and **draw a box** around each obstacle. Once a detector exists, it pre-draws the boxes. |
| **Detector** | Faster R‑CNN with a MobileNetV3-Large-320 FPN backbone (torchvision, COCO-pretrained) is fine-tuned for one class, *box*. It is evaluated with mAP at IoU 0.5 and runs at about 60 ms per frame on the Orin Nano. |
| **Teach** | In obstacle situations, students click where the car should drive to get past. Each click becomes one training example for a small network (**AvoidNet**, an MLP). |
| **Drive** | The lane model, the detector and the avoidance network drive together (below). |

**How the avoidance decides** (every frame):
1. **Lane centre:** the lane model's point, mapped to the floor.
2. **Obstacles:** the detector's boxes, whose bottom edges give each obstacle's distance and left and right edges
   on the floor.
3. **Free space:** a profile across the road, three rows of 32 strips of 10 cm each, built from the obstacles and
   the lane edges.
4. **Where to go:** AvoidNet scores each strip. The best strip, not an average of two ways around, becomes a
   target point, and pure pursuit steers toward it, never steeper than 35°.

Phases: **cruise** (lane model) → **avoid** (an obstacle within 1.2 m, confirmed in 2 frames) → **pass** (hold
straight briefly) → **return** (blend the steering back to the lane model). Training data is mirrored left↔right
so the network stays unbiased.

## 7. The simulator

[`simulator/`](simulator/README.md).

- **Physics:** the **RoboRacer (F1TENTH) gym**, vendored in `simulator/third_party/f1tenth_gym`, MIT licence. It
  provides the single-track vehicle dynamics at 100 Hz, Frenet track coordinates and lap timing. The gym's lidar
  is replaced by a **camera**.
- **Camera** ([`camera.py`](simulator/jetracer_sim/camera.py)): every pixel is a ray cast in PyTorch, on the GPU,
  against the track's occupancy map. It hits the floor, a wall (the map's walls extruded upward), another car or
  the room behind. It adds the IMX219's wide-angle distortion and purple tint, sensor noise and blur, floor
  glare, and random lighting, colours and textures so models don't overfit one look.
- **Car** ([`vehicle.py`](simulator/jetracer_sim/vehicle.py)):
  - TT-02 parameters on the same PCA9685 channel layout as the real car;
  - an ESC model with a dead band, a minimum throttle to move off, half-power reverse, and reverse only after
    brake → neutral → reverse;
  - a bumper model, so the car stops at walls but can back away.
- **Drop-in API** ([`jetracer_api.py`](simulator/jetracer_sim/jetracer_api.py)): `SimRacecar` and `SimCamera`
  behave like the real `NvidiaRacecar` and `CSICamera`. So the course's Jupyter notebooks run unchanged.
- **Tracks:** the IROS 2026 race track (imported from its map, 209 m lap), plus a rectangle, an oval and an
  L-shape. Any F1TENTH map works.
- **Obstacles** ([`obstacles.py`](simulator/jetracer_sim/obstacles.py)): cones, boxes and barrels in three
  patterns, a single obstacle, a gap row and a chicane. Detector labels come straight from the renderer.
- **Deployment:**
  - ready-to-run student packages for Windows, Linux and macOS (portable Python and PyTorch included; the
    packages and their build script are not in this repository);
  - shared accounts on the DGX Spark computers, used over SSH.

## 8. Simulator vs. real car

| | Simulator | Real car |
|---|---|---|
| Track map, car placement, lighting menu | yes | no: a real car can't know where it is |
| Collect | click; the car jumps 15 cm along the lane | click; the car drives a short step, steering as clicked (centre 0, edges full lock, a scale over the camera), and stops; or drive with W A S D |
| Network | ResNet‑18 to ‑152 | ResNet‑18 (fastest on the Jetson) |
| Lap times | automatic | press **L** at the line |
| Obstacles | cones, boxes, barrels; boxes labelled by the simulator | boxes only; students draw the boxes |
| Obstacle step 1 | random obstacle layout | camera tilt setup |
| Detector | Faster R‑CNN or SSDlite | Faster R‑CNN MobileNetV3‑320 |
| Delay (the world changes → the steering has acted) | about 0.07 s (servo travel only; the picture is instant, 60 fps) | about 0.25 s: camera ~85 ms, model ~22 ms, servo 0.1–0.15 s (rc5) |
| Camera view | 140° wide-angle lens | 140° on CSI cars, about 52° on Brio 105 cars: the same steering strength steers about 4× harder |

## 9. What the real track taught us (December 2026)

| Lesson | Result |
|---|---|
| The steering servos on our cars turn the other way from NVIDIA's default | `steering_gain` is +0.65 instead of −0.65; the JetPack patch now sets it |
| The ESCs' **reverse** function can be switched off by accident in the ESC's own menu | The car can't back up until it is switched back on with the set button (rc5) |
| A real motor **stalls below a minimum throttle** (about 0.11–0.12 on rc5). A simulated car that is already moving keeps rolling at any throttle | Slowing down in corners stopped the car in the middle of turns |
| The track's walls are **soft ducts**, so the picture keeps wobbling when the car pushes into one | The stuck check, tuned on the simulator's camera, reacted late |
| **Recording** the camera and every decision on the car shows the cause directly | The model asks for too little steering at the tightest corner, so it needs more training images there |
| The real car **reacts about 4× later** than the simulator: ~0.25 s, measured with [`car-app/tools/latency_test.py`](car-app/tools/latency_test.py) (camera ~85 ms, model 22 ms, steering command → turn first visible 170 ms) | It over-corrects and weaves where the simulator drives straight |
| The Brio webcam **sees ~52°**, the simulator 140°, so the same steering strength steers ~4× harder | With the measured delay added, the simulator weaves exactly like rc5 at the equivalent strength (0.85 on rc5 ≈ 3.7 in the simulator) |
| In dim light the Brio **drops to 15 fps** (Logitech's `exposure_dynamic_framerate`) | Up to 30% of a run at half the frame rate, about 33 ms more delay; the simulator with that delay weaves much more |

Changes for these, still being tested on rc5's track:
- back-ups stop, centre the wheels, then go straight back (earlier: full lock the other way, to swing the nose toward the lane);
- Reverse speed, reverse time and slowest-speed sliders;
- slowing down in corners never goes below a "slowest speed", so the car keeps rolling through the corner;
- a stuck check based on the median picture change, which backs up 2–6 s after hitting the duct instead of 5–12 s;
- a staff recording mode, `jetracer-car --record`;
- USB cameras locked at 30 fps, and **Delay compensation**, a Smith predictor (default off; rc5 drove best with it off once its steering centre was set). In the simulator with rc5's delay and narrow view it lets rc5 keep strength 0.85–1.0 (needed for tight corners) without weaving; strength 0.5 alone stops the weave but under-steers 0.8 m corners. Smoothing filters and steering-rate limits were tested too and made the weave worse (later reaction);
- staff latency tests, `car-app/tools/latency_test.py`.

They are in [pull request #4](https://github.com/SenSohom/JetRacer-JetPack7/pull/4).

## 10. Running it

**Simulator** (any computer, an NVIDIA GPU makes training about 10× faster):

```bash
cd simulator
conda create -n jetracer-sim python=3.12 -y && conda activate jetracer-sim
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # or the CPU wheels
pip install -r requirements.txt
python start_simulator.py            # opens http://localhost:8765
```

**Car app on a PC without a car.** The simulator stands in for the camera and the car:

```bash
python car-app/start_car.py --sim simulator --workspace /tmp/car-test --port 8790   # http://localhost:8790
```

**On a car** (set up by staff, see [`README.md`](README.md) section 8.0): students log in with
`ssh -L 8765:localhost:8765 ACCOUNT@CAR.local`, run `jetracer-car` and open http://localhost:8765. The student
instructions are in the [ECE381 lab manual](https://github.com/SenSohom/ECE381-Lab-Manual/tree/main/Roboracer-Car).

## 11. Code map

**Car app**, [`car-app/`](car-app/), about 4,500 lines:

| File | What |
|---|---|
| `start_car.py`, `jetracer-car`, `install.sh` | Start script and command; per-car install |
| `jetracer_car/hardware.py` | Camera thread (CSI or USB, 640 × 360) and the car with the manual-driving watchdog |
| `jetracer_car/driver.py` | Self-driving loop with recovery (section 4) |
| `jetracer_car/dataset.py` | Data format, ResNet, training (section 5) |
| `jetracer_car/geometry.py`, `detection.py`, `avoidance.py` | Obstacles: camera geometry, detector, taught avoidance (section 6) |
| `jetracer_car/app/server.py` | Web server, API, app state, safety stops |
| `jetracer_car/app/static/` | The UI: `index.html`, `app.js`, `app.css` |

**Simulator**, [`simulator/`](simulator/), about 6,500 lines plus the vendored gym:

| File | What |
|---|---|
| `start_simulator.py` | Start script |
| `jetracer_sim/world.py` | Real-time world: the gym stepping at 100 Hz, cars, cameras, faults |
| `jetracer_sim/camera.py` | Ray-cast camera renderer |
| `jetracer_sim/vehicle.py` | TT-02 and ESC model |
| `jetracer_sim/jetracer_api.py`, `env.py`, `_gym.py` | Drop-in JetRacer classes; a Gymnasium environment with a camera; gym import |
| `jetracer_sim/tracks.py`, `track_files/` | Track generation and import from F1TENTH maps |
| `jetracer_sim/driver.py`, `dataset.py`, `detection.py`, `avoidance.py`, `obstacles.py` | Same roles as on the car, plus obstacle layouts |
| `jetracer_sim/app/` | Web server and UI |
| `notebooks/` | The course's three Jupyter notebooks (basic motion, data collection and training, road following) |
| `tools/` | Install check, network benchmark |
