# JetRacer app for the real car

The JetRacer Simulator's app, driving the real car. Students use the same tabs, buttons and keys as in the
simulator: **Drive**, **Collect**, **Train**, **Self‑Drive**, **Obstacles**. It replaces the Jupyter notebooks.
The app runs on the car's Jetson; students open it in the browser on their laptop through an SSH tunnel.

Student instructions (how to start it): [ECE381-Lab-Manual / Roboracer-Car](https://github.com/SenSohom/ECE381-Lab-Manual/tree/main/Roboracer-Car).

## Install on a car

Once per car, as the car's account (the car must already be set up with `~/jr`, see the main [README](../README.md)):

```bash
cd ~/JetRacer-JetPack7            # this repo (git clone https://github.com/SenSohom/JetRacer-JetPack7 if missing)
git pull
bash car-app/install.sh --remove-jupyter
```

`install.sh` adds the `jetracer-car` command, downloads the pretrained weights once (so training works without
internet), checks the camera and the servo driver, and with `--remove-jupyter` removes the Jupyter Lab service
and moves the old notebooks to `~/jetracer/jupyter-notebooks`. To update later: `git pull` (the command points
into this folder).

Test it with the car **on the stand**: log in over SSH with `-L 8765:localhost:8765`, run `jetracer-car`, open
http://localhost:8765, then drive with W A S D.

## How it differs from the simulator

| | Simulator | Car |
|---|---|---|
| Track map, track menu, "random spot", lighting | yes | no: the car can't see where it is on the track |
| Collect | teleport with W A S D, click | drive slowly with W A S D, click the camera |
| Network | ResNet‑18 to ‑152 | ResNet‑18 only (fastest on the Jetson); all hyperparameters as in the simulator |
| Lap times | automatic | press **L** as the car crosses the line |
| Self-drive back-up when stuck | fixed reverse speed and time, steering the nose back toward the lane | **straight back**, wheels centred; **Reverse speed** and **Reverse time** sliders in Self‑Drive (defaults 0.11 and 0.6 s; also used by Obstacles → Drive) |
| Slowing down (corners, obstacles) | any amount: a moving simulated car keeps rolling | the real motor stalls below **Slowest speed** (Self‑Drive, default 0.12); slower than that, e.g. a hairpin with *Slow down in corners*, the car **creeps**: short pushes at Slowest speed, coasting in between |
| Stuck check (back-up) | picture change below 0.8 for 2.5 s | **median** picture change over 2 s below 3 (halved while creeping): a real camera's picture changes far more, and a soft wall flexes. Tuned on rc5's track recordings: backs up 2–6 s after hitting the duct instead of 5–12 s |
| Obstacles | cones, boxes, barrels; boxes drawn by the simulator | **boxes only**; students drag the boxes on each picture (a trained detector pre-draws them) |
| Obstacles step 1 | Course (obstacle layout) | **Setup**: camera tilt, so distances on the floor are right (a box 1 m ahead) |
| Detector | Faster R‑CNN or SSDlite | Faster R‑CNN MobileNetV3‑320 (60 ms per frame on the Orin Nano; SSDlite is 145 ms there) |

Measured on rc5 (Orin Nano, Brio 105 USB camera): camera 30 fps at 640 × 360, ResNet‑18 8 ms per frame,
training 105–230 images/s (a 200-image, 25-epoch run takes about a minute).

## Safety

- **Esc** or the red **Stop** button stops the car from every tab.
- Manual driving: the browser re-sends the held keys every 150 ms; the car goes to neutral 0.4 s after they stop
  coming (Wi‑Fi drop, closed tab).
- Self-driving stops when the browser stops checking in for 3 s, after 10 minutes, after 6 back-ups in a row, and
  when the camera stops.
- Ctrl+C, closing the SSH session (SIGHUP) and `kill` (SIGTERM) put the car at neutral before the app exits.
- The app listens on the car itself only (`127.0.0.1:8765`) and is reached through the SSH tunnel
  (`ssh -L 8765:localhost:8765 ...`). So it works the same whichever way the laptop reaches the car (USB-C cable
  at `192.168.55.1`, Wi‑Fi, or the name `<car>.local`), and only someone with the car's password can drive it.
  For other setups: `jetracer-car --port N` and `--host ADDRESS`.

## Files (in `~/jetracer/notebooks`, same formats as the simulator and the old notebooks)

| File | What |
|---|---|
| `road_following_A/`, `road_following_B/` | images, named `x_y_uuid.jpg` (clicked pixel in the 224 × 224 image) |
| `road_following_model.pth` (+ `.json`) | lane model: torchvision ResNet‑18 state_dict, fc = Linear(512, 2) |
| `road_following_runs.jsonl`, `road_following_settings.json` | training history and settings |
| `obstacle_detection/` | detector pictures (448 × 252) and `labels.jsonl` (boxes) |
| `obstacle_detector.pth`, `obstacle_avoidance.pth` (+ `.json`) | detector and taught avoidance |
| `obstacle_avoidance/` | the avoidance clicks |
| `camera_setup.json`, `obstacle_settings.json`, `car_app_settings.json` | camera tilt and height, settings |

## Code

| | |
|---|---|
| `jetracer_car/hardware.py` | camera thread (USB webcam or CSI camera, 640 × 360), car with the manual-driving watchdog |
| `jetracer_car/geometry.py` | camera geometry for the obstacle step (pixel ↔ floor) |
| `jetracer_car/dataset.py`, `driver.py`, `detection.py`, `avoidance.py` | from the simulator (`jetracer_sim/`), adapted for the car |
| `jetracer_car/app/` | web server (standard library) and the single-page UI |
| `start_car.py`, `jetracer-car` | start script and command |

Staff: `jetracer-car --record` saves every self-drive run to `~/jetracer/recordings/` (each frame the driver used, plus `log.csv` with the model's target, steering, throttle, picture change and back-ups), to see on a computer why a car misbehaves on the track.

Testing on a PC without a car, with the simulator standing in for the camera and the car:

```bash
python start_car.py --sim ~/jetracer-sim --workspace /tmp/car-test --port 8790   # then open http://localhost:8790
```

Tested on rc4, rc5, rc6, ece381-16 and ece381-41 (December 2026): the Brio 105 USB webcam at 30 fps and the IMX219 at 60 fps.
