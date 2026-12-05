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

Then go through the staff checklist **[NEW_CAR_SETUP.md](NEW_CAR_SETUP.md)**: steering direction, reverse, the
wheels' true centre, delay compensation and the per-car self-drive settings (what rc5 taught us).

## How it differs from the simulator

| | Simulator | Car |
|---|---|---|
| Track map, track menu, "random spot", lighting | yes | no: the car can't see where it is on the track |
| Collect | click; the car jumps 15 cm along the lane ("Move forward after each click"), or teleport with W A S D | click; the car **drives a short step, steering as clicked**, and stops with the wheels left at that steering, so the next click starts from there ("Move forward after each click", on by default; **Step** 0.3 s at the W A S D speed). The steering is where you click across the picture: centre 0, edges −1 / +1 (full lock), shown by a scale over the camera. Drive with W A S D for edges and angles |
| Network | ResNet‑18 to ‑152 | ResNet‑18 only (fastest on the Jetson); all hyperparameters as in the simulator |
| Lap times | automatic | press **L** as the car crosses the line |
| Self-drive back-up when stuck | fixed reverse speed and time, steering the nose back toward the lane | stop, centre the wheels (0.5 s), then **straight back**; **Reverse speed** and **Reverse time** sliders in Self‑Drive (defaults 0.11 and 0.6 s; also used by Obstacles → Drive) |
| Slowing down (corners, obstacles) | any amount: a moving simulated car keeps rolling | never below **Slowest speed** (Self‑Drive, default 0.12): below it the real motor stalls, and the car would stop in the corner and back up for nothing |
| Stuck check (back-up) | picture change below 0.8 for 2.5 s | **median** picture change over 2 s below 3: a real camera's picture changes far more, and a soft wall flexes. Tuned on rc5's track recordings: backs up 2–6 s after hitting the duct instead of 5–12 s |
| Delay: the world changes → the steering has acted | almost none: the picture is rendered instantly at 60 fps, the servo only needs 0.14 s to full lock | about **0.25 s** on rc5 (measured with `tools/latency_test.py`): camera about 85 ms, model 22 ms, servo 0.1–0.15 s. The **Delay compensation** slider (Self‑Drive, default off; rc5 drives best with it off once its steering centre is set; try 0.1–0.2 s only if a car weaves) is a Smith predictor: the steering sent in the last 0.2 s has not shown up in the picture yet, so its turn is taken off the model's point first and the car doesn't steer twice and weave. With rc5's delay in the simulator it cut the weave from 12.9° to 3.7° and got round tight 0.8 m corners that otherwise ended stuck. USB cameras are kept at 30 fps (in dim light they dropped to 15 fps) |
| Camera view | 140° (the wide-angle IMX219 lens) | the same on CSI cars; the Brio 105 USB webcam sees only about 52°, so the same **Steering strength** steers about 4× harder, and tight corners leave the picture. The self-drive problems seen in December 2026 showed up only on Brio cars (rc5, ece381‑16), never on CSI cars. On Brio cars: set the steering centre exactly (NEW_CAR_SETUP.md), keep Delay compensation off, start at strength about 1.0 and slow speed |
| Obstacles | cones, boxes, barrels; boxes drawn by the simulator | **boxes only**; students drag the boxes on each picture (a trained detector pre-draws them) |
| Obstacles step 1 | Course (obstacle layout) | **Setup**: camera tilt, so distances on the floor are right (a box 1 m ahead) |
| Detector | Faster R‑CNN or SSDlite | Faster R‑CNN MobileNetV3‑320 (60 ms per frame on the Orin Nano; SSDlite is 145 ms there) |

Measured on rc5 (Orin Nano, Brio 105 USB camera): camera 30 fps at 640 × 360, ResNet‑18 8–15 ms back to back but
about 22 ms per frame while driving (the GPU clocks down between frames),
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

Staff: `tools/latency_test.py` measures how late a car reacts (stop the app first; results in `~/jetracer/latency/`):
`pipeline` on the desk (camera rate, model, servo writes), `screen` with the camera pointed at a PC running
`tools/screen_flasher.py` (camera delay), `steer --wait 20` on an open floor (steering command → the picture turning).
rc5, December 2026: software 24 ms, camera about 85 ms, steering command → the turn first visible 170 ms, half of it 190–230 ms.

Testing on a PC without a car, with the simulator standing in for the camera and the car:

```bash
python start_car.py --sim ~/jetracer-sim --workspace /tmp/car-test --port 8790   # then open http://localhost:8790
```

Tested on rc4, rc5, rc6, ece381-16 and ece381-41 (December 2026): the Brio 105 USB webcam at 30 fps and the IMX219 at 60 fps.
