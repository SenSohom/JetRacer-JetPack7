# Setting up a car (staff checklist)

Everything learned on rc5 in December 2026, as steps for the next car. The **code** changes arrive with the repository
(branch `reverse-speed`, pull request #4, until it is merged into `main`). The **per-car** values (steering centre,
reverse, speeds) have to be measured on each car, because every chassis, servo and ESC is a little different.

Work over the USB cable (`ssh <account>@192.168.55.1`) or the same Wi‑Fi (`ssh <account>@<car>.local`). The tests
below that drive the car need Wi‑Fi, or a cable long enough to follow it.

## 1. Software

```bash
cd ~/JetRacer-JetPack7 && git fetch && git checkout reverse-speed && git pull   # main, once PR #4 is merged
bash car-app/install.sh            # only if the app is not installed yet (add --remove-jupyter on old setups)
```

This brings, with nothing to set:
- USB webcams are locked at 30 fps (`exposure_dynamic_framerate=0`); in dim light the Brio 105 dropped to 15 fps;
- self-drive back-up: stop, centre the wheels (0.5 s), brake → neutral → reverse straight; median stuck check;
- **Delay compensation** (Smith predictor) and the camera's view (`x_per_rad`) taken from its type (Brio 2.09, wide-angle CSI 0.47);
- Collect: "Move forward after each click" (a short step, steering as clicked, wheels left where they are), the
  steering scale over the camera;
- `jetracer-car --record` and the measuring tools in `car-app/tools/`.

## 2. Steering direction

In the Drive tab, **A** must turn the wheels left and **D** right. If not, flip `steering_gain` in
`~/jetracer/jetracer/nvidia_racecar.py` (all our cars needed +0.65).

## 3. Reverse

Self-drive backs up after hitting a wall, so the ESC must reverse. Test: forward, neutral, brake, neutral, reverse.
The Tamiya TBLE‑02S can have reverse switched off in its own menu (rc5 had): hold *set* while switching the ESC on and
release on the red flash after orange (each time flips it). Two short green flashes at power-on = reverse off.

## 3b. Steering slack (wheels don't come back to centre)

rc6 turned left weakly: after any right turn its wheels stopped short of centre, still pointing right, and the next
left command first had to take up that slack. Test it on the stand (only the steering moves; stop the app first):

```bash
cd ~/JetRacer-JetPack7/car-app
~/jr/bin/python tools/steer_slack_test.py measure
```

Watch the wheels in each "look now" step (A–F) and note straight / still right / left. If A (full right → 0) stays
right, the smallest extra left that brings them straight (B 0.1, C 0.2, D 0.3) is the slack. Put it next to
`steering_offset` in `~/jetracer/jetracer/nvidia_racecar.py`:

    steering_backlash = traitlets.Float(default_value=0.2)   # rc6

and restart the app. While the steering moves leftwards the app sends that much more left (never past full lock), so
the wheels end where they are told; `steer_slack_test.py check` shows it (A, F, E straight; G slightly left).

- **Never send more than full lock** (servo ±0.65, about 1000–2000 µs): rc6's servo ignores pulses beyond that and
  the wheels jump back to centre. "Give the left more range" is not possible this way.
- Do this **before** the steering centre (4): the centre runs start straight, and the slack changes what "0" ends at.

## 4. Steering centre (the wheels' true straight)

This is the step that mattered most on rc5: with its wheels 0.08 off centre, the model's small corrections were
swallowed and the car went straight where it should turn, and nothing else could make up for it.

Most cars do not drive straight at steering 0 (rc5 curved left). The fix is software only: `steering_offset` in
`~/jetracer/jetracer/nvidia_racecar.py` (keep a copy as `.bak-offset`). It is added to every steering command, so
0 means straight in Drive, Collect and Self‑Drive.

Measure it in a hallway (3–4 m clear ahead, car in the middle, pointing straight). Stop the app first (it holds the
camera), then for each candidate value:

```bash
cd ~/JetRacer-JetPack7/car-app
~/jr/bin/python tools/latency_test.py trim --wait 3 --values=0 --runup 0.5 --hold 2.5 --measure 2.0 --speed 0.15
```

It drives 3 s at the current centre and reports how far the picture turned (+ = left). `--values=-0.09` tries 0.09
left of the current centre without saving anything. Bracket it: one value that drifts left, one that drifts right,
then halve the gap. Set `steering_offset = straight steering × steering_gain` (rc5: +0.08 × 0.65 = 0.052) and
restart the app.

- Use **single-value 3 s runs**. Runs that switch between several values in one go mislead: the previous value's
  steering is still acting for ~0.2 s, and the car is still speeding up.
- Watch the car as well: the camera measurement and your eyes should agree.
- Stop at **one step of the servo board** (PCA9685: about 0.01 of steering). rc5: +0.08 drifts ~11° left over 3 s,
  +0.09 ~11° right, nothing in between can be sent. Self-drive corrects such drift itself.

## 5. Self-drive settings (Self‑Drive tab, saved per car)

The self-drive problems (weaving, going straight where it should turn) showed up only on cars with the **Brio
USB webcam**, never on the CSI cars: the webcam sees ~52° instead of ~140° (the simulator copies the CSI camera) and
runs at 30 fps instead of 60. Take extra care with the steering centre on webcam cars.

| Setting | Start with | Why |
|---|---|---|
| Delay compensation | **0 (off)** | rc5 drove best with it off once its steering centre was set (Dec 5). Only if a car weaves on straights, try 0.1–0.2 s (the car sees and steers ~0.25 s late) |
| Steering strength | **1.0** on Brio cars | the Brio sees ~52° (the simulator 140°), so the same strength steers ~4× harder than in the simulator; CSI cars behave like the simulator |
| Speed | **0.15**, then raise | the compensation was calibrated at slow speed |
| Slowest speed | just above the speed where the motor stalls | rc5 stalls below ~0.12, uses 0.13 |
| Reverse speed / time | rc5: 0.13 / 1.2 s | enough to clear the wall, not hit the one behind |
| Steering trim | 0 | only for fine-tuning a lean on straights, ±0.01–0.02 |

`speed_per_throttle` (in `driver.py`, 5.7 m/s per unit of throttle) comes from rc5 (Speed 0.14 ≈ 0.8 m/s). A car
with a different motor or ESC drives a different speed at the same throttle; `tools/latency_test.py steer` measures
how fast it turns per unit of steering (rc5: ~2.7 per second at Speed 0.14). The compensation still works if it is
30–40% off.

## 5b. Obstacles: ready-made box detector (CSI cars)

The track's obstacles are plain cardboard boxes, so the CSI cars get a ready-made detector instead of students
labelling photos. Unpack `box_detector_pack.tgz` (staff PC: `~/Documents/RoboRacer/box-detector/`, with a README on
how it was made) into the car's `~/jetracer/notebooks/` and restart the app. It holds `obstacle_detector.pth`
(mAP 0.79 on held-back pictures; near boxes 4/4) and the 341 labelled pictures it learned from.

With a detector on the car, the Obstacles tab shows only **Setup → Teach → Drive** (camera tilt, the path around the
boxes, the handover back to the lane). "Improve the detector…" in Setup brings back Photos and Detector for staff.
Webcam cars see a different picture: make theirs the same way (a few minutes of driving past boxes, then the
OWLv2 + CLIP labelling scripts in that folder).

## 6. Delay (optional, to compare cars)

```bash
~/jr/bin/python tools/latency_test.py pipeline          # on the desk: camera rate, model time, servo writes
~/jr/bin/python tools/latency_test.py screen            # camera at the PC's screen running tools/screen_flasher.py
~/jr/bin/python tools/latency_test.py steer --wait 20   # open floor: steering command -> the picture turning
```

rc5: software 24 ms, camera ~85 ms, steering command → turn first visible 170 ms, half 190–230 ms.

## 7. Run it

Students: `jetracer-car` and `ssh -L 8765:localhost:8765 <account>@<car>.local`. Staff testing: start it detached with
recording, so it keeps running when the cable is unplugged:

```bash
setsid nohup ~/.local/bin/jetracer-car --record > ~/jetracer-car.log 2>&1 < /dev/null &
```

Recordings (`~/jetracer/recordings/`, frames + `log.csv` with the model's point, the aim after delay compensation,
steering, throttle) show on a computer why a car misbehaves.
