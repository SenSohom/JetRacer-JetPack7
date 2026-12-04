# JetRacer Simulator on the DGX Spark (final project)

Each group has its own account and its own simulator port, so all six groups can work at the same time.

| Group account | Simulator port | JupyterLab port |
|---|---|---|
| finalproject-group01 | 8701 | 8801 |
| finalproject-group02 | 8702 | 8802 |
| finalproject-group03 | 8703 | 8803 |
| finalproject-group04 | 8704 | 8804 |
| finalproject-group05 | 8705 | 8805 |
| finalproject-group06 | 8706 | 8806 |

## Start the simulator

1. Log in to the DGX:  `ssh finalproject-groupNN@<dgx-address>`
2. Start it:  `jetracer-sim`   (keep this terminal open; Ctrl+C quits)
3. It prints a tunnel command. Run it **in a second terminal on your own computer**, for group 03:
   `ssh -N -L 8703:localhost:8703 finalproject-group03@<dgx-address>`
   (it asks for the password, then shows nothing: that is normal, leave it open)
4. Open **http://localhost:8703** (your group's port) in your browser.

Then follow the tabs: Drive, Collect, Train, Self-Drive. Press `?` in the app for all shortcuts.

## Obstacles (tab 5)

First train your road-following model on the **empty** track (tabs 2–3) and check it in Self-Drive. Then open
**Obstacles** and follow its five steps:

1. **Course**: how many obstacle spots, which patterns (single, gap, chicane) and kinds. They are placed at random.
2. **Photos**: move the car (`O` puts it in front of an obstacle) and click the camera to take a picture; the
   simulator draws the boxes. Take 200–300, near and far, with new lighting (`L`) and layouts (`N`).
3. **Detector**: one click trains the object detector (about 45 s). Higher mAP = better detector.
4. **Teach**: with obstacles ahead, click where the car should drive to get past, like in tab 2, all the way
   around (150–300 clicks), then **Train avoidance**. `G` shows a guide, `P` what your model would do.
5. **Drive**: try *Lane model only* first (it hits the obstacles), then *+ detector + avoidance*. Tune the sliders.

Use the IROS 2026 track: the small practice tracks only have room for a few obstacles. When all groups drive at the
same time the camera slows down (shared GPU): keep the speed at 0.35 or below then.

## The notebooks (code, like on the real JetRacer)

Run `jetracer-notebooks` instead, tunnel your group's JupyterLab port (e.g. 8803) the same way, and open the
`http://localhost:8803/lab?token=...` link it prints. Run one notebook at a time, and not at the same time as
`jetracer-sim` (they share the same files).

## Your work

Saved in `~/jetracer/notebooks` in your group's account: images in `road_following_A` / `road_following_B`, the
model in `road_following_model.pth`. Copy it to your computer with
`scp -r finalproject-groupNN@<dgx-address>:jetracer/notebooks .`

## Good to know

- All groups share one GPU. With everyone driving at once, each camera runs at about 15 frames per second
  (about 80 when alone). Close the browser tab when you are not using the simulator: an unwatched simulator
  uses no GPU.
- "port 87NN is already used": your group's simulator is still running in another terminal. Use that one,
  or stop it (Ctrl+C there, or `pkill -u $USER -f start_simulator.py`).
- `jetracer-check` tests the GPU and the simulator.
