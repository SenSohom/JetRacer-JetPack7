# JetRacer Simulator: getting started

Nothing to install. You need a **Windows 10/11 laptop** (64-bit) with about **8 GB of free disk space**.
An NVIDIA graphics card makes training about 10× faster, but the simulator also runs without one.

## 1 · Download and unzip (once)

1. Download **`JetRacerSim-Windows.zip`** from your course page (about 3 GB).
2. Right-click the ZIP → **Extract All…** → **Extract**. Don't run it from inside the ZIP.
   If extracting stops with *"path too long"*, extract to a short folder instead, such as `C:\JetRacerSim`.

## 2 · Start the simulator (every time)

Open the extracted **`JetRacerSim-Windows`** folder and double-click **`Start JetRacer Simulator.bat`**.

- If Windows shows *"Windows protected your PC"*: click **More info → Run anyway** (once).
- Your browser opens the simulator. The very first start takes about half a minute.
- Keep the black window open while you work; **close it to quit**.
- If the browser doesn't open by itself, go to **http://localhost:8765**.

Other files in the folder:

| File | What it does |
|---|---|
| `Check my laptop.bat` | Tests the GPU and the simulator. Run it if something seems wrong |
| `Open the notebooks (code).bat` | The same steps as Python code, exactly as on the real JetRacer (needs an NVIDIA GPU) |

## Where your work is saved

In the folder's **`notebooks`** subfolder: your images in `road_following_A` (and `_B`) and your trained model
**`road_following_model.pth`**. Hand in or back up those.

## If something goes wrong

| You see | Do this |
|---|---|
| *without a GPU* in `Check my laptop.bat`, on a laptop with an NVIDIA card | Update the NVIDIA driver (GeForce Experience or nvidia.com/drivers) |
| *Visual C++ Redistributable* in the black window | Install it from https://aka.ms/vs/17/release/vc_redist.x64.exe, then start again |
| A second black window says *already running* | Fine: it just reopens the simulator that is already running |
| Slow or jerky | Plug in the charger (laptops slow the GPU on battery) and close games or other GPU-heavy apps |
| Anything else | Take a screenshot of the black window and send it to your instructor |

---

### Mac or Linux

- **Linux:** download `JetRacerSim-Linux.tar.gz`, extract it, and run `./start-jetracer-simulator.sh`
  (Ubuntu 22.04 or newer).
- **Mac:** there is no ready-made package. Install [Miniforge](https://github.com/conda-forge/miniforge), then in the
  simulator's source folder run `./setup_mac_linux.sh` once and `./start_mac_linux.sh` to start. It runs on the
  CPU, so training is slower.
