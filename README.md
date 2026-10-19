# ConveyorBelt

An [SO-101](https://github.com/TheRobotStudio/SO-ARM100) arm and a conveyor belt, in MuJoCo and on hardware.
The goal is a pick-and-place task on a moving belt, used to study how different policies
(imitation learning, reinforcement learning, world models) behave in **quasi-dynamic** environments:
objects drift past on the belt, but the motion is slow and follows a velocity/acceleration
profile controlled by an external servo.

The project is written up as a dev log: [SO-101 + Conveyor Belt](https://ostapkhm.github.io/blog/projects/so101-conveyor/).
Each post has a matching folder in `experiments/`:

| Part | Post | Code |
|---|---|---|
| 1 | [Matching an SO-101 MuJoCo model to the real arm](https://ostapkhm.github.io/blog/projects/so101-conveyor/log/sim-real-calibration/) | [`experiments/sim-real-calibration`](experiments/sim-real-calibration/) |
| 2 | [Camera home pose routine](https://ostapkhm.github.io/blog/projects/so101-conveyor/log/camera-homing-prm/) | [`experiments/camera-homing-prm`](experiments/camera-homing-prm/) |

## Layout

```
src/conveyor/          shared library (installed as the `conveyor` package)
  paths.py             repo root, assets/ and models/ paths
  scene.py             MuJoCo scene: conveyor, stand and the SO-101
  sim.py               video recording, timed moves, reached-pose error
  hardware.py          real arm: encoder ticks <-> MuJoCo radians, joint I/O, wrist camera
  time_scaling.py      linear and quintic time scaling
  planning/            PRM planner and A* search
experiments/           one folder per blog post
tools/                 one-off hardware utilities
models/SO101/          SO-101 MJCF and meshes
assets/                generated locally (videos, plots, roadmaps, calibration); not in the repo
```

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ostapkhm/ConveyorBelt.git
cd ConveyorBelt
uv sync
```

`uv sync` installs the dependencies and the `conveyor` package in editable mode.
Run scripts from the repo root with `uv run python <script>`.

### Simulation only

No hardware needed:

```bash
uv run python experiments/sim-real-calibration/view_scene.py      # interactive viewer
uv run python experiments/camera-homing-prm/prm_sim.py            # PRM video in assets/
```

### Hardware

- **Arm:** SO-101 follower (6 x STS3215), controlled through [LeRobot](https://github.com/huggingface/lerobot).
- **Camera:** WowRobo 2MP USB camera on the wrist. The scripts open it as OpenCV device `2`
  (`CAMERA_SOURCE` in `src/conveyor/hardware.py`). To find yours, run `uv run lerobot-find-cameras opencv`:
  it lists the cameras and saves a frame from each to `outputs/captured_images/`.
- **Conveyor:** 50 x 12 cm belt driven by a separate STS3215.

1. **Serial port.** The scripts expect the arm at `/dev/so101_follower`. Add a udev rule,
   e.g. `/etc/udev/rules.d/99-usb-serial.rules`, with your adapter's serial number
   (`udevadm info -a -n /dev/ttyACM0 | grep serial`):

   ```
   SUBSYSTEM=="tty", ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="55d3", ATTRS{serial}=="<serial>", SYMLINK+="so101_follower"
   ```

   then `sudo udevadm control --reload-rules && sudo udevadm trigger`.

2. **LeRobot calibration** with the id the scripts use:

   ```bash
   uv run lerobot-calibrate --robot.type=so101_follower --robot.port=/dev/so101_follower --robot.id=my_arm
   ```

3. **Zero ticks.** The first run of `experiments/sim-real-calibration/real_to_sim.py` asks you to pose
   the arm like the viewer and saves `assets/zero_ticks.json`. Every script that maps the real arm to
   MuJoCo needs this file. Pose the arm carefully, otherwise the mapping from hardware to simulation (and vice versa) is wrong.

4. **Encoder seam (only if needed).** If `wrist_roll`'s range crosses the encoder's 4095 -> 0 jump,
   the reading jumps there and the servo goes the long way round. `tools/shift_roll_seam.py` moves
   the jump out of the range (run once; it asks you to turn the wrist by hand between the end stops).

5. **Joint ranges.** The ranges in `models/SO101/so101_new_calib.xml` are from my arm.
   Run `uv run python experiments/sim-real-calibration/real_to_sim.py ranges` and replace them with yours.

6. **Belt servo** (to be released)

## Credits

- The SO-101 model in `models/SO101/` is from
  [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100/tree/main/Simulation/SO101),
  licensed under Apache-2.0 (see [`models/SO101/LICENSE`](models/SO101/LICENSE)).
  `so101_new_calib.xml` is modified: the header lists the changes.
  `models/SO101/README.md` is the upstream README, so it mentions files that are not in this repo.
- The wrist camera mount meshes (`cam_mount_*.stl`) are my own models.

## License

MIT (see [`LICENSE`](LICENSE)), except `models/SO101/`, which keeps its Apache-2.0 license.
