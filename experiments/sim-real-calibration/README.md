# Part 1: Matching an SO-101 MuJoCo model to the real arm

Code for the post [Matching an SO-101 MuJoCo model to the real arm](https://ostapkhm.github.io/blog/projects/so101-conveyor/log/sim-real-calibration/):
mapping encoder counts to joint angles, tuning the PD actuator, and comparing linear vs. quintic
trajectories in simulation and on hardware.

Run everything from the repo root. Hardware setup (serial port, LeRobot calibration) is in the
[main README](../../README.md#hardware).

| Script | Hardware | What it does |
|---|---|---|
| `view_scene.py` | no | Opens the conveyor scene in the interactive MuJoCo viewer. |
| `real_to_sim.py` | arm (torque off), camera | Records the zero ticks on the first run, then mirrors the real arm in the viewer. `ranges` prints the LeRobot joint ranges in MuJoCo radians. |
| `time_scaling_sim.py` | no | Linear vs. quintic move in simulation. |
| `time_scaling_real.py` | **moves the arm** | The same move on the real arm, logged at a higher rate than it is commanded. |

## 1. Kinematic correspondence

```bash
uv run python experiments/sim-real-calibration/real_to_sim.py
```

- **First run:** the viewer shows the model's zero pose. Pose the real arm to match it and press Enter
  in the terminal; the ticks are saved to `assets/zero_ticks.json`.
- **Afterwards:** the viewer follows the real arm. Enter (in the viewer or the camera window) saves the
  pose and a wrist-camera frame to `assets/poses.json` and `assets/pose_XX.png`; `q` in the camera window (or closing the viewer) quits.

```bash
uv run python experiments/sim-real-calibration/real_to_sim.py ranges
```

prints the joint ranges used for `range` and `ctrlrange` in `models/SO101/so101_new_calib.xml`.

## 2-3. Time scaling in simulation

```bash
uv run python experiments/sim-real-calibration/time_scaling_sim.py
```

Moves `wrist_flex` and `wrist_roll` to `(1.5, 2.3)` rad in `T = 1` s with each time scaling and saves
`assets/motion_{linear,quintic}.mp4` and `assets/profile_{linear,quintic}.png`
(commanded vs. actual position, velocity and acceleration).

## 4. Simulation vs. hardware

```bash
uv run python experiments/sim-real-calibration/time_scaling_real.py
```

**Moves the arm.** Goes to LeRobot's zero (the middle of each joint's range), then runs the linear and the quintic move (Enter before each),
and returns to the start pose. Setpoints are sent at 30 Hz and positions read at up to 500 Hz,
so the response between setpoints is visible. Plots are saved to `assets/test/real_{linear,quintic}.png`.

This script uses LeRobot's normalized joint units (degrees), not `conveyor.hardware`, and does not need
`zero_ticks.json`.
