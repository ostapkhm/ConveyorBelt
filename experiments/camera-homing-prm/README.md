# Part 2: Camera home pose routine

Code for the post [Camera home pose routine](https://ostapkhm.github.io/blog/projects/so101-conveyor/log/camera-homing-prm/):
bringing the SO-101 wrist camera back to the same view with PRM planning, path pruning and
steady-state error correction.

Run everything from the repo root. Hardware setup (serial port, LeRobot calibration, zero ticks) is in the
[main README](../../README.md#hardware).

| Script | Hardware | What it does |
|---|---|---|
| `prm_sim.py` | no | Plans through the roadmap in simulation and records the motion, with or without pruning. |
| `home_real.py` | **moves the arm**, camera | Plans around the conveyor, moves the real arm to two poses, corrects the final error and saves a wrist-camera snapshot. |

The planner itself is in [`src/conveyor/planning/`](../../src/conveyor/planning/): `prm.py` (sampling,
collision checks against the MuJoCo scene, pruning) and `a_star.py` (graph search).

## Roadmap

Both scripts use `assets/unweighted_roadmap.npz` (10,000 samples, `k = 5`, unit joint weights, seed 42).
If it doesn't exist, the first run builds and saves it, which takes a while; later runs load it.

## Planning in simulation

```bash
uv run python experiments/camera-homing-prm/prm_sim.py            # pruned path
uv run python experiments/camera-homing-prm/prm_sim.py --detour   # raw roadmap path
```

Plans from `(0.8, 0.3, 0, 0.2, -0.1, 0)` to `(0, 0.3, 0, 0.2, -0.1, 0)`. This query has a free straight line,
so the script always goes through the roadmap to show what it returns: the detour (`--detour`) or the path
after greedy pruning. It saves `assets/motion_prm_redundant.mp4` or `assets/motion_prm_pruned.mp4` and prints
the error of the reached pose.

## Homing on hardware

```bash
uv run python experiments/camera-homing-prm/home_real.py
```

**Moves the arm.** For each goal (`home`, then `target`, set in `main()`):

1. Plan from the current pose: a straight line if it is collision-free, otherwise a pruned path through the roadmap.
2. Ask for confirmation (Enter = go, `q` = abort), then follow the path with quintic time scaling.
3. Re-command the goal plus the accumulated error until every joint is within 2 ticks (outer loop, up to 10 iterations).
4. Print the goal and reached pose in radians and ticks.

The goals are set for my camera view and scene. Record your own with `real_to_sim.py`
(saved to `assets/poses.json`) and paste them into `main()`.

At the end it saves a wrist-camera frame to `assets/snapshots/`. Torque turns off when the script exits,
so hold the arm before pressing the final Enter.

Needs `assets/zero_ticks.json` from Part 1 (`experiments/sim-real-calibration/real_to_sim.py`).
