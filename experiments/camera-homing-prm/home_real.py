"""Move the real arm to two fixed poses along PRM paths (moves the arm), correct the final
pose with an outer loop, and save a wrist-camera snapshot.

Run: uv run python experiments/camera-homing-prm/home_real.py
"""

import time

import numpy as np
import mujoco
import cv2
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

from conveyor import hardware
from conveyor.hardware import move_to_real, wait_until_still
from conveyor.paths import ASSETS
from conveyor.planning.prm import PRM
from conveyor.scene import build_model
from conveyor.time_scaling import quintic

SNAPSHOT_DIR = ASSETS / "snapshots"

def confirm(msg):
    """True to proceed, False to abort."""
    return input(f"{msg}  [Enter = go, q = abort] ").strip().lower() != "q"

def execute(robot, waypoints, profile, T_direct, max_speed=0.8):
    """Follow a planned path. waypoints[0] is the current pose and is skipped."""
    if len(waypoints) == 2:
        move_to_real(robot, waypoints[1], T=T_direct, scaling_function=profile)
        return
    for q_prev, q_next in zip(waypoints[:-1], waypoints[1:]):
        # Estimate time intervals for each trajectory split
        T_seg = max(0.7, np.abs(q_next - q_prev).max() / max_speed)
        move_to_real(robot, q_next, T=T_seg, scaling_function=profile)

def correct_real(robot, q_goal, iters=10, gain=1.5, tol_ticks=2, max_step_ticks=40):
    """Outer loop controller. Re-command q_goal + accumulated error until every joint is within tol_ticks."""
    lim = max_step_ticks / hardware.TICKS_PER_RAD
    cmd = q_goal.copy()
    q = wait_until_still(robot)
    for i in range(iters):
        err = q_goal - q
        print(f"  correction {i}: err (ticks) {np.round(err * hardware.TICKS_PER_RAD).astype(int)}")
        if np.all(np.abs(err) * hardware.TICKS_PER_RAD <= tol_ticks):
            break
        cmd += gain * np.clip(err, -lim, lim)
        hardware.write_q(robot, cmd)
        q = wait_until_still(robot)
    return q

def report(robot, q_goal):
    goal_ticks = hardware.q_to_ticks(q_goal)
    now_ticks = hardware.read_ticks(robot).astype(int)
    q_now = hardware.ticks_to_q(now_ticks)
    for i, j in enumerate(hardware.JOINTS):
        cal = robot.bus.calibration[j]
        print(f"{j:<14} goal {q_goal[i]:+.3f} ({goal_ticks[i]:4d})  "
              f"now {q_now[i]:+.3f} ({now_ticks[i]:4d})  "
              f"limits [{cal.range_min}, {cal.range_max}]")

def snapshot(name, source=hardware.CAMERA_SOURCE, warmup=15):
    """Grab one wrist-camera frame and save it."""
    cap = hardware.open_camera(source)
    if cap is None:
        return None

    frame = None

    # Wait for auto exposure to settle
    for _ in range(warmup):
        ok, grabbed = cap.read()
        if ok:
            frame = grabbed
    cap.release()
    if frame is None:
        print("no frame from camera")
        return None

    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    path = SNAPSHOT_DIR / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.png"
    cv2.imwrite(str(path), frame)
    print(f"saved {path}")
    return path


def main():
    cfg = SO101FollowerConfig(port="/dev/so101_follower", id="my_arm")
    T = 2.0

    model = build_model()
    prm = PRM(model, mujoco.MjData(model))

    goals = [("home",   np.array([1.344, -0.835, 1.181, 0.648, 1.343, -1.088])),
             ("target", np.array([-0.91118, 0.20095, -0.18254, 1.59841, 2.2212, -0.15186]))]

    with SO101Follower(cfg) as robot:
        hardware.print_calibration(robot)

        for name, q_goal in goals:
            q_now = hardware.read_q(robot)
            waypoints = prm.plan(q_now, q_goal, roadmap_path=ASSETS / "unweighted_roadmap.npz")
            route = ("direct" if len(waypoints) == 2
                     else f"around obstacles via {len(waypoints) - 2} roadmap nodes")
            if not confirm(f"\nMove to {name}: {route}."):
                break
            execute(robot, waypoints, quintic, T_direct=T)

            correct_real(robot, q_goal)
            report(robot, q_goal)

        snapshot("final")
        input("\nHold the arm: torque turns off when the script exits. Press Enter to release.")

if __name__ == "__main__":
    main()