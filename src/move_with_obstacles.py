import time
from pathlib import Path

import numpy as np
import mujoco
import cv2
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

from prm import PRM
from build_scene import build_model
import utils

SNAPSHOT_DIR = Path("assets/snapshots")

def as_array(target):
    """dict with '.pos' keys -> array in JOINTS order."""
    if isinstance(target, dict):
        return np.array([target[f"{j}.pos"] for j in utils.JOINTS], dtype=float)
    return np.asarray(target, dtype=float)

def move_to_real(robot, q_1, T, scaling_function,
                 ctrl_hz=30.0, read_hz=500.0, settle=0.2):
    """Move from the current pose to q_1 in T seconds and log the motion.

    Two loops run in one:
      - commands: a new setpoint q(t) is sent every 1/ctrl_hz seconds,
      - readings: the joint positions are read every 1/read_hz seconds.
    Reading faster than commanding shows what the servo does between setpoints.
    Logging continues for settle * T seconds after the move ends.

    Timing uses absolute deadlines (t_start + k*dt), because each bus call takes
    time and a plain sleep(dt) would make the loop drift slower.

    Returns:
        t: (N,) time of each reading, s
        q_cmd: (N, 6) setpoint in effect at each reading, rad
        q_act: (N, 6) measured position, rad
    """

    q_0 = utils.read_q(robot)
    q_1 = as_array(q_1)

    ctrl_dt = 1.0 / ctrl_hz
    read_dt = 1.0 / read_hz
    n_reads = int(T * (1.0 + settle) * read_hz) + 1

    log_t, log_cmd, log_act = [], [], []

    t_start = time.perf_counter()
    next_ctrl = t_start
    q = q_0.copy()
    n_ctrl = 0

    for step in range(n_reads):
        now = time.perf_counter()
        elapsed = now - t_start

        # refresh the setpoint on its own schedule
        if now >= next_ctrl:
            u = min(elapsed / T, 1.0)
            q = q_0 + (q_1 - q_0) * scaling_function(u)
            utils.write_q(robot, q)
            next_ctrl += ctrl_dt
            n_ctrl += 1

        log_t.append(time.perf_counter() - t_start)
        log_cmd.append(q.copy())
        log_act.append(utils.read_q(robot))

        time.sleep(max(0.0, t_start + (step + 1) * read_dt - time.perf_counter()))

    t = np.array(log_t)
    achieved = len(t) / t[-1]
    print(f"  ctrl {n_ctrl / t[-1]:.1f} Hz ({n_ctrl} setpoints), "
          f"read {achieved:.0f} Hz (requested {read_hz:.0f}), "
          f"{achieved / ctrl_hz:.1f} samples per setpoint")

    return t, np.array(log_cmd), np.array(log_act)

def confirm(msg):
    """True to proceed, False to abort."""
    return input(f"{msg}  [Enter = go, q = abort] ").strip().lower() != "q"

def execute(robot, waypoints, profile, T_direct, max_speed=0.8):
    """Follow a planned path. waypoints[0] is the current pose and is skipped."""
    if len(waypoints) == 2:
        move_to_real(robot, waypoints[1], T=T_direct, scaling_function=profile)
        return
    for q_prev, q_next in zip(waypoints[:-1], waypoints[1:]):
        # estimate time intervals for each trajectory split
        T_seg = max(0.7, np.abs(q_next - q_prev).max() / max_speed)
        move_to_real(robot, q_next, T=T_seg, scaling_function=profile)

def wait_until_still(robot, tol_ticks=1, window=0.05, timeout=1.0):
    """Return the position once it changes by <= tol_ticks over `window` seconds."""
    prev = utils.read_q(robot)
    t_end = time.monotonic() + timeout
    while time.monotonic() < t_end:
        time.sleep(window)
        q = utils.read_q(robot)
        if np.all(np.abs(q - prev) * utils.TICKS_PER_RAD <= tol_ticks):
            return q
        prev = q
    return q

def correct_real(robot, q_goal, iters=10, gain=1.5, tol_ticks=2, max_step_ticks=40):
    """Outer loop controller. Re-command q_goal + accumulated error until every joint is within tol_ticks."""
    lim = max_step_ticks / utils.TICKS_PER_RAD
    cmd = q_goal.copy()
    q = wait_until_still(robot)
    for i in range(iters):
        err = q_goal - q
        print(f"  correction {i}: err (ticks) {np.round(err * utils.TICKS_PER_RAD).astype(int)}")
        if np.all(np.abs(err) * utils.TICKS_PER_RAD <= tol_ticks):
            break
        cmd += gain * np.clip(err, -lim, lim)
        utils.write_q(robot, cmd)
        q = wait_until_still(robot)
    return q

def report(robot, q_goal):
    goal_ticks = utils.q_to_ticks(q_goal)
    now_ticks = utils.read_ticks(robot).astype(int)
    q_now = utils.ticks_to_q(now_ticks)
    for i, j in enumerate(utils.JOINTS):
        cal = robot.bus.calibration[j]
        print(f"{j:<14} goal {q_goal[i]:+.3f} ({goal_ticks[i]:4d})  "
              f"now {q_now[i]:+.3f} ({now_ticks[i]:4d})  "
              f"limits [{cal.range_min}, {cal.range_max}]")

def snapshot(name, source=utils.CAMERA_SOURCE, warmup=15):
    """Grab one wrist-camera frame and save it."""
    cap = utils.open_camera(source)
    if cap is None:
        return None

    frame = None

    # wait for auto exposure to settle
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
    quintic = lambda u: u**3 * (10 - 15*u + 6*u**2)
    T = 2.0

    model = build_model()
    prm = PRM(model, mujoco.MjData(model))

    goals = [("home",   np.array([1.344, -0.835, 1.181, 0.648, 1.343, -1.088])),
             ("target", np.array([-0.91118,
      0.20095,
      -0.18254,
      1.59841,
      2.2212,
      -0.15186]))]

    with SO101Follower(cfg) as robot:
        utils.print_calibration(robot)

        for name, q_goal in goals:
            q_now = utils.read_q(robot)
            waypoints = prm.plan(q_now, q_goal, roadmap_path="assets/unweighted_roadmap.npz")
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