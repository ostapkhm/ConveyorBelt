import time
import numpy as np
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from pathlib import Path
from prm import PRM
import mujoco
from build_scene import build_model


JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex",
          "wrist_flex", "wrist_roll", "gripper"]


def _q_params(robot):
    """Per-joint (mid_tick, rad_per_tick). Computed once, cached on the robot."""
    if not hasattr(robot, "_cached_q_params"):
        mid = np.empty(len(JOINTS))
        rad = np.empty(len(JOINTS))
        for i, name in enumerate(JOINTS):
            cal = robot.bus.calibration[name]
            res = robot.bus.model_resolution_table[robot.bus.motors[name].model]
            mid[i] = (cal.range_min + cal.range_max) / 2
            rad[i] = 2 * np.pi / res
        robot._cached_q_params = (mid, rad)
    return robot._cached_q_params


def read_q(robot):
    mid, rad = _q_params(robot)
    raw = robot.bus.sync_read("Present_Position", normalize=False)
    ticks = np.array([raw[j] for j in JOINTS], dtype=float)
    return (ticks - mid) * rad


def write_q(robot, q):
    mid, rad = _q_params(robot)
    ticks = np.round(mid + np.asarray(q) / rad).astype(int)
    robot.bus.sync_write("Goal_Position", dict(zip(JOINTS, ticks.tolist())), normalize=False)


def as_array(target):
    """dict with '.pos' keys -> array in JOINTS order."""
    if isinstance(target, dict):
        return np.array([target[f"{j}.pos"] for j in JOINTS], dtype=float)
    return np.asarray(target, dtype=float)


def move_to_real(robot, q_1, T, scaling_function,
                 ctrl_hz=30.0, read_hz=500.0, settle=0.2):
    """Interpolate from the current pose to q_1 over T seconds.

    Commanding and reading run on separate schedules. With ctrl_hz well below
    read_hz, several samples land between consecutive setpoints, which is what
    makes intra-refresh behaviour observable: at ctrl_hz == read_hz there is
    exactly one sample per setpoint and any ripple is unresolvable.

    Both loops use absolute deadlines rather than sleep(dt): each bus
    round-trip takes real time, so a fixed sleep accumulates drift.
    """
    q_0 = read_q(robot)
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
            write_q(robot, q)
            next_ctrl += ctrl_dt
            n_ctrl += 1

        log_t.append(time.perf_counter() - t_start)
        log_cmd.append(q.copy())
        log_act.append(read_q(robot))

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


def main():
    cfg = SO101FollowerConfig(port="/dev/so101_follower", id="my_arm")
    quintic = lambda u: u**3 * (10 - 15*u + 6*u**2)
    T = 2.0

    model = build_model()
    prm = PRM(model, mujoco.MjData(model))

    goals = [("home",   np.array([1.344, -0.835, 1.181, 0.648, 1.343, -1.088])),
             ("target", np.array([-1.61,  0.55,  0.2,   0.658, 0.0,    -1.088]))]

    with SO101Follower(cfg) as robot:
        print("calibration in effect:")
        for name, cal in robot.bus.calibration.items():
            print(f"  {name:<16} range [{cal.range_min}, {cal.range_max}]"
                  f"  drive_mode={cal.drive_mode}")

        for name, q_goal in goals:
            q_now = read_q(robot)
            waypoints = prm.plan(q_now, q_goal, roadmap_path="assets/unweighted_roadmap.npz")
            route = ("direct" if len(waypoints) == 2
                     else f"around obstacles via {len(waypoints) - 2} roadmap nodes")
            if not confirm(f"\nMove to {name}: {route}."):
                break
            execute(robot, waypoints, quintic, T_direct=T)

        input("\nHold the arm: torque turns off when the script exits. Press Enter to release.")

if __name__ == "__main__":
    main()
