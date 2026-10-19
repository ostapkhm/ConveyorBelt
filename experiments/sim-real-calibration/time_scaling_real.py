"""Linear vs. quintic time scaling on the real arm (moves the arm); saves plots to assets/test/.

Uses lerobot's normalized joint units (degrees), not conveyor.hardware.

Run: uv run python experiments/sim-real-calibration/time_scaling_real.py
"""

import time
import numpy as np
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import savgol_filter

from conveyor.paths import ASSETS
from conveyor.time_scaling import linear, quintic


JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex",
          "wrist_flex", "wrist_roll", "gripper"]

def read_q(robot):
    obs = robot.get_observation()
    return np.array([obs[f"{j}.pos"] for j in JOINTS])

def as_array(target):
    """Dict with '.pos' keys -> array in JOINTS order."""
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

        # Refresh the setpoint on its own schedule
        if now >= next_ctrl:
            u = min(elapsed / T, 1.0)
            q = q_0 + (q_1 - q_0) * scaling_function(u)
            sent = robot.send_action({f"{j}.pos": v for j, v in zip(JOINTS, q)})
            q = as_array(sent)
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


def profile(t, T, cmd, act, name, plot_path):
    j = int(np.argmax(np.abs(cmd[-1] - cmd[0])))
    is_gripper = JOINTS[j] == "gripper"

    convert = (lambda x: x) if is_gripper else np.radians
    unit = "unit" if is_gripper else "rad"

    pos_cmd = convert(cmd[:, j])
    pos_act = convert(act[:, j])
    dt_mean = np.mean(np.diff(t))
    vel = savgol_filter(pos_act, 11, 3, deriv=1, delta=dt_mean)
    acc = savgol_filter(pos_act, 11, 3, deriv=2, delta=dt_mean)
    err = pos_act - pos_cmd

    print(f"  joint {JOINTS[j]}  peak |vel| {np.abs(vel).max():.3f} {unit}/s"
          f"   peak |err| {np.abs(err).max():.3f} {unit}"
          f"   final err {err[-1]:+.3f} {unit}")

    i_T = np.argmin(np.abs(t - T))
    print(f"error at t={t[i_T]:.3f}: {err[i_T]:+.4f} rad")

    vel_raw = np.gradient(pos_act, t)
    acc_raw = np.gradient(vel_raw, t)

    _, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)

    ax[0].plot(t, pos_cmd, "--", drawstyle="steps-post", label="commanded")
    ax[0].plot(t, pos_act, label="actual")
    ax[0].set_ylabel(f"pos ({unit})")

    ax[1].plot(t, vel_raw, c="0.7", lw=0.5, label="raw")
    ax[1].plot(t, vel, label="Savitzky-Golay")
    ax[1].set_ylabel(f"vel ({unit}/s)")

    ax[2].plot(t, acc_raw, c="0.7", lw=0.5, label="raw")
    ax[2].plot(t, acc, label="Savitzky-Golay")
    ax[2].set_ylabel(f"acc ({unit}/s²)")
    ax[2].set_xlabel("wall time (s)")

    for a in ax:
        a.axvline(T, ls=":", c="gray", lw=1)
        a.legend(fontsize=8)
        a.grid(alpha=0.3)

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=130)
    plt.close()
    print(f"  saved {plot_path}")


def main():
    cfg = SO101FollowerConfig(port="/dev/so101_follower", id="my_arm")

    T = 1.0

    out_dir = ASSETS / "test"
    out_dir.mkdir(parents=True, exist_ok=True)

    q_initial = as_array({f"{j}.pos": 0.0 for j in JOINTS})

    q_target = as_array({
        **{f"{j}.pos": 0.0 for j in JOINTS},
        "wrist_flex.pos": np.rad2deg(1.5),
        "wrist_roll.pos": np.rad2deg(2.3),
    })

    with SO101Follower(cfg) as robot:
        print("calibration in effect:")
        for name, cal in robot.bus.calibration.items():
            print(f"  {name:<16} range [{cal.range_min}, {cal.range_max}]"
                  f"  drive_mode={cal.drive_mode}")

        q_start = read_q(robot)
        print(f"\nstart pose: {np.round(q_start, 1)}")

        move_to_real(robot, q_initial, T=2*T, scaling_function=quintic)

        for label, fn in [("linear", linear), ("quintic", quintic)]:
            input(f"\npress ENTER to run {label} (T={T}) ...")
            print(f"{label}:")
            t, cmd, act = move_to_real(robot, q_target, T=T, scaling_function=fn)
            profile(t, T,cmd, act, label, out_dir / f"real_{label}.png")

            input("press ENTER to return to zero ...")
            move_to_real(robot, q_initial, T=T, scaling_function=quintic)

        move_to_real(robot, q_start, T=2*T, scaling_function=quintic)


if __name__ == "__main__":
    main()
