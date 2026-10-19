"""Real SO-101 I/O: encoder ticks <-> MuJoCo radians, reading and writing joints,
the wrist camera, and timed moves on the arm."""

import json
import sys
import time
from functools import cache

import cv2
import numpy as np

from conveyor.paths import ASSETS


# ----- SO-101 related constants -----

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex",
          "wrist_flex", "wrist_roll", "gripper"]

# STS3215 counts per revolution
RESOLUTION = 4096
RAD_PER_TICK = 2 * np.pi / RESOLUTION
TICKS_PER_RAD = 1 / RAD_PER_TICK

ZERO_TICK_PATH = ASSETS / "zero_ticks.json"
# OpenCV index of the wrist camera (may differ); find it with lerobot-find-cameras opencv
CAMERA_SOURCE = 2

# ----------------------------------------

def print_calibration(robot):
    print("calibration in effect:")
    for name, cal in robot.bus.calibration.items():
        print(f"  {name:<16} range [{cal.range_min}, {cal.range_max}]"
              f"  drive_mode={cal.drive_mode}, homing_offset={cal.homing_offset}")


# ----- Loading or saving zero ticks -----

@cache
def load_zero():
    """Zero ticks in JOINTS order, read from ZERO_TICK_PATH."""
    zero = json.loads(ZERO_TICK_PATH.read_text())
    return np.array([zero[j] for j in JOINTS], dtype=float)


def save_zero(ticks):
    ZERO_TICK_PATH.parent.mkdir(parents=True, exist_ok=True)
    ZERO_TICK_PATH.write_text(json.dumps(
        {j: int(t) for j, t in zip(JOINTS, ticks)}, indent=2))
    load_zero.cache_clear()


# ----- Conversion from encoder ticks to radians -----

def ticks_to_q(ticks):
    """Encoder ticks -> MuJoCo radians, wrapped to [-pi, pi)."""
    d = np.asarray(ticks, dtype=float) - load_zero()
    return ((d + RESOLUTION / 2) % RESOLUTION - RESOLUTION / 2) * RAD_PER_TICK


def q_to_ticks(q):
    """MuJoCo radians -> encoder ticks in [0, RESOLUTION)."""
    return ((load_zero() + np.round(np.asarray(q) * TICKS_PER_RAD)) % RESOLUTION).astype(int)


# ----- I/O utils -----

def read_ticks(robot):
    raw = robot.bus.sync_read("Present_Position", normalize=False)
    return np.array([raw[j] for j in JOINTS], dtype=float)


def read_q(robot):
    return ticks_to_q(read_ticks(robot))


def write_q(robot, q):
    robot.bus.sync_write("Goal_Position",
                         dict(zip(JOINTS, q_to_ticks(q).tolist())), normalize=False)


# ----- Camera utils -----

def open_camera(source=CAMERA_SOURCE):
    cap = (cv2.VideoCapture(source, cv2.CAP_V4L2) if sys.platform.startswith("linux")
           else cv2.VideoCapture(source))
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        print(f"camera {source!r} not available")
        return None
    return cap


def as_array(target):
    """Dict with '.pos' keys -> array in JOINTS order."""
    if isinstance(target, dict):
        return np.array([target[f"{j}.pos"] for j in JOINTS], dtype=float)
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

def wait_until_still(robot, tol_ticks=1, window=0.05, timeout=1.0):
    """Return the position once it changes by <= tol_ticks over `window` seconds."""
    prev = read_q(robot)
    t_end = time.monotonic() + timeout
    while time.monotonic() < t_end:
        time.sleep(window)
        q = read_q(robot)
        if np.all(np.abs(q - prev) * TICKS_PER_RAD <= tol_ticks):
            return q
        prev = q
    return q
