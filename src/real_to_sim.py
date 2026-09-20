import json
import sys
import time
from pathlib import Path

import numpy as np
import mujoco
import mujoco.viewer

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from build_scene import build_model

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex",
          "wrist_flex", "wrist_roll", "gripper"]

RAD_PER_TICK = 2 * np.pi / 4096
ZERO_TICK_PATH = Path("assets/zero_ticks.json")

OVERRIDE = {"wrist_roll": (1255, 1018)}


def find_zero(robot, model, data):
    mujoco.mj_forward(model, data)
    with mujoco.viewer.launch_passive(model, data) as v:
        v.sync()
        input("Pose the real arm to match the viewer, then press Enter: ")
        raw = robot.bus.sync_read("Present_Position", normalize=False)

    zero = {j: raw[j] for j in JOINTS}
    ZERO_TICK_PATH.parent.mkdir(parents=True, exist_ok=True)
    ZERO_TICK_PATH.write_text(json.dumps(zero, indent=2))
    print(f"Saved {ZERO_TICK_PATH}")
    return zero


def map_calibration_to_mujoco(robot, zero):
    for name, cal in robot.bus.calibration.items():
        res = robot.bus.model_resolution_table[robot.bus.motors[name].model]
        z = zero[name]

        lo_tick, hi_tick = OVERRIDE.get(name, (cal.range_min, cal.range_max))
        span = (hi_tick - lo_tick) % res
        lo = ((lo_tick - z + res // 2) % res - res // 2) * 2 * np.pi / res
        hi = lo + span * 2 * np.pi / res

        print(f"{name:<16} [{min(lo, hi):+.4f}, {max(lo, hi):+.4f}]")


def mirror(robot, model, data, zero):
    print("calibration in effect:")
    for name, cal in robot.bus.calibration.items():
        print(f"  {name:<16} range [{cal.range_min}, {cal.range_max}]"
              f"  drive_mode={cal.drive_mode}, home_offset={cal.homing_offset}")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        print("\n" + "  ".join(f"{j[:9]:>9}" for j in JOINTS) + "   (ticks)")
        last = None
        while viewer.is_running():
            raw = robot.bus.sync_read("Present_Position", normalize=False)
            ticks = np.array([raw[j] for j in JOINTS])

            if last is None or np.abs(ticks - last).max() > 2:
                print("  ".join(f"{v}" for v in ticks))
                last = ticks

            data.qpos[:] = (ticks - np.array([zero[j] for j in JOINTS])) * RAD_PER_TICK
            mujoco.mj_forward(model, data)
            viewer.sync()
            time.sleep(0.02)


def main():
    cfg = SO101FollowerConfig(port="/dev/so101_follower", id="my_arm")
    model = build_model()
    data = mujoco.MjData(model)

    with SO101Follower(cfg) as robot:
        robot.bus.disable_torque()

        if ZERO_TICK_PATH.exists():
            zero = json.loads(ZERO_TICK_PATH.read_text())
            print(f"Loaded {ZERO_TICK_PATH}")
        else:
            zero = find_zero(robot, model, data)

        if len(sys.argv) > 1 and sys.argv[1] == "ranges":
            map_calibration_to_mujoco(robot, zero)
        else:
            mirror(robot, model, data, zero)


if __name__ == "__main__":
    main()