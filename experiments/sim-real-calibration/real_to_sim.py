"""Map the real arm to MuJoCo. On the first run, records the zero ticks.

  no argument: mirror the real arm in the viewer; Enter saves the pose to assets/poses.json
  ranges:      print the joint ranges in MuJoCo radians

Run: uv run python experiments/sim-real-calibration/real_to_sim.py [ranges]
"""

import json
import sys
import time

import numpy as np
import mujoco
import mujoco.viewer
import cv2

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from conveyor import hardware
from conveyor.paths import ASSETS
from conveyor.scene import build_model

POSES_PATH = ASSETS / "poses.json"

# Different enter chars in OpenCV and MuJoCo viewer
KEY_ENTER_CV = (13, 10)
KEY_ENTER_GLFW = (257, 335)

def find_zero(robot, model, data):
    mujoco.mj_forward(model, data)
    with mujoco.viewer.launch_passive(model, data) as v:
        v.sync()
        input("Pose the real arm to match the viewer, then press Enter: ")
        ticks = hardware.read_ticks(robot)

    hardware.save_zero(ticks)
    print(f"Saved {hardware.ZERO_TICK_PATH}")

def map_calibration_to_mujoco(robot):
    cals = [robot.bus.calibration[j] for j in hardware.JOINTS]
    lo_ticks = np.array([c.range_min for c in cals])
    hi_ticks = np.array([c.range_max for c in cals])

    span = (hi_ticks - lo_ticks) % hardware.RESOLUTION
    lo = hardware.ticks_to_q(lo_ticks)
    hi = lo + span * hardware.RAD_PER_TICK

    for name, a, b in zip(hardware.JOINTS, lo, hi):
        print(f"{name:<16} [{min(a, b):+.4f}, {max(a, b):+.4f}]")

def save_pose(q, ticks, frame):
    """Append the current configuration (MuJoCo radians) to POSES_PATH."""
    poses = json.loads(POSES_PATH.read_text()) if POSES_PATH.exists() else []
    name = f"pose_{len(poses) + 1:02d}"

    entry = {"name": name,
             "q": [round(float(v), 5) for v in q],
             "ticks": {j: int(t) for j, t in zip(hardware.JOINTS, ticks)},
             "time": time.strftime("%Y-%m-%d %H:%M:%S")}

    if frame is not None:
        image = POSES_PATH.parent / f"{name}.png"
        cv2.imwrite(str(image), frame)
        entry["image"] = image.name

    poses.append(entry)
    POSES_PATH.parent.mkdir(parents=True, exist_ok=True)
    POSES_PATH.write_text(json.dumps(poses, indent=2))
    print(f"saved {name}: {np.round(q, 3)}  ({len(poses)} in {POSES_PATH})")


def mirror(robot, model, data):
    hardware.print_calibration(robot)
    cap = hardware.open_camera()

    save_requested = False

    def on_key(keycode):
        nonlocal save_requested
        if keycode in KEY_ENTER_GLFW:
            save_requested = True

    print("\nEnter (in the camera or viewer window) saves the pose, q quits.")
    try:
        with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
            print("\n" + "  ".join(f"{j[:9]:>9}" for j in hardware.JOINTS) + "   (ticks)")
            last, frame = None, None
            while viewer.is_running():
                ticks = hardware.read_ticks(robot)

                if last is None or np.abs(ticks - last).max() > 2:
                    print("  ".join(f"{int(v)}" for v in ticks))
                    last = ticks

                q = hardware.ticks_to_q(ticks)
                data.qpos[:] = q
                mujoco.mj_forward(model, data)
                viewer.sync()

                if cap is not None:
                    ok, grabbed = cap.read()
                    if ok:
                        frame = grabbed
                        cv2.imshow("wrist camera", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in KEY_ENTER_CV:
                        save_requested = True
                    elif key == ord("q"):
                        break
                else:
                    time.sleep(0.02)

                if save_requested:
                    save_pose(q, ticks, frame)
                    save_requested = False
    finally:
        if cap is not None:
            cap.release()
            cv2.destroyAllWindows()


def main():
    cfg = SO101FollowerConfig(port="/dev/so101_follower", id="my_arm")
    model = build_model()
    data = mujoco.MjData(model)

    with SO101Follower(cfg) as robot:
        robot.bus.disable_torque()

        if hardware.ZERO_TICK_PATH.exists():
            print(f"Loaded {hardware.ZERO_TICK_PATH}")
        else:
            find_zero(robot, model, data)

        if len(sys.argv) > 1 and sys.argv[1] == "ranges":
            map_calibration_to_mujoco(robot)
        else:
            mirror(robot, model, data)


if __name__ == "__main__":
    main()
