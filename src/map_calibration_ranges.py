from lerobot.motors import MotorNormMode
import numpy as np
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig


def _degrees(raw, cal, res):
    mid = (cal.range_min + cal.range_max) / 2
    return (raw - mid) * 2*np.pi / (res - 1)

def map_cliabration_to_mujoco():
    cfg = SO101FollowerConfig(port="/dev/ttyACM0", id="my_arm")

    with SO101Follower(cfg) as robot:
        for name, cal in robot.bus.calibration.items():
            motor = robot.bus.motors[name]
            res = robot.bus.model_resolution_table[motor.model]
            lo_norm = _degrees(cal.range_min, cal, res)
            hi_norm = _degrees(cal.range_max, cal, res)

            print(name, lo_norm, hi_norm)


def main():
    map_cliabration_to_mujoco()

if __name__ == "__main__":
    main()