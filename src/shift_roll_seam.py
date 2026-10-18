"""Move the wrist_roll encoder seam out of the joint's working range (run once).

Problem:
    The encoder counts 0..4095 and then jumps back to 0 (the "seam").
    wrist_roll's range 1255 -> 4095 -> 0 -> 1018 contains this jump,
    and in position mode the servo cannot move through it.

Fix:
    Shift where the encoder starts counting from zero (Homing_Offset), so the
    seam falls in 1018..1255, the band outside the joint's range. The working
    range becomes 119..3978, without a jump.

What gets updated:
    1. the servo registers Homing_Offset, Min_Position_Limit, Max_Position_Limit
    2. lerobot's calibration file (otherwise lerobot restores the old offset on connect)
    3. assets/zero_ticks.json, so every pose keeps the same angle q in MuJoCo
"""

import json
from dataclasses import replace
from pathlib import Path
import utils

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

MOTOR = "wrist_roll"
RES = 4096
ZERO_TICK_PATH = Path("assets/zero_ticks.json")

# Band outside wrist_roll's range
DEAD_LO, DEAD_HI = 1018, 1255
# The middle of that band becomes the new zero of the encoder
SHIFT = (DEAD_LO + DEAD_HI) // 2


def wrap_offset(off):
    """Bring an offset into the range the Homing_Offset register accepts (-2047..2047)."""
    off = (off + RES // 2) % RES - RES // 2
    return max(-2047, min(2047, off))


def main():
    cfg = SO101FollowerConfig(port="/dev/so101_follower", id="my_arm")
    with SO101Follower(cfg) as robot:
        bus = robot.bus
        cal = robot.calibration[MOTOR]

        # Safety: a range other than the full 0..4095 means the shift was already done
        if (cal.range_min, cal.range_max) != (0, RES - 1):
            raise SystemExit(f"{MOTOR} range is already {cal.range_min}..{cal.range_max}; "
                             "looks shifted, not touching it.")

        # Only the wrist goes limp; the rest of the arm keeps holding its pose
        bus.disable_torque(MOTOR)
        before = bus.read("Present_Position", MOTOR, normalize=False)
        old_off = cal.homing_offset

        def write_wrist(c):
            """Write the three calibration registers of wrist_roll and nothing else."""
            bus.write("Homing_Offset", MOTOR, c.homing_offset, normalize=False)
            bus.write("Min_Position_Limit", MOTOR, c.range_min, normalize=False)
            bus.write("Max_Position_Limit", MOTOR, c.range_max, normalize=False)
            robot.calibration[MOTOR] = c      # keep lerobot's copy in sync

        # The offset sign convention isn't documented, so try both signs and keep
        # the one that shifts the reading by SHIFT
        for sign in (+1, -1):
            new_off = wrap_offset(old_off + sign * SHIFT)
            new_cal = replace(cal, homing_offset=new_off,
                              range_min=(DEAD_HI - SHIFT) % RES,
                              range_max=(DEAD_LO - SHIFT) % RES)
            write_wrist(new_cal)
            after = bus.read("Present_Position", MOTOR, normalize=False)
            if abs(((before - after) % RES) - SHIFT) <= 3:
                break
            print(f"sign {sign:+d} moved {before} -> {after}, trying the other sign")
        else:
            # Neither sign worked: put the original calibration back
            write_wrist(cal)
            raise SystemExit("could not shift the seam; original calibration restored")

        robot._save_calibration()
        print(f"{MOTOR}: offset {old_off} -> {new_off}, position {before} -> {after}, "
              f"range {new_cal.range_min}..{new_cal.range_max}")

    # Every reading is now SHIFT ticks lower, so move the MuJoCo zero by the same amount
    zero = json.loads(ZERO_TICK_PATH.read_text())
    zero[MOTOR] = (zero[MOTOR] - SHIFT) % RES
    ZERO_TICK_PATH.write_text(json.dumps(zero, indent=2))
    print(f"{ZERO_TICK_PATH}: {MOTOR} zero -> {zero[MOTOR]}")


if __name__ == "__main__":
    main()