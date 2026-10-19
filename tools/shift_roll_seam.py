"""Move the wrist_roll encoder seam out of the joint's range. Run once.

Think of the encoder as a dial with 4096 ticks: the count goes up and then jumps
from 4095 back to 0 (the "seam"). If the wrist moves across the seam, the reading
jumps and the servo goes the long way round. On my arm the range was
1255 -> 4095 -> 0 -> 1018, so the seam was in the middle of it.

The end stops block a small part of the dial that the wrist never reaches
(the "blocked band", on my arm 1018..1255). We cannot move the end stops, but we
can rotate the numbering of the dial (Homing_Offset) so the seam lands inside
the blocked band. The wrist then never meets it.

Steps:
    1. Turn the wrist by hand from one end stop to the other; the script records
       every tick it passes.
    2. The widest run of ticks never reached is the blocked band.
    3. Shift Homing_Offset so the seam sits in the middle of the blocked band,
       as far as possible from both end stops. The range then has no jump
       (on my arm 119..3978). If the seam is already in the blocked band,
       nothing is changed.

Updated:
    - servo registers Homing_Offset, Min_Position_Limit, Max_Position_Limit
    - lerobot's calibration file (otherwise lerobot restores the old offset on connect)
    - assets/zero_ticks.json, so every pose keeps the same angle q in MuJoCo

Run: uv run python tools/shift_roll_seam.py
"""

import threading
import time
from dataclasses import replace

import numpy as np
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

from conveyor import hardware

MOTOR = "wrist_roll"
RES = hardware.RESOLUTION

# Narrowest blocked band worth putting the seam in (ticks)
MIN_GAP = 20


def wrap_offset(off):
    """Bring an offset into the range Homing_Offset accepts (-2047..2047)."""
    off = (off + RES // 2) % RES - RES // 2
    return max(-2047, min(2047, off))


def record_range(bus):
    """Record every tick the wrist passes while turned by hand; stop on Enter."""
    done = threading.Event()
    threading.Thread(target=lambda: (input(), done.set()), daemon=True).start()

    visited = np.zeros(RES, dtype=bool)
    prev = int(bus.read("Present_Position", MOTOR, normalize=False))
    visited[prev] = True
    while not done.is_set():
        tick = int(bus.read("Present_Position", MOTOR, normalize=False))
        # Mark the ticks passed between two reads (the short way round)
        step = (tick - prev) % RES
        if step > RES // 2:
            step -= RES
        start, n = (prev, step) if step >= 0 else (tick, -step)
        visited[(start + np.arange(n + 1)) % RES] = True
        prev = tick
        print(f"\r  position {tick:4d}   visited {visited.sum():4d} / {RES} ticks", end="", flush=True)
        time.sleep(0.01)
    print()
    return visited


def largest_gap(visited):
    """Find the blocked band: the widest run of ticks never visited.

    Returns (last visited tick before it, first visited tick after it, width).
    """
    ticks = np.flatnonzero(visited)
    nxt = np.roll(ticks, -1)
    widths = (nxt - ticks) % RES - 1
    i = int(np.argmax(widths))
    return int(ticks[i]), int(nxt[i]), int(widths[i])


def main():
    cfg = SO101FollowerConfig(port="/dev/so101_follower", id="my_arm")
    with SO101Follower(cfg) as robot:
        bus = robot.bus
        cal = robot.calibration[MOTOR]

        # Already shifted if the range is no longer the full 0..4095
        if (cal.range_min, cal.range_max) != (0, RES - 1):
            raise SystemExit(f"{MOTOR} range is already {cal.range_min}..{cal.range_max}; "
                             "looks shifted, not touching it.")

        # Record the range (only the wrist goes limp)
        bus.disable_torque(MOTOR)
        print(f"Turn {MOTOR} slowly from one end stop to the other, then press Enter.")
        visited = record_range(bus)

        # Find the blocked band
        blocked_lo, blocked_hi, width = largest_gap(visited)
        if visited.sum() < RES // 2 or width < MIN_GAP:
            raise SystemExit(f"visited {visited.sum()} ticks, largest blocked band {width} ticks; "
                             "turn the wrist all the way between the end stops and run again.")

        # If the band wraps past 4095 to reach blocked_hi, the seam is already in it
        if blocked_hi < blocked_lo:
            raise SystemExit(f"blocked band {blocked_lo}..{blocked_hi} already contains the seam; "
                             "range has no jump, nothing to do.")

        # Put the seam in the middle of the blocked band
        shift = (blocked_lo + blocked_hi) // 2
        new_min, new_max = (blocked_hi - shift) % RES, (blocked_lo - shift) % RES
        if input(f"Range {blocked_hi} -> 4095 -> 0 -> {blocked_lo}, "
                 f"blocked band {blocked_lo}..{blocked_hi}.\n"
                 f"Shift by {shift} ticks, new range {new_min}..{new_max}? "
                 "Hold the wrist still. [Enter = go, q = abort] ").strip().lower() == "q":
            return

        before = bus.read("Present_Position", MOTOR, normalize=False)
        old_off = cal.homing_offset

        def write_wrist(c):
            """Write wrist_roll's three calibration registers, nothing else."""
            bus.write("Homing_Offset", MOTOR, c.homing_offset, normalize=False)
            bus.write("Min_Position_Limit", MOTOR, c.range_min, normalize=False)
            bus.write("Max_Position_Limit", MOTOR, c.range_max, normalize=False)
            robot.calibration[MOTOR] = c

        # The sign of Homing_Offset isn't documented: try both, keep the one
        # that lowers the reading by `shift`
        for sign in (+1, -1):
            new_off = wrap_offset(old_off + sign * shift)
            new_cal = replace(cal, homing_offset=new_off, range_min=new_min, range_max=new_max)
            write_wrist(new_cal)
            after = bus.read("Present_Position", MOTOR, normalize=False)
            if abs(((before - after) % RES) - shift) <= 3:
                break
            print(f"sign {sign:+d} moved {before} -> {after}, trying the other sign")
        else:
            # Neither sign worked: restore the original calibration
            write_wrist(cal)
            raise SystemExit("could not shift the seam; original calibration restored")

        robot._save_calibration()
        print(f"{MOTOR}: offset {old_off} -> {new_off}, position {before} -> {after}, "
              f"range {new_cal.range_min}..{new_cal.range_max}")

    # Readings are now `shift` ticks lower, so move the MuJoCo zero by the same amount
    if not hardware.ZERO_TICK_PATH.exists():
        print(f"no {hardware.ZERO_TICK_PATH} yet; zero ticks recorded from now on are already shifted")
        return
    zero = hardware.load_zero().copy()
    i = hardware.JOINTS.index(MOTOR)
    zero[i] = (zero[i] - shift) % RES
    hardware.save_zero(zero)
    print(f"{hardware.ZERO_TICK_PATH}: {MOTOR} zero -> {int(zero[i])}")


if __name__ == "__main__":
    main()
