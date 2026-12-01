"""Write a URDF calibrated to this arm, so LeRobot's joint angles give the real tip position.

LeRobot measures each joint from the middle of its calibration sweep (mid); the URDF measures it
from the arm-straight-out pose (zero_ticks.json). They differ by a constant per joint:

    q_urdf = q_lerobot + c,    c = (mid - zero) * 360 / 4096

For each arm joint this script
  - rotates the joint <origin> by c about the joint axis, since
    origin * Rot(axis, q_lerobot + c) = [origin * Rot(axis, c)] * Rot(axis, q_lerobot);
  - sets the joint limits to this arm's calibration range plus --margin-deg (default 1 deg);
    --urdf-limits keeps the original URDF limits instead (shifted by -c).
The gripper, the geometry and the original URDF stay untouched.

Re-run after lerobot-calibrate or after re-recording zero_ticks.json, from the repo root:
    uv run tools/make_arm_urdf.py [--robot-id my_arm] [--out models/SO101/my_arm.urdf]
"""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from conveyor import hardware as h

SRC = Path("models/SO101/so101_new_calib.urdf")
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
CAL_DIR = Path("~/.cache/huggingface/lerobot/calibration/robots/so_follower").expanduser()


def offsets_rad(calibration: dict) -> dict:
    """c per arm joint [rad], such that q_urdf = q_lerobot + c (see the module docstring)."""
    zero = dict(zip(h.JOINTS, h.load_zero()))  # ticks in the URDF zero pose
    out = {}
    for j in ARM:
        mid = (calibration[j]["range_min"] + calibration[j]["range_max"]) / 2  # ticks where LeRobot reads 0
        # angle from the URDF zero pose to LeRobot's 0, measured in URDF angle (ticks -> rad)
        out[j] = (mid - zero[j]) * h.RAD_PER_TICK
    return out


def calibration_limits_rad(calibration: dict, margin_deg: float) -> dict:
    """This arm's real joint range [rad] in the new URDF's angle (= LeRobot degrees), widened by margin_deg.

    The original URDF limits are generic and 1-5 deg narrower than the real range at one end. With
    differential IK the hard limit q + dq in [lower, upper] is infeasible whenever the arm starts
    outside it. The calibration sweep is what the
    arm can physically reach, and LeRobot writes it into the motors' position-limit registers, so
    the margin cannot drive past a stop.
    """
    margin = np.deg2rad(margin_deg)
    out = {}
    for j in ARM:
        lo, hi = calibration[j]["range_min"], calibration[j]["range_max"]
        mid = (lo + hi) / 2
        to_rad = lambda t: np.deg2rad((t - mid) * 360 / 4095)  # LeRobot MotorNormMode.DEGREES
        out[j] = (to_rad(lo) - margin, to_rad(hi) + margin)
    return out


def fmt(v):
    return " ".join(f"{x:.9g}" for x in v)


def shift_joint(joint: ET.Element, c: float, limits: tuple | None = None) -> None:
    """Make the joint read q_lerobot instead of q_urdf = q_lerobot + c.

    origin -> origin * Rot(axis, c): the extra rotation by c happens before the joint's own rotation,
    so Rot(axis, c) * Rot(axis, q_lerobot) = Rot(axis, q_urdf). xyz is unchanged (the rotation is
    about the joint axis, which passes through the joint frame's origin).
    """
    origin = joint.find("origin")
    rpy = [float(x) for x in origin.get("rpy", "0 0 0").split()]
    axis = np.array([float(x) for x in joint.find("axis").get("xyz").split()])
    # URDF rpy: R = Rz(yaw) Ry(pitch) Rx(roll) = scipy extrinsic "xyz"
    R = Rotation.from_euler("xyz", rpy) * Rotation.from_rotvec(axis / np.linalg.norm(axis) * c)
    origin.set("rpy", fmt(R.as_euler("xyz")))

    limit = joint.find("limit")
    if limits is not None:  # this arm's real range, already in q_lerobot
        limit.set("lower", f"{limits[0]:.9g}")
        limit.set("upper", f"{limits[1]:.9g}")
    else:
        # keep the original URDF limits physically in place: q_urdf in [lower, upper]  <=>
        # q_lerobot in [lower - c, upper - c]
        for k in ("lower", "upper"):
            limit.set(k, f"{float(limit.get(k)) - c:.9g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot-id", default="my_arm")
    ap.add_argument("--out", default="models/SO101/my_arm.urdf")
    ap.add_argument("--urdf-limits", action="store_true",
                    help="keep the original URDF limits (shifted by c) instead of the calibration range")
    ap.add_argument("--margin-deg", type=float, default=1.0, help="widen the calibration range by this")
    args = ap.parse_args()

    calibration = json.loads((CAL_DIR / f"{args.robot_id}.json").read_text())
    c = offsets_rad(calibration)
    limits = None if args.urdf_limits else calibration_limits_rad(calibration, args.margin_deg)

    tree = ET.parse(SRC, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    root = tree.getroot()
    joints = {j.get("name"): j for j in root.findall("joint")}
    for name in ARM:
        shift_joint(joints[name], c[name], None if limits is None else limits[name])
        lo, hi = (float(joints[name].find("limit").get(k)) for k in ("lower", "upper"))
        print(f"{name:14} c = {np.rad2deg(c[name]):+6.2f} deg   limits [{np.rad2deg(lo):+7.1f}, {np.rad2deg(hi):+7.1f}] deg")

    root.insert(0, ET.Comment(
        f" Generated by tools/make_arm_urdf.py from {SRC.name}, {args.robot_id}.json and zero_ticks.json: "
        f"joint zero = LeRobot calibration zero. Do not edit by hand. "))
    ET.indent(tree, space="  ")
    tree.write(args.out, encoding="utf-8", xml_declaration=True)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
