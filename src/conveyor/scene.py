"""MuJoCo scene: the conveyor (drive section, belt, stand) with the SO-101 arm on the stand."""

import os
import numpy as np
os.environ["MUJOCO_GL"] = "glfw"

import mujoco

from conveyor.paths import MODELS

np.set_printoptions(precision=3, suppress=True, linewidth=100)


# Hard-coded constants for the XML scene layout
BOX1_DIMS = np.array([0.05, 0.09, 0.05])   # Drive section
BOX2_DIMS = np.array([0.5, 0.13, 0.056])   # Belt
BOX3_DIMS = np.array([0.14, 0.13, 0.076])   # Stand


def compute_layout():
    pos1 = BOX1_DIMS / 2.0 + np.array([BOX2_DIMS[0] - 0.75*BOX1_DIMS[0], -BOX1_DIMS[1], 0])
    pos2 = BOX2_DIMS / 2.0
    pos3 = pos2 + np.array([
        0.0,
        -BOX2_DIMS[1] / 2.0 - BOX3_DIMS[1] / 2.0,
        -pos2[2] + BOX3_DIMS[2] / 2.0,
    ])
    return pos1, pos2, pos3


def compute_workspace_layout(z_extra=0.1):
    """Box around drive + belt + stand, extended z_extra above the top: (pos, half_size)."""
    centres = np.array(compute_layout())
    halves = np.array([BOX1_DIMS, BOX2_DIMS, BOX3_DIMS]) / 2.0
    lo = (centres - halves).min(axis=0)
    hi = (centres + halves).max(axis=0)
    hi[2] += z_extra
    return (lo + hi) / 2.0, (hi - lo) / 2.0

def arm_mount_pose():
    _, _, pos3 = compute_layout()
    pos = np.array([
        pos3[0],
        pos3[1] - BOX3_DIMS[1] / 3.0,
        pos3[2] + BOX3_DIMS[2] / 2.0,
    ])
    euler_deg = np.array([0.0, 0.0, 90.0])
    return pos, euler_deg

def fmt(a):
    return " ".join(f"{x:.6g}" for x in a)

def build_scene_xml():
    pos1, pos2, pos3 = compute_layout()
    ws_pos, ws_size = compute_workspace_layout()
    
    xml = f"""
    <mujoco model="conveyor_scene">
        <compiler angle="radian"/>
        <asset>
            <texture name="scene_grid_tex" type="2d" builtin="checker"
                    rgb1=".1 .2 .3" rgb2=".2 .3 .4" width="300" height="300"/>
            <material name="scene_grid" texture="scene_grid_tex" texrepeat="8 8"
                    texuniform="true" reflectance=".2"/>

            <material name="scene_dark"  rgba="0.2 0.2 0.2 1"/>
            <material name="scene_green" rgba="0.1 0.5 0.2 1"/>
            <material name="scene_gray"  rgba="0.4 0.4 0.4 1"/>
        </asset>

        <worldbody>
            <light name="scene_top" pos="0.3 0.1 0.8" dir="0 0 -1" directional="true"/>
            <geom name="ground" type="plane" size="1 1 0.05" material="scene_grid"/>

            <body name="conveyor">
                <geom name="drive"    type="box" size="{fmt(BOX1_DIMS / 2)}"
                        pos="{fmt(pos1)}" material="scene_dark"/>
                <geom name="belt"     type="box" size="{fmt(BOX2_DIMS / 2)}"
                        pos="{fmt(pos2)}" material="scene_green"/>
                <geom name="stand" type="box" size="{fmt(BOX3_DIMS / 2)}"
                        pos="{fmt(pos3)}" material="scene_gray"/>
                <geom name="workspace" type="box" size="{fmt(ws_size)}" pos="{fmt(ws_pos)}"
                        contype="0" conaffinity="0" group="3" rgba="0 1 0 0.1"/>
            </body>
            <site name="origin_x" type="capsule" fromto="0 0 0  0.1 0 0"
                    size="0.003" rgba="1 0 0 1"/>
            <site name="origin_y" type="capsule" fromto="0 0 0  0 0.1 0"
                    size="0.003" rgba="0 1 0 1"/>
            <site name="origin_z" type="capsule" fromto="0 0 0  0 0 0.1"
                    size="0.003" rgba="0 0 1 1"/>
            <camera name="back" pos="0.5 0.8 0.5" xyaxes="-0.9587 0.2845 0  -0.1401 -0.4722 0.8703"/>
        </worldbody>
    </mujoco>
    """
    return xml


def attach_arm(conveyor_scene, arm_scene):
    """Mount the SO-101 arm onto the stand."""
    pos, euler_deg = arm_mount_pose()

    frame = conveyor_scene.worldbody.add_frame(
        name="arm_mount",
        pos=pos.tolist(),
        euler=np.deg2rad(euler_deg).tolist(),
    )

    arm_root = arm_scene.worldbody.bodies[0]

    # Add prefix so that added objects cannot collide with names already in the scene
    try:
        frame.attach_body(arm_root, prefix="arm_")
    except (AttributeError, TypeError):
        conveyor_scene.attach(arm_scene, prefix="arm_", frame=frame)

    return conveyor_scene.compile()

def build_model():
    scene = mujoco.MjSpec.from_string(build_scene_xml())
    arm = mujoco.MjSpec.from_file(str(MODELS / "SO101" / "so101_new_calib.xml"))
    return attach_arm(scene, arm)
