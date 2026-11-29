"""Test scene: an empty workspace box with the SO-101 arm at the centre of one face.

The arm base sits at the world origin, on the ground, facing +x (its zero-pose direction).
The box spans
    x in [0, L]        in front of the arm
    y in [-W/2, W/2]   centred on the arm
    z in [0, H]        from the ground up
so the arm is at the centre of the box's -x face (on its bottom edge). Set WORKSPACE_DIMS
to the measured physical workspace. The geom is called "workspace" and the arm body
"arm_base", so conveyor.safety.workspace_bounds works on this model as on the conveyor scene.

View it and print the bounds in the arm base frame:
    uv run python -m conveyor.test_scene
"""

import os

import numpy as np

os.environ.setdefault("MUJOCO_GL", "glfw")

import mujoco

from conveyor.paths import MODELS

WORKSPACE_DIMS = np.array([0.30, 0.40, 0.25])  # L (x, forward), W (y, sideways), H (z, up) [m]


def fmt(a):
    return " ".join(f"{x:.6g}" for x in a)


def compute_workspace_layout():
    """(pos, half_size) of the workspace box."""
    half = WORKSPACE_DIMS / 2.0
    return np.array([half[0], 0.0, half[2]]), half


def build_scene_xml():
    ws_pos, ws_size = compute_workspace_layout()
    return f"""
    <mujoco model="test_scene">
        <compiler angle="radian"/>
        <asset>
            <texture name="scene_grid_tex" type="2d" builtin="checker"
                    rgb1=".1 .2 .3" rgb2=".2 .3 .4" width="300" height="300"/>
            <material name="scene_grid" texture="scene_grid_tex" texrepeat="8 8"
                    texuniform="true" reflectance=".2"/>
        </asset>

        <worldbody>
            <light name="scene_top" pos="0.2 0 0.8" dir="0 0 -1" directional="true"/>
            <geom name="ground" type="plane" size="1 1 0.05" material="scene_grid"/>
            <geom name="workspace" type="box" size="{fmt(ws_size)}" pos="{fmt(ws_pos)}"
                    contype="0" conaffinity="0" rgba="0 1 0 0.15"/>
            <site name="origin_x" type="capsule" fromto="0 0 0  0.1 0 0" size="0.003" rgba="1 0 0 1"/>
            <site name="origin_y" type="capsule" fromto="0 0 0  0 0.1 0" size="0.003" rgba="0 1 0 1"/>
            <site name="origin_z" type="capsule" fromto="0 0 0  0 0 0.1" size="0.003" rgba="0 0 1 1"/>
        </worldbody>
    </mujoco>
    """


def attach_arm(scene, arm):
    """Mount the SO-101 at the origin, facing +x."""
    frame = scene.worldbody.add_frame(name="arm_mount", pos=[0, 0, 0])
    try:
        frame.attach_body(arm.worldbody.bodies[0], prefix="arm_")
    except (AttributeError, TypeError):
        scene.attach(arm, prefix="arm_", frame=frame)
    return scene.compile()


def build_model():
    scene = mujoco.MjSpec.from_string(build_scene_xml())
    arm = mujoco.MjSpec.from_file(str(MODELS / "SO101" / "so101_new_calib.xml"))
    return attach_arm(scene, arm)


if __name__ == "__main__":
    import mujoco.viewer

    from conveyor.safety import workspace_bounds

    model = build_model()
    print("workspace bounds (arm base frame):", workspace_bounds(model))
    mujoco.viewer.launch(model)
