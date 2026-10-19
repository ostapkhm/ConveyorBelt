"""Open the conveyor scene in the interactive MuJoCo viewer.

Run: uv run python experiments/sim-real-calibration/view_scene.py
"""

import time

from conveyor.scene import build_model

import mujoco
import mujoco.viewer


def main():
    model = build_model()
    data = mujoco.MjData(model)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(model.opt.timestep)

if __name__ == "__main__":
    main()
