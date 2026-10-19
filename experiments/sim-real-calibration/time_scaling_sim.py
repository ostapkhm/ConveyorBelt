"""Linear vs. quintic time scaling in simulation; saves videos and profile plots to assets/.

Run: uv run python experiments/sim-real-calibration/time_scaling_sim.py
"""

import os
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco

from conveyor.paths import ASSETS
from conveyor.scene import build_model
from conveyor.sim import Recorder, move_to
from conveyor.time_scaling import linear, quintic


def main():
    time_scaling_dict = {'linear': linear, 'quintic': quintic}
    T = 1
    q_1 = np.array([0, 0, 0, 1.5, 2.3, 0])

    for func_name, func in time_scaling_dict.items():
        model = build_model()

        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        with Recorder(model, camera="back", fps=120) as rec:
            move_to(model, data, q_1, T, func, recorder=rec,
                    plot_path=f"profile_{func_name}.png")
            rec.save(ASSETS / f"motion_{func_name}.mp4", fps=30)



if __name__ == "__main__":
    main()
