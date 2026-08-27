import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import imageio.v2 as imageio

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco

from recorder import Recorder
 
np.set_printoptions(precision=3, suppress=True, linewidth=100)



def move_to(model, data, q_1, T, scaling_function, recorder=None, **kwargs):
    """Consider only new configuration, not new position as for now."""
    # TODO: add motion in task space

    profile = kwargs.get("profile", True)
    out_dir = kwargs.get("out_dir", "assets")
    plot_path = out_dir / Path(kwargs.get("plot_path", "profile.png"))

    os.makedirs(out_dir, exist_ok=True)
    log_v, log_a = [], []

    dt = model.opt.timestep

    # get actuators configuration indexes
    jids = [model.actuator_trnid[a, 0] for a in range(model.nu)]
    adr = np.array([model.jnt_qposadr[j] for j in jids])
    dof = np.array([model.jnt_dofadr[j] for j in jids])

    # get current configuration for actuator-driven joints
    q_0 = data.qpos[adr].copy()
    q_1 = np.asarray(q_1, dtype=float)

    n_steps = int(T / dt) + 1

    # helper to avoid DRY
    def step_and_log(s_t=None):
        if s_t is not None:
            data.ctrl[:] = q_0 * (1 - s_t) + q_1 * s_t
        mujoco.mj_step(model, data)
        log_v.append(data.qvel[dof].copy())
        log_a.append(data.qacc[dof].copy())
        if recorder is not None:
            recorder.capture(data)

    # interpolation
    for step in range(n_steps):
        u = min(step * dt / T, 1.0)
        step_and_log(scaling_function(u))

    # wait additional time to settle PD controller
    for _ in range(int(n_steps * 0.2) + 1):
        step_and_log()

    if profile:
        vel = np.array(log_v)
        acc = np.array(log_a)
        t = np.arange(len(vel)) * dt

        # select furthest moving joint
        j = int(np.argmax(np.abs(q_1 - q_0)))

        print(f"joint {model.actuator(j).name}  "
            f"peak |vel| {np.max(np.abs(vel[:, j])):.3f} rad/s"
            f"   peak |acc| {np.max(np.abs(acc[:, j])):.1f} rad/s^2")

        _, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
        ax[0].plot(t, vel[:, j]); ax[0].set_ylabel("vel (rad/s)"); ax[0].grid(alpha=0.3)
        ax[1].plot(t, acc[:, j]); ax[1].set_ylabel("acc (rad/s^2)")
        ax[1].set_xlabel("sim time (s)"); ax[1].grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(plot_path, dpi=130)
        print(f"saved {plot_path}")


def main():
    XML_COMPLETE_SCENE_PATH = Path("models/scene.xml")

    # Check the output path
    model = mujoco.MjModel.from_xml_path(str(XML_COMPLETE_SCENE_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    for i in range(model.njnt):
        print(i, model.joint(i).name, model.jnt_qposadr[i], model.jnt_range[i])

    print("-" * 80)
    for i in range(model.nu):
        print(i, model.actuator(i).name)

    T = 5
    q_1 = np.array([0, 0, 0, 1.5, 2.3, 0])
    quintic = lambda u: u**3 * (10 - 15*u + 6*u**2)
    linear = lambda u: u

    scaling_function = quintic

    with Recorder(model, camera="back") as rec:
        move_to(model, data, q_1, T, scaling_function, recorder=rec,
                plot_path="profile_quintic.png")
        rec.save("assets/quintic_motion.mp4")

if __name__ == "__main__":
    main()
