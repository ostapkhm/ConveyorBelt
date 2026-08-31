import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco

from recorder import Recorder
from build_scene import build_model
 
np.set_printoptions(precision=3, suppress=True, linewidth=100)



def move_to(model, data, q_1, T, scaling_function, recorder=None, hz=30, **kwargs):
    """Consider only new configuration, not new position as for now."""
    # TODO: add motion in task space

    profile = kwargs.get("profile", True)
    out_dir = kwargs.get("out_dir", "assets")
    plot_path = out_dir / Path(kwargs.get("plot_path", "profile.png"))

    os.makedirs(out_dir, exist_ok=True)
    log_v, log_a, log_q, log_c = [], [], [], []

    dt = model.opt.timestep

    # get actuators configuration indexes
    jids = [model.actuator_trnid[a, 0] for a in range(model.nu)]
    adr = np.array([model.jnt_qposadr[j] for j in jids])
    dof = np.array([model.jnt_dofadr[j] for j in jids])

    # get current configuration for actuator-driven joints
    q_0 = data.qpos[adr].copy()
    q_1 = np.asarray(q_1, dtype=float)

    n_steps = int(T / dt) + 1
    ctrl_every = int(round((1 / hz) / dt))

    # # non interpolated controls
    # def step_and_log(step=None):
    #     # ctrl held constant between refreshes -- zero-order hold, as on the bus
    #     if step is not None and step % ctrl_every == 0:
    #         u = min(step * dt / T, 1.0)
    #         data.ctrl[:] = q_0 + (q_1 - q_0) * scaling_function(u)
    #     mujoco.mj_step(model, data)
    #     log_q.append(data.qpos[adr].copy())
    #     log_c.append(data.ctrl.copy())
    #     log_v.append(data.qvel[dof].copy())
    #     log_a.append(data.qacc[dof].copy())
    #     if recorder is not None:
    #         recorder.capture(data)

    # helper to avoid DRY
    def step_and_log(step=None):
        if step is not None:
            k = step // ctrl_every
            u0 = min(k * ctrl_every * dt / T, 1.0)
            u1 = min((k + 1) * ctrl_every * dt / T, 1.0)
            frac = (step % ctrl_every) / ctrl_every
            u = u0 + (u1 - u0) * frac
            data.ctrl[:] = q_0 + (q_1 - q_0) * scaling_function(u)
        mujoco.mj_step(model, data)
        log_q.append(data.qpos[adr].copy())
        log_c.append(data.ctrl.copy())
        log_v.append(data.qvel[dof].copy())
        log_a.append(data.qacc[dof].copy())
        if recorder is not None:
            recorder.capture(data)

    # interpolation
    for step in range(n_steps):
        step_and_log(step)

    # wait additional time to settle PD controller
    for _ in range(int(n_steps * 0.2) + 1):
        step_and_log()

    if profile:
        pos_act = np.array(log_q)
        pos_cmd = np.array(log_c)
        vel = np.array(log_v)
        acc = np.array(log_a)
        t = np.arange(len(vel)) * dt

        # select furthest moving joint
        j = int(np.argmax(np.abs(q_1 - q_0)))
        err = pos_act[:, j] - pos_cmd[:, j]
        i_T = int(T / dt)

        print(f"joint {model.actuator(j).name}  "
              f"peak |vel| {np.max(np.abs(vel[:, j])):.3f} rad/s"
              f"   peak |acc| {np.max(np.abs(acc[:, j])):.1f} rad/s^2")
        print(f"  err at t=T {err[i_T]:+.4f} rad   final err {err[-1]:+.4f} rad")

        _, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
        ax[0].plot(t, pos_cmd[:, j], "--", label="commanded")
        ax[0].plot(t, pos_act[:, j], label="actual")
        ax[0].set_ylabel("pos (rad)"); ax[0].legend()
        ax[1].plot(t, vel[:, j]); ax[1].set_ylabel("vel (rad/s)")
        ax[2].plot(t, acc[:, j]); ax[2].set_ylabel("acc (rad/s²)")
        ax[2].set_xlabel("sim time (s)")
        for a in ax:
            a.axvline(T, ls=":", c="gray", lw=1)
            a.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(plot_path, dpi=130)
        plt.close()
        print(f"saved {plot_path}")


def main():
    quintic = lambda u: u**3 * (10 - 15*u + 6*u**2)
    linear = lambda u: u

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
            rec.save(f"assets/motion_{func_name}.mp4", fps=30)



if __name__ == "__main__":
    main()
