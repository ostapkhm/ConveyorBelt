"""Simulation helpers: video recording, timed moves, and the error of a reached pose."""

import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import imageio.v2 as imageio

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco

from conveyor.hardware import TICKS_PER_RAD
from conveyor.paths import ASSETS


class Recorder:
    def __init__(self, model, camera="back", fps=30, height=480, width=640):
        self.renderer = mujoco.Renderer(model, height, width)
        self.camera = camera
        self.fps = fps
        self.frames = []
        self.t0 = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.renderer.close()
        return False

    def capture(self, data):
        if self.t0 is None:
            self.t0 = data.time
        if len(self.frames) < (data.time - self.t0) * self.fps:
            self.renderer.update_scene(data, self.camera)
            self.frames.append(self.renderer.render())

    def save(self, path, fps=None):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        imageio.mimwrite(path, self.frames, fps=fps or self.fps)
        print(f"saved {path}  ({len(self.frames)} frames)")


def move_to(model, data, q_1, T, scaling_function, recorder=None, hz=30, **kwargs):
    """Consider only new configuration, not new position as for now."""
    # TODO: add motion in task space

    profile = kwargs.get("profile", True)
    out_dir = kwargs.get("out_dir", ASSETS)
    plot_path = out_dir / Path(kwargs.get("plot_path", "profile.png"))

    os.makedirs(out_dir, exist_ok=True)
    log_v, log_a, log_q, log_c = [], [], [], []

    dt = model.opt.timestep

    # Get actuators configuration indexes
    jids = [model.actuator_trnid[a, 0] for a in range(model.nu)]
    adr = np.array([model.jnt_qposadr[j] for j in jids])
    dof = np.array([model.jnt_dofadr[j] for j in jids])

    # Get current configuration for actuator-driven joints
    q_0 = data.qpos[adr].copy()
    q_1 = np.asarray(q_1, dtype=float)

    n_steps = int(T / dt) + 1
    ctrl_every = int(round((1 / hz) / dt))

    # Non-interpolated version of step_and_log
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

    # Interpolated version; helper to avoid repetition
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

    # Interpolation
    for step in range(n_steps):
        step_and_log(step)

    # Wait additional time to settle PD controller
    for _ in range(int(n_steps * 0.2) + 1):
        step_and_log()

    if profile:
        pos_act = np.array(log_q)
        pos_cmd = np.array(log_c)
        vel = np.array(log_v)
        acc = np.array(log_a)
        t = np.arange(len(vel)) * dt

        # Select furthest moving joint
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


def final_error(model, q_goal, q_reached, site="arm_gripperframe"):
    """Report joint-space and end-effector error between a goal and a reached pose.

    Works for simulated and hardware poses alike (both in MuJoCo radians).
    """
    data = mujoco.MjData(model)
    sid = model.site(site).id

    def tip(q):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        return data.site_xpos[sid].copy()

    q_goal, q_reached = np.asarray(q_goal), np.asarray(q_reached)
    err = q_reached - q_goal
    names = [model.joint(j).name.removeprefix("arm_") for j in range(model.njnt)]

    print(f"{'joint':<14}{'goal':>9}{'reached':>9}{'error':>9}{'ticks':>7}")
    for n, g, r, e in zip(names, q_goal, q_reached, err):
        print(f"{n:<14}{g:+9.4f}{r:+9.4f}{e:+9.4f}{e * TICKS_PER_RAD:+7.1f}")

    tip_err = tip(q_reached) - tip(q_goal)
    print(f"max |joint error| {np.abs(err).max():.4f} rad "
          f"({np.abs(err).max() * TICKS_PER_RAD:.1f} ticks)")
    print(f"{site} position error {np.linalg.norm(tip_err) * 1e3:.2f} mm "
          f"(dx, dy, dz = {np.round(tip_err * 1e3, 2)} mm)")
    return err, tip_err


def correct_sim(model, data, q_goal, iters=3, settle=0.3, tol_ticks=2):
    cmd = q_goal.copy()
    for _ in range(iters):
        err = q_goal - data.qpos
        if np.all(np.abs(err) * TICKS_PER_RAD < tol_ticks):
            break
        cmd += err
        data.ctrl[:] = cmd
        for _ in range(int(settle / model.opt.timestep)):
            mujoco.mj_step(model, data)
