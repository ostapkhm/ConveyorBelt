"""Live MuJoCo view of the HIL-SERL action pipeline (debug tool only).

Registered as an after_step hook on the action pipeline (see SIM_VIEW in run_env.py).
Once per env tick it poses the MuJoCo arm from the measured follower joints, using the
same ticks -> radians mapping as experiments/sim-real-calibration/real_to_sim.py, and draws:

    translucent green box   scene workspace (the EE bounds)
    yellow sphere           follower EE according to the pipeline's FK (URDF, LeRobot degrees)
    red sphere              EE target before the box (EEReferenceAndDelta)
    green sphere            EE target after the box (EEBoundsAndSafety) = what IK gets
    blue sphere             where the leader asks to go (leader EE + clutch offset), intervening only

The yellow sphere should sit on the gripper tip. If it doesn't, LeRobot's degree zero and your
calibrated MuJoCo zero disagree, and the bounds are checked in a slightly wrong frame;
the console prints that distance about once per second.

SPACE / s / r / Esc pressed in the viewer window are forwarded to the leader's KeyboardEvents,
so the viewer can keep focus.
"""

import mujoco
import mujoco.viewer
import numpy as np

from lerobot.lerobot_types import TransitionKey
from lerobot.teleoperators.utils import TeleopEvents as E
from leader_follower_step import LeaderFollowerProcessorStep

from conveyor import hardware

# GLFW key codes -> characters understood by KeyboardEvents._on_press
_KEYS = {32: " ", 83: "s", 82: "r", 256: "\x1b"}

_YELLOW = (1.0, 0.85, 0.0, 1.0)
_RED = (0.9, 0.1, 0.1, 0.8)
_GREEN = (0.1, 0.8, 0.2, 0.9)
_BLUE = (0.2, 0.4, 1.0, 0.9)
_BOX = (0.0, 1.0, 0.0, 0.08)


class SimView:
    def __init__(self, action_proc, robot, teleop, model, kinematics, ee_site="arm_gripperframe", base="arm_base"):
        self.steps = action_proc.steps
        self.bus = robot.bus
        self.kin = kinematics
        self.model = model
        self.data = mujoco.MjData(model)
        self.qadr = [model.jnt_qposadr[model.joint(f"arm_{j}").id] for j in hardware.JOINTS]
        self.base = model.body(base).id
        self.ws = model.geom("workspace").id
        self.site = model.site(ee_site).id
        self.lf = next((s for s in self.steps if isinstance(s, LeaderFollowerProcessorStep)), None)
        self.keys = getattr(teleop, "keyboard_events", None)
        self.tick = {}
        self.n = 0
        self.failed = False
        self.viewer = mujoco.viewer.launch_passive(
            model, self.data, key_callback=self._on_key if self.keys is not None else None
        )

    # ----- keyboard -----
    def _on_key(self, keycode):
        ch = _KEYS.get(keycode)
        if ch is not None:
            self.keys._on_press(ch)

    # ----- conversions -----
    def _to_mujoco(self, pos: dict) -> np.ndarray:
        """LeRobot normalized joints {"<motor>.pos": v} -> MuJoCo radians (via raw ticks)."""
        ids = {self.bus.motors[j].id: float(pos[f"{j}.pos"]) for j in hardware.JOINTS}
        raw = self.bus._unnormalize(ids)  # exact inverse of what LeRobot read
        id_to_name = {m.id: n for n, m in self.bus.motors.items()}
        ticks = {id_to_name[i]: t for i, t in raw.items()}
        return hardware.ticks_to_q([ticks[j] for j in hardware.JOINTS])

    def _fk(self, pos: dict) -> np.ndarray:
        q = np.array([pos[f"{j}.pos"] for j in hardware.JOINTS], dtype=float)
        return self.kin.forward_kinematics(q)[:3, 3]

    # ----- hook -----
    def __call__(self, idx, tr):
        if not self.viewer.is_running():
            return
        try:
            self._record(idx, tr)
        except Exception as e:
            if not self.failed:
                print(f"SimView error at step {idx} ({type(self.steps[idx]).__name__}): {e!r}")
                self.failed = True

    def _record(self, idx, tr):
        step = type(self.steps[idx]).__name__
        a = tr.get(TransitionKey.ACTION)
        t = self.tick
        if idx == 0:
            t.clear()
            t["follower"] = dict(tr[TransitionKey.OBSERVATION])
            lead = (tr.get(TransitionKey.COMPLEMENTARY_DATA) or {}).get("teleop_action")
            t["leader"] = dict(lead) if isinstance(lead, dict) else None
        elif step == "AddTeleopEventsAsInfoStep":
            t["intervening"] = bool((tr.get(TransitionKey.INFO) or {}).get(E.IS_INTERVENTION, False))
        elif step == "EEReferenceAndDelta":
            t["target"] = np.array([a["ee.x"], a["ee.y"], a["ee.z"]])
        elif step == "EEBoundsAndSafety":
            t["clipped"] = np.array([a["ee.x"], a["ee.y"], a["ee.z"]])
        if idx == len(self.steps) - 1:
            self._render()

    def _render(self):
        t, m, d = self.tick, self.model, self.data
        q = self._to_mujoco(t["follower"])
        fk_ee = self._fk(t["follower"])
        desired = None
        if t.get("intervening") and t.get("leader") and self.lf is not None and self.lf._offset is not None:
            desired = self._fk(t["leader"]) + self.lf._offset

        with self.viewer.lock():
            d.qpos[self.qadr] = q
            mujoco.mj_kinematics(m, d)
            R, p = d.xmat[self.base].reshape(3, 3), d.xpos[self.base]

            def world(x):
                # arm base frame -> world, inverse of workspace_bounds()
                return p + R @ x

            scn = self.viewer.user_scn
            scn.ngeom = 0
            self._add(scn, mujoco.mjtGeom.mjGEOM_BOX, m.geom_size[self.ws], d.geom_xpos[self.ws],
                      d.geom_xmat[self.ws], _BOX)
            self._sphere(scn, world(fk_ee), 0.008, _YELLOW)
            if "target" in t:
                self._sphere(scn, world(t["target"]), 0.010, _RED)
            if "clipped" in t:
                self._sphere(scn, world(t["clipped"]), 0.007, _GREEN)
            if desired is not None:
                self._sphere(scn, world(desired), 0.007, _BLUE)
            gap = np.linalg.norm(world(fk_ee) - d.site_xpos[self.site])
        self.viewer.sync()

        self.n += 1
        if self.n % 10 == 1:
            print(f"[sim_view] pipeline FK vs MuJoCo gripper tip: {gap * 1000:.1f} mm")

    @staticmethod
    def _sphere(scn, pos, r, rgba):
        SimView._add(scn, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([r, 0, 0]), pos, np.eye(3).ravel(), rgba)

    @staticmethod
    def _add(scn, geom_type, size, pos, mat, rgba):
        if scn.ngeom >= scn.maxgeom:
            return
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], geom_type, np.asarray(size, dtype=float),
                            np.asarray(pos, dtype=float), np.asarray(mat, dtype=float).ravel(),
                            np.asarray(rgba, dtype=np.float32))
        scn.ngeom += 1

    def close(self):
        if self.viewer.is_running():
            self.viewer.close()
