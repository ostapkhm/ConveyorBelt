"""Debug log of the HIL-SERL pipelines: one JSON line per control tick (see DEBUG in run_env.py)."""

import json
import time

import numpy as np

from lerobot.processor import TransitionKey
from lerobot.teleoperators.utils import TeleopEvents as E
from lerobot.utils.constants import OBS_STATE


def _r(x, n=4):
    return np.round(np.asarray(x, dtype=float), n).tolist()


class TickLogger:
    """Collects what every stage of a tick did and writes one JSON record per tick.

    Register the object itself as after_step hook of the action pipeline and `on_env_step` as
    after_step hook of the env pipeline. Records are in the order of the recorded dataset: in record
    mode, (episode, step) is the same frame there, unless an episode was re-recorded.

    episode, step              counted from 0; the episode changes after every reset. If it changes
                               without done = true on the last record, the time limit ended it
    t, dt                      time of the tick and time since the previous one (s); dt is null on the
                               first tick of an episode. The state's velocities assume dt = 1 / fps
    state                      observation.state the policy saw on this tick, {name: value}, not
                               normalized
    follower_q / follower_ee   measured follower joints (deg, gripper 0..100) and their FK position (m),
                               arm base frame; read right before acting, so slightly newer than state
    ref_ee                     FK of the previous IK solution, the pose the action is added to
    leader_q / leader_ee       leader joints and FK position
    policy_action              action entering the pipeline, before the roll padding: gm.control_loop's
                               neutral [0,0,0,1] (4-D), or the policy's action in the actor
    intervening                IS_INTERVENTION after AddTeleopEventsAsInfoStep
    events                     other keys pressed since the last tick: success, failure, rerecord_episode, ...
    executed                   action after InterventionActionProcessorStep (what gets stored), 5-D
    reward, done               set by the success / failure keys
    ee_target / ee_clipped     EE target before / after the scene box
    ik_q                       joint targets sent to the follower: the IK solution (or the last pose if
                               the IK was infeasible) and the gripper target
    """

    def __init__(self, action_proc, env_proc, state_names, kinematics, motors, path):
        self.steps = action_proc.steps
        self.env_steps = env_proc.steps
        self.state_names = list(state_names)
        self.kin = kinematics
        self.motors = motors
        self.file = open(path, "w")
        self.tick = {}
        self.state = None
        self.episode, self.step = -1, 0
        self.last_t = None
        self.acted = False  # the action pipeline ran since the last observation
        self.failed = False
        print(f"TickLogger -> {path}")

    def _fk(self, q):
        return _r(self.kin.forward_kinematics(np.asarray(q, dtype=float))[:3, 3])

    def _joints(self, d):
        return _r([d.get(f"{m}.pos", np.nan) for m in self.motors], 1)

    def _guard(self, steps, idx, record, tr):
        """Run `record`, so that an error in the log never stops the robot loop; print only the first one."""
        try:
            record(idx, tr)
        except Exception as e:
            if not self.failed:
                print(f"TickLogger error at step {idx} ({type(steps[idx]).__name__}): {e!r}")
                self.failed = True

    def __call__(self, idx, tr):
        """after_step hook of the action pipeline."""
        self._guard(self.steps, idx, self._record, tr)

    def on_env_step(self, idx, tr):
        """after_step hook of the env pipeline: keeps the finished state for the next tick."""
        if idx == len(self.env_steps) - 1:
            self._guard(self.env_steps, idx, self._record_state, tr)

    def _record_state(self, idx, tr):
        if not self.acted:  # an observation without an action before it comes from a reset
            self.episode += 1
            self.step = 0
            self.last_t = None
        self.acted = False
        values = _r(tr[TransitionKey.OBSERVATION][OBS_STATE].detach().cpu().reshape(-1))
        names = self.state_names
        if len(values) == len(names) + len(self.motors):  # add_current_to_observation
            names = names + [f"{m}.current" for m in self.motors]
        self.state = dict(zip(names, values, strict=True))

    def _record(self, idx, tr):
        step = type(self.steps[idx]).__name__
        a = tr.get(TransitionKey.ACTION)
        info = tr.get(TransitionKey.INFO) or {}
        comp = tr.get(TransitionKey.COMPLEMENTARY_DATA) or {}
        t = self.tick

        if idx == 0:  # after AddTeleopActionAsComplimentaryDataStep: leader joints are in teleop_action
            self.acted = True
            now = time.perf_counter()
            t.clear()
            t["episode"], t["step"] = self.episode, self.step
            t["t"] = round(now, 3)
            t["dt"] = None if self.last_t is None else round(now - self.last_t, 3)
            t["state"] = self.state
            self.step += 1
            self.last_t = now
            obs = tr[TransitionKey.OBSERVATION]
            t["follower_q"] = self._joints(obs)
            t["follower_ee"] = self._fk(t["follower_q"])
            t["policy_action"] = _r(a)
            ik_prev = comp.get("IK_solution")
            if ik_prev is not None:
                t["ref_ee"] = self._fk(ik_prev)
            lead = comp.get("teleop_action")
            if isinstance(lead, dict):
                t["leader_q"] = self._joints(lead)
                t["leader_ee"] = self._fk(t["leader_q"])
        elif step == "AddTeleopEventsAsInfoStep":
            t["intervening"] = bool(info.get(E.IS_INTERVENTION, False))
            t["events"] = [e.value for e in E if e is not E.IS_INTERVENTION and info.get(e, False)]
        elif step == "InterventionActionProcessorStep":
            t["executed"] = _r(a)
            t["reward"] = float(tr.get(TransitionKey.REWARD) or 0.0)
            t["done"] = bool(tr.get(TransitionKey.DONE, False))
        elif step == "EEReferenceAndDelta":
            t["ee_target"] = _r([a["ee.x"], a["ee.y"], a["ee.z"]])
        elif step == "EEBoundsAndSafety":
            t["ee_clipped"] = _r([a["ee.x"], a["ee.y"], a["ee.z"]])
        elif step == "InverseKinematicsRLStep":
            t["ik_q"] = self._joints(a)

        if idx == len(self.steps) - 1:  # written before env.step, so a crash there keeps the record
            self.file.write(json.dumps(t) + "\n")
            self.file.flush()
            print(
                f"int={t.get('intervening')!s:5} exec={t.get('executed')} "
                f"f_ee={t.get('follower_ee')} l_ee={t.get('leader_ee')} tgt={t.get('ee_clipped')}"
            )
