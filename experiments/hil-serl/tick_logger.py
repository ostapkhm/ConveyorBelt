import json
import time
import numpy as np

from lerobot.teleoperators.utils import TeleopEvents as E
from lerobot.processor import TransitionKey


def _r(x, n=4):
    return np.round(np.asarray(x, dtype=float), n).tolist()


class TickLogger:
    """after_step hook: collects what each stage did and writes one JSON record per tick.

    follower_q / follower_ee   follower joints (deg) and FK position (m), arm base frame
    leader_q / leader_ee       leader joints and FK position
    policy_action              action entering the pipeline, before the roll padding: gm.control_loop's
                               neutral [0,0,0,1] (4-D), or the policy's action in the actor
    intervening                IS_INTERVENTION after AddTeleopEventsAsInfoStep
    executed                   action after InterventionActionProcessorStep (what gets stored), 5-D
    ee_target / ee_clipped     EE target before / after the scene box
    ik_q                       joint targets sent to the follower: the IK solution, or the last pose
                               if the IK was infeasible
    """

    def __init__(self, action_proc, kinematics, motors, path):
        self.steps = action_proc.steps
        self.kin = kinematics
        self.motors = motors
        self.file = open(path, "w")
        self.tick = {}
        self.failed = False
        print(f"TickLogger -> {path}")

    def _fk(self, q):
        return _r(self.kin.forward_kinematics(np.asarray(q, dtype=float))[:3, 3])

    def _joints(self, d):
        return _r([d.get(f"{m}.pos", np.nan) for m in self.motors], 1)

    def __call__(self, idx, tr):
        try:
            self._record(idx, tr)
        except Exception as e:
            if not self.failed:
                print(f"TickLogger error at step {idx} ({type(self.steps[idx]).__name__}): {e!r}")
                self.failed = True

    def _record(self, idx, tr):
        step = type(self.steps[idx]).__name__
        a = tr.get(TransitionKey.ACTION)
        info = tr.get(TransitionKey.INFO) or {}
        comp = tr.get(TransitionKey.COMPLEMENTARY_DATA) or {}
        t = self.tick

        if idx == 0:  # after AddTeleopActionAsComplimentaryDataStep: leader joints are in teleop_action
            t.clear()
            t["t"] = round(time.perf_counter(), 3)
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
        elif step == "InterventionActionProcessorStep":
            t["executed"] = _r(a)
        elif step == "EEReferenceAndDelta":
            t["ee_target"] = _r([a["ee.x"], a["ee.y"], a["ee.z"]])
        elif step == "EEBoundsAndSafety":
            t["ee_clipped"] = _r([a["ee.x"], a["ee.y"], a["ee.z"]])
        elif step == "InverseKinematicsRLStep":
            t["ik_q"] = self._joints(a)

        if idx == len(self.steps) - 1:
            self.file.write(json.dumps(t) + "\n")
            self.file.flush()
            print(
                f"int={t.get('intervening')!s:5} exec={t.get('executed')} "
                f"f_ee={t.get('follower_ee')} l_ee={t.get('leader_ee')} tgt={t.get('ee_clipped')}"
            )
