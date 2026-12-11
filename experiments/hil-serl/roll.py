from dataclasses import dataclass
import numpy as np
import torch
import logging

from lerobot.configs import PipelineFeatureType, PolicyFeature
from lerobot.lerobot_types import TransitionKey
from lerobot.processor.pipeline import ProcessorStep, ProcessorStepRegistry


@dataclass
class RollState:
    roll: float | None = None
    step_deg: float = 10.0
    lo: float = -160.0
    hi: float = 160.0

    def ensure(self, observation):
        if self.roll is None:
            self.roll = float(observation["wrist_roll.pos"])

    def apply(self, droll):
        self.roll = float(np.clip(self.roll + droll * self.step_deg, self.lo, self.hi))

    def reset(self):
        self.roll = None


def install_roll_ik(kin, state, roll_joint="wrist_roll", collision_margin=0.005):
    """Mask the roll joint in the IK and seed it from state.roll. Call once, after the differential-IK setup.

    The roll is pinned outside the QP, so placo's self-collision constraint (if enabled) cannot stop a
    roll step: it only constrains the joints it solves for. Each new roll is therefore checked first
    against the robot's collision pairs (kin.robot.collision_model); a step that brings any pair closer
    than collision_margin [m] is refused (unless it moves away from an existing contact), and
    state.roll is set back to the held wrist so the command cannot run away from the real roll.
    """

    if getattr(kin, "_roll_ik_installed", False):
        return

    kin._roll_ik_installed = True
    kin.solver.mask_dof(roll_joint)
    idx = kin.joint_names.index(roll_joint)
    orig = kin.inverse_kinematics

    def min_distance(q):
        """Smallest distance [m] over the configured collision pairs at q (LeRobot degrees); inf if none."""
        if len(kin.robot.collision_model.collisionPairs) == 0:
            return np.inf
        for name, v in zip(kin.joint_names, q):
            kin.robot.set_joint(name, float(np.deg2rad(v)))
        kin.robot.update_kinematics()
        return min(d.min_distance for d in kin.robot.distances())

    def roll_allowed(q_new, q_prev):
        d_new = min_distance(q_new)
        return d_new >= collision_margin or d_new > min_distance(q_prev)

    def ik(current_joint_pos, desired_ee_pose, *args, **kwargs):
        q_prev = np.array(current_joint_pos, dtype=float)
        q = q_prev.copy()
        if state.roll is not None:
            q[idx] = state.roll
            if q[idx] != q_prev[idx] and not roll_allowed(q, q_prev):
                logging.warning("roll %.1f refused: wrist camera would collide, holding %.1f", q[idx], q_prev[idx])
                q[idx] = q_prev[idx]
                state.roll = float(q_prev[idx])
        T = np.array(desired_ee_pose, dtype=float)
        T[:3, :3] = kin.forward_kinematics(q)[:3, :3]

        try:
            out = orig(q, T, *args, **kwargs)
            out[idx] = q[idx]

        except RuntimeError as e:
            if "Infeasible" not in str(e):
                raise
            logging.warning("IK infeasible, holding (roll %.1f)", q_prev[idx])
            out = q_prev
            state.roll = float(out[idx])

        return out

    kin.inverse_kinematics = ik


@ProcessorStepRegistry.register("roll_action_processor")
@dataclass
class RollActionStep(ProcessorStep):
    state: RollState
    use_gripper: bool = True

    def __call__(self, transition):
        observation = transition[TransitionKey.OBSERVATION]
        self.state.ensure(observation)

        a = transition[TransitionKey.ACTION]
        if a.dim() > 1: 
            a = a.squeeze(0)

        full = 4 + self.use_gripper 

        if len(a) == full:
            droll = float(a[3])
            rest = torch.cat((a[:3], a[4:]))
        else:
            droll = 0
            rest = a

        self.state.apply(np.clip(droll, -1, 1))

        new = transition.copy()
        new[TransitionKey.ACTION] = rest

        comp = dict(new.get(TransitionKey.COMPLEMENTARY_DATA) or {})
        comp["roll_cmd"] = self.state.roll
        new[TransitionKey.COMPLEMENTARY_DATA] = comp

        return new

    def reset(self):
        self.state.reset()

    def transform_features(
            self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
        ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
            return features

    def get_config(self):
        return {"use_gripper": self.use_gripper, 
                "step_deg": self.state.step_deg}