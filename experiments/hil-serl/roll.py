from dataclasses import dataclass
import numpy as np
import torch

from lerobot.configs import PipelineFeatureType, PolicyFeature
from lerobot.lerobot_types import TransitionKey
from lerobot.processor.pipeline import ProcessorStep, ProcessorStepRegistry


@dataclass
class RollState:
    roll: float | None = None
    step_deg: float = 5.0
    lo: float = -160.0
    hi: float = 160.0

    def ensure(self, observation):
        if self.roll is None:
            self.roll = float(observation["wrist_roll.pos"])

    def apply(self, droll):
        self.roll = float(np.clip(self.roll + droll * self.step_deg, self.lo, self.hi))

    def reset(self):
        self.roll = None


def install_roll_ik(kin, state, roll_joint="wrist_roll"):
    """Mask the roll joint in the IK and seed it from state.roll. Call once, after the differential-IK setup."""

    if getattr(kin, "_roll_ik_installed", False):
        return
    
    kin._roll_ik_installed = True
    kin.solver.mask_dof(roll_joint)
    idx = kin.joint_names.index(roll_joint)
    orig = kin.inverse_kinematics

    def ik(current_joint_pos, desired_ee_pose, *args, **kwargs):
        q = np.array(current_joint_pos, dtype=float)
        if state.roll is not None:
            q[idx] = state.roll
        T = np.array(desired_ee_pose, dtype=float)
        T[:3, :3] = kin.forward_kinematics(q)[:3, :3]
        out = orig(q, T, *args, **kwargs)
        out[idx] = q[idx]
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