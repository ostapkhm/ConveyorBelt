"""Adds droll = 0 to LeRobot's 4-value "do nothing" action, so every action has 5 values.

The action steps after this one expect [dx, dy, dz, droll, gripper] (see delta_roll_steps.py).
The policy (4 continuous values + the discrete gripper) and the leader arm already give 5.
Only LeRobot's gym_manipulator control loop, when nobody intervenes during recording, sends
its built-in neutral action [0, 0, 0, gripper stay]; this step turns it into [0, 0, 0, 0, stay].
"""

from dataclasses import dataclass
import torch

from lerobot.lerobot_types import TransitionKey
from lerobot.processor.pipeline import ProcessorStep, ProcessorStepRegistry

@ProcessorStepRegistry.register("padding_roll_processor")
@dataclass
class PaddingRollProcessorStep(ProcessorStep):
    """Inserts droll = 0 into an action that lacks it ([dx, dy, dz, gripper], or [dx, dy, dz]
    without gripper). Actions that already carry droll pass unchanged."""

    use_gripper: bool = True

    def __call__(self, transition):
        action = transition[TransitionKey.ACTION]
        full = 4 + self.use_gripper

        if action.dim() > 1: 
            action = action.squeeze(0)

        if len(action) == full - 1:
            padding_zero = torch.zeros(1, dtype=action.dtype, device=action.device)
            padded_action = torch.cat((action[:3], padding_zero, action[3:]))
        else:
            padded_action = action

        new_transition = transition.copy()
        new_transition[TransitionKey.ACTION] = padded_action

        return new_transition

    def transform_features(self, features):
        return features

    def get_config(self):
        return {"use_gripper": self.use_gripper}
