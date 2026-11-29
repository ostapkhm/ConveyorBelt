from dataclasses import dataclass
import torch

from lerobot.lerobot_types import TransitionKey
from lerobot.processor.pipeline import ProcessorStep, ProcessorStepRegistry

@ProcessorStepRegistry.register("padding_5d_processor")
@dataclass
class Padding5DProcessorStep(ProcessorStep):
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
