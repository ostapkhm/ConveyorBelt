#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Modified from LeRobot (https://github.com/huggingface/lerobot) for ConveyorBelt:
# wrist roll added to the delta action steps and to InverseKinematicsRLStep.

"""LeRobot's EE-delta action steps with wrist roll added: action [dx, dy, dz, droll, gripper].

The two mapping steps carry droll through the pipeline (as delta_roll, then roll_vel), and
InverseKinematicsRLStep sets the wrist roll directly from it, outside the IK solver, the same
way LeRobot handles the gripper. With only 5 arm joints (as in SO-101) the IK can't
reach an arbitrary tip orientation, but its wrist roll joint turns the gripper about its own axis,
so one joint gives exactly this rotation which we can directly control.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch

from lerobot.configs import FeatureType, PipelineFeatureType, PolicyFeature
from lerobot.model import RobotKinematics
from lerobot.processor import (
    EnvTransition,
    MapDeltaActionToRobotActionStep,
    MapTensorToDeltaActionDictStep,
    ProcessorStep,
    ProcessorStepRegistry,
    TransitionKey,
)
from lerobot.utils.rotation import Rotation

logger = logging.getLogger(__name__)


@ProcessorStepRegistry.register("map_tensor_to_delta_action_dict_roll")
@dataclass
class RollTensorToDeltaActionDictStep(MapTensorToDeltaActionDictStep):
    """LeRobot's step for the 5-D action [dx, dy, dz, droll, gripper]."""

    def action(self, action):
        action = action.squeeze(0) if action.dim() > 1 else action
        delta = super().action(torch.cat([action[:3], action[4:]]))  # the layout LeRobot expects
        delta["delta_roll"] = action[3].item()
        return delta

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        features = super().transform_features(features)
        features[PipelineFeatureType.ACTION]["delta_roll"] = PolicyFeature(type=FeatureType.ACTION, shape=(1,))
        return features

@ProcessorStepRegistry.register("map_delta_action_to_robot_action_roll")
@dataclass
class RollDeltaActionToRobotActionStep(MapDeltaActionToRobotActionStep):
    """LeRobot's step, which also passes delta_roll on as roll_vel."""

    def action(self, action):
        roll = action.pop("delta_roll", 0.0)
        robot_action = super().action(action)
        robot_action["roll_vel"] = roll
        return robot_action

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        features = super().transform_features(features)
        features[PipelineFeatureType.ACTION].pop("delta_roll", None)
        features[PipelineFeatureType.ACTION]["roll_vel"] = PolicyFeature(type=FeatureType.ACTION, shape=(1,))
        return features

@ProcessorStepRegistry.register("inverse_kinematics_rl_step_roll")
@dataclass
class InverseKinematicsRLStep(ProcessorStep):
    """
    Computes desired joint positions from a target end-effector pose using inverse kinematics (IK).

    This is modified from the InverseKinematicsEEToJoints step to be used in the RL pipeline.

    Additions for ConveyorBelt:
        roll_joint: Wrist roll joint set directly from `roll_vel` (it must be masked in the solver);
            None disables roll.
        roll_step_deg: Roll per tick at roll_vel = 1, in degrees.
        roll_limits: Range the commanded roll is clipped to, in degrees.
        roll_allowed: Optional check(q_new, q_prev); a refused roll holds the previous one.
        gripper_deg_per_unit: Converts the commanded gripper (0-100) to the jaw angle written into
            the seed, so collision checks see the commanded opening.

    The target orientation is taken from FK of the seed with the new roll, so the IK keeps it.
    """

    kinematics: RobotKinematics
    motor_names: list[str]
    roll_step_deg: float
    q_curr: np.ndarray | None = field(default=None, init=False, repr=False)
    initial_guess_current_joints: bool = True

    roll_joint: str | None = None
    roll_limits: tuple[float, float] = (-160.0, 160.0)
    roll_allowed: Callable[[np.ndarray, np.ndarray], bool] | None = None
    gripper_deg_per_unit: float = 1.0

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        new_transition = transition.copy()
        action = new_transition.get(TransitionKey.ACTION)
        if action is None:
            raise ValueError("Action is required for InverseKinematicsEEToJoints")
        action = dict(action)

        x = action.pop("ee.x")
        y = action.pop("ee.y")
        z = action.pop("ee.z")
        wx = action.pop("ee.wx")
        wy = action.pop("ee.wy")
        wz = action.pop("ee.wz")
        gripper_pos = action.pop("ee.gripper_pos")

        if None in (x, y, z, wx, wy, wz, gripper_pos):
            raise ValueError(
                "Missing required end-effector pose components: ee.x, ee.y, ee.z, ee.wx, ee.wy, ee.wz, ee.gripper_pos must all be present in action"
            )

        raw_observation = new_transition.get(TransitionKey.OBSERVATION)
        if raw_observation is None:
            raise ValueError("Joints observation is require for computing robot kinematics")

        observation = raw_observation.copy()

        q_raw = np.array(
            [float(v) for k, v in observation.items() if isinstance(k, str) and k.endswith(".pos")],
            dtype=float,
        )

        if self.initial_guess_current_joints:  # Use current joints as initial guess
            self.q_curr = q_raw
        else:  # Use previous ik solution as initial guess
            if self.q_curr is None:
                self.q_curr = q_raw

        # Build desired 4x4 transform from pos + rotvec (twist)
        t_des = np.eye(4, dtype=float)
        t_des[:3, :3] = Rotation.from_rotvec(np.array([wx, wy, wz])).as_matrix()
        t_des[:3, 3] = [x, y, z]

        roll_vel = action.pop("roll_vel", 0.0)

        # the gripper is masked in the IK; use the commanded jaw so collision checks see it.
        self.q_curr = np.array(self.q_curr, dtype=float)
        if "gripper" in self.motor_names:
            self.q_curr[self.motor_names.index("gripper")] = gripper_pos * self.gripper_deg_per_unit
        q_seed = self.q_curr.copy()

        if self.roll_joint is not None:
            i = self.motor_names.index(self.roll_joint)
            q_seed[i] = np.clip(q_seed[i] + roll_vel * self.roll_step_deg, *self.roll_limits)
            
            if (
                self.roll_allowed is not None
                and q_seed[i] != self.q_curr[i]
                and not self.roll_allowed(q_seed, self.q_curr)
            ):
                logger.warning("roll %.1f refused: gripper would collide, holding %.1f", q_seed[i], self.q_curr[i])
                q_seed[i] = self.q_curr[i]
            
            # aim for the orientation the arm has with the new roll
            t_des[:3, :3] = self.kinematics.forward_kinematics(q_seed)[:3, :3]

        # Compute inverse kinematics
        try:
            q_target = self.kinematics.inverse_kinematics(q_seed, t_des)
        except RuntimeError as e:
            if "Infeasible" not in str(e):
                raise
            logger.warning("IK infeasible, holding the last pose")
            q_target = np.array(self.q_curr, dtype=float)
        self.q_curr = q_target

        # TODO: This is sentitive to order of motor_names = q_target mapping
        for i, name in enumerate(self.motor_names):
            if name != "gripper":
                action[f"{name}.pos"] = float(q_target[i])
            else:
                action["gripper.pos"] = float(gripper_pos)

        new_transition[TransitionKey.ACTION] = action
        complementary_data = new_transition.get(TransitionKey.COMPLEMENTARY_DATA)
        if complementary_data is None:
            complementary_data = {}
        complementary_data["IK_solution"] = q_target
        new_transition[TransitionKey.COMPLEMENTARY_DATA] = complementary_data
        return new_transition


    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        for feat in ["x", "y", "z", "wx", "wy", "wz", "gripper_pos"]:
            features[PipelineFeatureType.ACTION].pop(f"ee.{feat}", None)

        features[PipelineFeatureType.ACTION].pop("roll_vel", None)
        for name in self.motor_names:
            features[PipelineFeatureType.ACTION][f"{name}.pos"] = PolicyFeature(
                type=FeatureType.ACTION, shape=(1,)
            )

        return features

    def reset(self):
        """Resets the initial guess for the IK solver."""
        self.q_curr = None
