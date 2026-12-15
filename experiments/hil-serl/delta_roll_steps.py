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

from dataclasses import dataclass

import torch
import numpy as np

from lerobot.configs import FeatureType, PipelineFeatureType, PolicyFeature
from lerobot.lerobot_types import PolicyAction, RobotAction

from lerobot.processor.pipeline import ActionProcessorStep, ProcessorStepRegistry, RobotActionProcessorStep


import logging
from dataclasses import dataclass, field
from typing import Any

from lerobot.configs import FeatureType, PipelineFeatureType, PolicyFeature
from lerobot.model import RobotKinematics
from lerobot.processor import (
    EnvTransition,
    ObservationProcessorStep,
    ProcessorStep,
    ProcessorStepRegistry,
    RobotAction,
    RobotActionProcessorStep,
    RobotObservation,
    TransitionKey,
)
from lerobot.utils.rotation import Rotation
from collections.abc import Callable

logger = logging.getLogger(__name__)


@ProcessorStepRegistry.register("map_tensor_to_delta_action_dict_roll")
@dataclass
class MapTensorToDeltaActionDictStep(ActionProcessorStep):
    """
    Maps a flat action tensor from a policy to a structured delta action dictionary.

    This step is typically used after a policy outputs a continuous action vector.
    It decomposes the vector into named components for delta movements of the
    end-effector (x, y, z), optionally the wrist roll delta and the gripper.

    Layout: [dx, dy, dz, (droll if use_roll), (gripper if use_gripper)].

    Attributes:
        use_gripper: If True, assumes the last element of the tensor is the
                     gripper action.
        use_roll: If True, the 4th element is the wrist roll delta and the
                     gripper moves to the 5th.
    """

    use_gripper: bool = True
    use_roll: bool = False

    def action(self, action: PolicyAction) -> RobotAction:
        if not isinstance(action, torch.Tensor):
            raise ValueError("Only PolicyAction is supported for this processor")

        if action.dim() > 1:
            action = action.squeeze(0)

        delta_action = {
            "delta_x": action[0].item(),
            "delta_y": action[1].item(),
            "delta_z": action[2].item(),
        }

        if self.use_roll:
            delta_action["delta_roll"] = action[3].item()
        if self.use_gripper:
            delta_action["gripper"] = action[4 if self.use_roll else 3].item()

        return delta_action

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        for axis in ["x", "y", "z"]:
            features[PipelineFeatureType.ACTION][f"delta_{axis}"] = PolicyFeature(
                type=FeatureType.ACTION, shape=(1,)
            )

        if self.use_roll:
            features[PipelineFeatureType.ACTION]["delta_roll"] = PolicyFeature(
                type=FeatureType.ACTION, shape=(1,)
            )

        if self.use_gripper:
            features[PipelineFeatureType.ACTION]["gripper"] = PolicyFeature(
                type=FeatureType.ACTION, shape=(1,)
            )
        return features


@ProcessorStepRegistry.register("map_delta_action_to_robot_action_roll")
@dataclass
class MapDeltaActionToRobotActionStep(RobotActionProcessorStep):
    """
    Maps delta actions from teleoperators to robot target actions for inverse kinematics.

    This step converts a dictionary of delta movements (e.g., from a gamepad)
    into a target action format that includes an "enabled" flag and target
    end-effector positions. It also handles scaling and noise filtering.

    Attributes:
        position_scale: A factor to scale the delta position inputs.
        noise_threshold: The magnitude below which delta inputs are considered noise
                         and do not trigger an "enabled" state.

    `delta_roll` is passed through unscaled as `roll_vel` and doesn't count toward "enabled",
    so a pure twist with no position change has enabled = False.
    """

    # Scale factors for delta movements
    position_scale: float = 1.0
    noise_threshold: float = 1e-3  # 1 mm threshold to filter out noise

    def action(self, action: RobotAction) -> RobotAction:
        # NOTE (maractingi): Action can be a dict from the teleop_devices or a tensor from the policy
        # TODO (maractingi): changing this target_xyz naming convention from the teleop_devices
        delta_x = action.pop("delta_x")
        delta_y = action.pop("delta_y")
        delta_z = action.pop("delta_z")
        gripper = action.pop("gripper")

        delta_roll = action.pop("delta_roll", 0.0)

        # Determine if the teleoperator is actively providing input
        # Consider enabled if any significant movement delta is detected
        position_magnitude = (delta_x**2 + delta_y**2 + delta_z**2) ** 0.5
        enabled = position_magnitude > self.noise_threshold

        # Scale the deltas appropriately
        scaled_delta_x = delta_x * self.position_scale
        scaled_delta_y = delta_y * self.position_scale
        scaled_delta_z = delta_z * self.position_scale

        target_wx = 0.0
        target_wy = 0.0
        target_wz = 0.0

        # Update action with robot target format
        action = {
            "enabled": enabled,
            "target_x": scaled_delta_x,
            "target_y": scaled_delta_y,
            "target_z": scaled_delta_z,
            "target_wx": target_wx,
            "target_wy": target_wy,
            "target_wz": target_wz,
            "gripper_vel": float(gripper),
            "roll_vel": delta_roll,
        }

        return action

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        for axis in ["x", "y", "z"]:
            features[PipelineFeatureType.ACTION].pop(f"delta_{axis}", None)

        features[PipelineFeatureType.ACTION].pop("delta_roll", None)
        features[PipelineFeatureType.ACTION].pop("gripper", None)

        for feat in [
            "enabled",
            "target_x",
            "target_y",
            "target_z",
            "target_wx",
            "target_wy",
            "target_wz",
            "gripper_vel",
            "roll_vel"
        ]:  
            features[PipelineFeatureType.ACTION][f"{feat}"] = PolicyFeature(
                type=FeatureType.ACTION, shape=(1,)
            )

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
    q_curr: np.ndarray | None = field(default=None, init=False, repr=False)
    initial_guess_current_joints: bool = True

    roll_joint: str | None = None
    roll_step_deg: float = 10.0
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
        if q_raw is None:
            raise ValueError("Joints observation is require for computing robot kinematics")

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


def make_roll_check(kin, margin=0.005):
    """Returns allowed(q_new, q_prev) for the IK step's roll check.

    A roll is refused if it brings the gripper closer than `margin` [m] to the upper arm, shoulder or
    base and doesn't increase the distance; rolling away from contact is always allowed.
    """

    def min_distance(q):
        kin.forward_kinematics(np.asarray(q, dtype=float))
        return min(d.min_distance for d in kin.robot.distances())

    def allowed(q_new, q_prev):
        d_new = min_distance(q_new)
        return d_new >= margin or d_new > min_distance(q_prev)

    return allowed
