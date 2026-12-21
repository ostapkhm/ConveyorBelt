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

# Modified from LeRobot's LeaderFollowerProcessor, commit f76a108b
# (https://github.com/huggingface/lerobot/commit/f76a108b, unmerged branch), for ConveyorBelt:
# clutch offset at grab, IK solution as reference, gripper hysteresis, wrist roll.

"""Turns the leader arm's motion during an intervention into the policy's action format.

LeRobot records the leader's joint positions as the teleop action; the policy acts in EE deltas.
LeaderFollowerProcessorStep converts the one into the other, so interventions are stored in the
same action space as the policy's own actions.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch

from lerobot.configs import PipelineFeatureType, PolicyFeature
from lerobot.lerobot_types import EnvTransition, TransitionKey
from lerobot.teleoperators.utils import TeleopEvents

from lerobot.processor.hil_processor import TELEOP_ACTION_KEY
from lerobot.processor.pipeline import ProcessorStep, ProcessorStepRegistry

if TYPE_CHECKING:
    from lerobot.model.kinematics import RobotKinematics
    from lerobot.teleoperators.teleoperator import Teleoperator

# Gripper classes as decoded by GripperVelocityToJoint (discrete mode):
# 0 - position increases, 1 - stay, 2 - position decreases.
# Gripper positions are RANGE_0_100 on both arms (0 = closed on this setup).
GRIPPER_OPEN, GRIPPER_STAY, GRIPPER_CLOSE = 0, 1, 2


@ProcessorStepRegistry.register("leader_follower_processor")
@dataclass
class LeaderFollowerProcessorStep(ProcessorStep):
    """
    Processor for leader-follower teleoperation step.
    1) When not intervening the leader mimics the follower (`leader_device.follow`).
    2) When intervening, replaces `complementary_data["teleop_action"]` with an EE-delta
       action tensor (substitutes policy actions in later steps).

    Attributes:
        leader_device: Teleoperator with `follow(follower_pos: dict)` (mimic mode).
        motor_names: Motor order, same as the follower bus.
        kinematics: FK solver for the arm (joint positions in degrees).
        end_effector_step_sizes: Max EE step per action in metres, shape (3,) for x, y, z.
        use_gripper: Append the discrete gripper class to the action.
        use_roll: Insert the wrist roll delta at index 3 (5-D action [dx, dy, dz, droll, gripper]).
        roll_joint: Name of the wrist roll joint in `motor_names`.
        gripper_joint: Name of the gripper in `motor_names`. Its leader value gives the gripper
            command; in the IK reference it is replaced by the follower's measured value.
        roll_step_deg: Roll per tick at droll = 1; must match the IK step's `roll_step_deg`.
        grip_close_below: Leader gripper (0-100) below this -> command follower to close.
        grip_open_above: Leader gripper (0-100) above this -> command follower to open.

    Clutch: on the first intervening tick the EE mismatch between the arms (leader tracking
    error, calibration, sag) is stored as `_offset` and subtracted afterwards, so the
    follower follows the leader's motion since the grab, never its absolute pose.

    Roll: on the grab the follower's roll is stored; afterwards the leader's twist since the grab
    (unwrapped) is added to it, and droll = (desired - follower roll) / roll_step_deg, clipped to ±1.

    Gripper: the leader's opening is mapped to an intent with hysteresis, not compared with
    the follower. Closed leader -> CLOSE on every tick (keeps squeezing an object), open
    leader -> OPEN, in between -> keep the previous intent (no chatter at a threshold).
    """

    leader_device: "Teleoperator"
    motor_names: list[str]
    kinematics: "RobotKinematics"
    end_effector_step_sizes: np.ndarray
    roll_step_deg: float
    use_gripper: bool = True
    use_roll: bool = False
    roll_joint: str = "wrist_roll"
    gripper_joint: str = "gripper"
    grip_close_below: float = 8.0
    grip_open_above: float = 25.0
    _offset: np.ndarray | None = field(default=None, init=False, repr=False)  # follower_ee - leader_ee at grab
    _grip_class: int = field(default=GRIPPER_STAY, init=False, repr=False)
    _follower_roll0: float | None = field(default=None, init=False, repr=False)  # follower roll at grab
    _leader_roll_prev: float | None = field(default=None, init=False, repr=False)  # None = not grabbed yet
    _leader_twist: float = field(default=0.0, init=False, repr=False)  # leader roll since grab, unwrapped

    def __post_init__(self):
        if not self.grip_close_below < self.grip_open_above:
            raise ValueError("grip_close_below must be smaller than grip_open_above")
        if self.use_gripper and self.gripper_joint not in self.motor_names:
            raise ValueError(f"gripper_joint {self.gripper_joint!r} is not in motor_names {self.motor_names}")

    def _joints(self, pos: dict[str, float]) -> np.ndarray:
        return np.array([pos[f"{m}.pos"] for m in self.motor_names], dtype=float)

    def _ee(self, q: np.ndarray) -> np.ndarray:
        return self.kinematics.forward_kinematics(q)[:3, 3]

    @staticmethod
    def _wrap180(x):
        return (x + 180.0) % 360.0 - 180.0

    def _droll(self, leader, ref):
        i = self.motor_names.index(self.roll_joint)
        leader_roll, follower_roll = leader[i], ref[i]

        if self._leader_roll_prev is None:  # grab: the twist counts from here
            self._follower_roll0 = follower_roll
        else:
            self._leader_twist += self._wrap180(leader_roll - self._leader_roll_prev)
        self._leader_roll_prev = leader_roll

        desired = self._follower_roll0 + self._leader_twist
        return float(np.clip((desired - follower_roll) / self.roll_step_deg, -1, 1))

    def _reference(self, complementary: dict, follower: np.ndarray) -> np.ndarray:
        """Joints the next EE target is built from: the previous IK solution, else the measured follower.

        EEReferenceAndDelta (use_ik_solution=True) adds the action to FK(IK_solution), not to the
        measured pose. Comparing the leader against the measured follower, which lags its target by
        a few ticks, closes a delayed integrator loop and makes the follower oscillate.
        """
        q = complementary.get("IK_solution")
        if q is None:
            return follower
        ref = np.array(q, dtype=float)
        if ref.shape != follower.shape:
            raise ValueError(f"IK_solution has {len(ref)} joints, expected {len(follower)} ({self.motor_names})")
        if self.gripper_joint in self.motor_names:
            g = self.motor_names.index(self.gripper_joint)
            ref[g] = follower[g]
        return ref

    def ee_action_leader_relative(
        self, leader: np.ndarray, follower: np.ndarray, offset: np.ndarray | None = None
    ) -> np.ndarray:
        """
        Delta action that moves the follower toward the leader's pose.

        `offset` (follower_ee - leader_ee at grab time) is added to the leader's EE,
        so a mismatch that existed when the intervention started produces no motion.
        """
        step = np.asarray(self.end_effector_step_sizes, dtype=float)

        leader_ee_pos = self._ee(leader)
        ee_delta = leader_ee_pos - self._ee(follower)

        if offset is not None:
            ee_delta += offset

        ee_delta_normalized = np.clip(ee_delta, -step, step) / step

        if not self.use_gripper:
            return ee_delta_normalized.astype(np.float32)

        gripper_action = self.gripper_class(leader[self.motor_names.index(self.gripper_joint)])
        return np.append(ee_delta_normalized, gripper_action).astype(np.float32)

    def gripper_class(self, leader_gripper: float) -> int:
        """Leader gripper opening (0-100) -> discrete class, with hysteresis."""
        if leader_gripper < self.grip_close_below:
            self._grip_class = GRIPPER_CLOSE
        elif leader_gripper > self.grip_open_above:
            self._grip_class = GRIPPER_OPEN
        # in between: keep the previous intent
        return self._grip_class

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        new_transition = transition.copy()
        follower_pos = new_transition[TransitionKey.OBSERVATION]
        info = new_transition.get(TransitionKey.INFO) or {}

        if not info.get(TeleopEvents.IS_INTERVENTION, False):
            self._release()
            self.leader_device.follow(follower_pos)
            return new_transition

        complementary = dict(new_transition.get(TransitionKey.COMPLEMENTARY_DATA) or {})
        leader = self._joints(complementary[TELEOP_ACTION_KEY])
        follower = self._joints(follower_pos)

        ref = self._reference(complementary, follower)
        if self._offset is None:
            self._offset = self._ee(ref) - self._ee(leader)

        action = self.ee_action_leader_relative(leader, ref, self._offset)
        if self.use_roll:
            action = np.insert(action, 3, self._droll(leader, ref)).astype(np.float32)
        complementary[TELEOP_ACTION_KEY] = torch.from_numpy(action)
        new_transition[TransitionKey.COMPLEMENTARY_DATA] = complementary
        return new_transition

    def _release(self) -> None:
        """Forget the grab: the next intervening tick captures the clutch (position and roll) again."""
        self._offset = None
        self._grip_class = GRIPPER_STAY
        self._follower_roll0 = self._leader_roll_prev = None
        self._leader_twist = 0.0

    def reset(self) -> None:
        """Called by action_processor.reset() at every episode start."""
        self._release()
        self.leader_device.start_episode()

    def get_config(self) -> dict:
        return {
            "motor_names": self.motor_names,
            "end_effector_step_sizes": np.asarray(self.end_effector_step_sizes).tolist(),
            "use_gripper": self.use_gripper,
            "use_roll": self.use_roll,
            "roll_joint": self.roll_joint,
            "gripper_joint": self.gripper_joint,
            "roll_step_deg": self.roll_step_deg,
            "grip_close_below": self.grip_close_below,
            "grip_open_above": self.grip_open_above,
        }

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features
