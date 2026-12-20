"""Builds observation.state for the policy from parts that are switched on one by one.

LeRobot feeds the policy the motor positions only (optional add_ee_pose_to_observation flag currently appears to be broken). 
HIL-SERL (https://arxiv.org/pdf/2410.21845) uses the pose and velocity of the arm's tip instead, the frame in which the policy also acts. 
This step supports both, and any mix of them.
"""

from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from lerobot.configs.types import FeatureType, PipelineFeatureType, PolicyFeature
from lerobot.model.kinematics import RobotKinematics
from lerobot.processor import ObservationProcessorStep
from lerobot.utils.constants import OBS_STATE

GRIPPER = "gripper"
EE_POSE_NAMES = ["ee.x", "ee.y", "ee.z", "ee.rx", "ee.ry", "ee.rz"]
EE_VELOCITY_NAMES = ["ee.vx", "ee.vy", "ee.vz", "ee.wx", "ee.wy", "ee.wz"]


@dataclass
class RobotStateStep(ObservationProcessorStep):
    """Replaces the motor positions in observation.state with the enabled parts, in this order:

    joint_positions  one per motor, gripper included, in LeRobot units (deg, gripper 0..100)
    joint_velocity   one per motor, change over one tick (deg/s, gripper units/s)
    ee_pose          x, y, z: tip position in the robot base frame (m), the frame of the delta actions
                     rx, ry, rz: tip orientation relative to the episode's first frame (rotation
                     vector, rad); relative, so it stays near 0 and doesn't jump at +-180 degrees
    ee_velocity      vx, vy, vz: tip linear velocity in the base frame (m/s)
                     wx, wy, wz: tip angular velocity in the tip frame (rad/s)
    gripper          gripper opening, 0.0-1.0 (closed - open). Added only when joint_positions is off:
                     joint_positions already includes the gripper (as the last motor, 0..100).

    `state_names` lists the resulting values. With the default flags the state is left as LeRobot
    built it.

    The step must run before anything else that changes observation.state, because it reads the motor
    positions from there.

    Velocities divide by a fixed dt, so a tick that stalls (e.g. a slow camera read) would report a
    spike far outside anything seen in training. The limits clip it.

    Args:
        motor_names: Motors in the order of observation.state.
        dt: Time between two observations in seconds, 1 / fps.
        kinematics: Forward kinematics of the arm. Needed only for ee_pose and ee_velocity.
        joint_velocity_limit: Joint velocities are clipped to ± this value. None means no clipping.
        ee_velocity_limits: +- limits for [vx, vy, vz, wx, wy, wz]. None means no clipping.
    """

    motor_names: list[str]
    dt: float
    kinematics: RobotKinematics | None = None
    joint_positions: bool = True
    joint_velocity: bool = False
    ee_pose: bool = False
    ee_velocity: bool = False
    joint_velocity_limit: float | None = None
    ee_velocity_limits: list[float] | None = None

    # Previous frame and first tip orientation of the episode; None until its first observation
    _prev_q: np.ndarray | None = field(default=None, init=False, repr=False)
    _prev_T: np.ndarray | None = field(default=None, init=False, repr=False)
    _start_rot: np.ndarray | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if not (self.joint_positions or self.joint_velocity or self.ee_pose or self.ee_velocity):
            raise ValueError("RobotStateStep: switch on at least one part of the state")
        if self.dt <= 0:
            raise ValueError(f"RobotStateStep: dt must be positive, got {self.dt}")
        if self._uses_tip and self.kinematics is None:
            raise ValueError("RobotStateStep: ee_pose and ee_velocity need kinematics")
        if not self.joint_positions and GRIPPER not in self.motor_names:
            raise ValueError(f"RobotStateStep: no motor named {GRIPPER!r} in {self.motor_names}")
        if self.ee_velocity_limits is not None and len(self.ee_velocity_limits) != len(EE_VELOCITY_NAMES):
            raise ValueError(
                f"RobotStateStep: ee_velocity_limits needs {len(EE_VELOCITY_NAMES)} values "
                f"[vx, vy, vz, wx, wy, wz], got {len(self.ee_velocity_limits)}"
            )

    @property
    def _uses_tip(self) -> bool:
        return self.ee_pose or self.ee_velocity

    @property
    def state_names(self) -> list[str]:
        """Name of every value in observation.state, in order. Its length is the state size."""
        names = []
        if self.joint_positions:
            names += [f"{m}.pos" for m in self.motor_names]
        if self.joint_velocity:
            names += [f"{m}.vel" for m in self.motor_names]
        if self.ee_pose:
            names += EE_POSE_NAMES
        if self.ee_velocity:
            names += EE_VELOCITY_NAMES
        if not self.joint_positions:
            # "gripper.opening": 0..1 here
            names.append("gripper.opening")  
        return names

    def observation(self, observation: dict) -> dict:
        """Return a copy of `observation` whose state holds the enabled parts, shape (1, len(state_names))."""
        q = observation[OBS_STATE].detach().cpu().numpy().reshape(-1).astype(np.float64)
        if q.size != len(self.motor_names):
            raise ValueError(
                f"RobotStateStep: expected {len(self.motor_names)} motor positions in {OBS_STATE}, got "
                f"{q.size}; it must run before other steps that change the state"
            )
        T = self.kinematics.forward_kinematics(q) if self._uses_tip else None  # 4x4, tip in the base frame

        if self._prev_q is None:  # first frame of the episode: zero velocity, zero rotation
            self._prev_q, self._prev_T = q, T
            self._start_rot = T[:3, :3] if self._uses_tip else None

        parts = []
        if self.joint_positions:
            parts.append(q)
        if self.joint_velocity:
            parts.append(self._joint_velocity(q))
        if self.ee_pose:
            parts += [T[:3, 3], Rotation.from_matrix(self._start_rot.T @ T[:3, :3]).as_rotvec()]
        if self.ee_velocity:
            parts.append(self._ee_velocity(T))
        if not self.joint_positions:
            parts.append([q[self.motor_names.index(GRIPPER)] / 100.0])

        self._prev_q, self._prev_T = q, T

        new = dict(observation)
        new[OBS_STATE] = torch.as_tensor(np.concatenate(parts), dtype=torch.float32).unsqueeze(0)
        return new

    def _joint_velocity(self, q: np.ndarray) -> np.ndarray:
        vel = (q - self._prev_q) / self.dt
        if self.joint_velocity_limit is not None:
            vel = np.clip(vel, -self.joint_velocity_limit, self.joint_velocity_limit)
        return vel

    def _ee_velocity(self, T: np.ndarray) -> np.ndarray:
        lin_vel = (T[:3, 3] - self._prev_T[:3, 3]) / self.dt
        ang_vel = Rotation.from_matrix(self._prev_T[:3, :3].T @ T[:3, :3]).as_rotvec() / self.dt
        vel = np.concatenate([lin_vel, ang_vel])
        if self.ee_velocity_limits is not None:
            limits = np.asarray(self.ee_velocity_limits, dtype=float)
            vel = np.clip(vel, -limits, limits)
        return vel

    def reset(self) -> None:
        """Forget the last episode. LeRobot calls env_processor.reset() at every episode start."""
        self._prev_q = None
        self._prev_T = None
        self._start_rot = None

    def get_config(self) -> dict:
        """Settings to save with the pipeline (everything except the kinematics object)."""
        return {
            "motor_names": list(self.motor_names),
            "dt": self.dt,
            "joint_positions": self.joint_positions,
            "joint_velocity": self.joint_velocity,
            "ee_pose": self.ee_pose,
            "ee_velocity": self.ee_velocity,
            "joint_velocity_limit": self.joint_velocity_limit,
            "ee_velocity_limits": None if self.ee_velocity_limits is None else list(self.ee_velocity_limits),
        }

    def transform_features(self, features):
        """Declare the new size of observation.state."""
        features[PipelineFeatureType.OBSERVATION][OBS_STATE] = PolicyFeature(
            type=FeatureType.STATE, shape=(len(self.state_names),)
        )
        return features
