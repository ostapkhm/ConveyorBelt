"""Replaces the 6 joint angles in observation.state with the tip (TCP) state, as in HIL-SERL."""

from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from lerobot.configs.types import FeatureType, PipelineFeatureType, PolicyFeature
from lerobot.model.kinematics import RobotKinematics
from lerobot.processor import ObservationProcessorStep
from lerobot.utils.constants import OBS_STATE

STATE_DIM = 13


@dataclass
class TcpStateStep(ObservationProcessorStep):
    """observation.state = [x, y, z, rx, ry, rz, vx, vy, vz, wx, wy, wz, gripper]

    x, y, z     tip position in the robot base frame (m), the frame of the delta actions
    rx, ry, rz  tip orientation relative to the episode's first frame (rotation vector, rad);
                relative, so it stays near 0 and never jumps at ±180°
    vx, vy, vz  tip linear velocity (m/s), difference over one tick, clipped to ±max_lin_vel
    wx, wy, wz  tip angular velocity (rad/s), in the tip frame, clipped to ±max_ang_vel
    gripper     measured gripper opening, 0 closed .. 1 open

    The velocities divide by a fixed dt, so a tick that stalls (e.g. a slow camera read) would
    report a spike far outside anything seen in training; clipping bounds it. run_env.py sets the
    limits from the train config's dataset_stats; the defaults below apply only as a fallback.
    """

    kinematics: RobotKinematics
    dt: float  # 1 / fps
    gripper_index: int = 5  # gripper is the 6th motor
    max_lin_vel: tuple[float, float, float] = (0.4, 0.4, 0.4)  # vx, vy, vz (m/s)
    max_ang_vel: tuple[float, float, float] = (1.5, 1.5, 3.0)  # wx, wy, wz (rad/s)
    _start_rot: np.ndarray | None = field(default=None, repr=False)
    _prev: np.ndarray | None = field(default=None, repr=False)

    def observation(self, observation):
        q = observation[OBS_STATE].detach().cpu().numpy().reshape(-1).astype(np.float64)  # 6 motor positions
        T = self.kinematics.forward_kinematics(q)  # 4x4 tip transform in the base frame
        if self._prev is None:  # first frame of the episode: zero velocity
            self._prev, self._start_rot = T, T[:3, :3]
        lin_vel = (T[:3, 3] - self._prev[:3, 3]) / self.dt
        ang_vel = Rotation.from_matrix(self._prev[:3, :3].T @ T[:3, :3]).as_rotvec() / self.dt
        lin_vel = np.clip(lin_vel, -np.asarray(self.max_lin_vel), self.max_lin_vel)
        ang_vel = np.clip(ang_vel, -np.asarray(self.max_ang_vel), self.max_ang_vel)
        rot = Rotation.from_matrix(self._start_rot.T @ T[:3, :3]).as_rotvec()
        self._prev = T
        state = np.concatenate([T[:3, 3], rot, lin_vel, ang_vel, [q[self.gripper_index] / 100.0]])

        new = dict(observation)
        new[OBS_STATE] = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
        return new

    def reset(self):  # LeRobot calls env_processor.reset() at every episode start
        self._prev = None
        self._start_rot = None

    def get_config(self):
        return {"dt": self.dt, "gripper_index": self.gripper_index,
                "max_lin_vel": list(self.max_lin_vel), "max_ang_vel": list(self.max_ang_vel)}

    def transform_features(self, features):
        features[PipelineFeatureType.OBSERVATION][OBS_STATE] = PolicyFeature(
            type=FeatureType.STATE, shape=(STATE_DIM,)
        )
        return features
