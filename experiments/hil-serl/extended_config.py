"""Config sections that extend LeRobot's HIL-SERL env config with the settings this project adds.

Each class subclasses LeRobot's own section and adds fields; every new field defaults to the value
that used to be hardcoded, so a config without them behaves as before.

    env.processor.observation         ExtendedObservationConfig        what observation.state contains
    env.processor.inverse_kinematics  ExtendedInverseKinematicsConfig  wrist roll
    env.processor.reset               ExtendedResetConfig              reset motion
    env.teleop                        SOLeaderFollowerConfig           leader arm used as follower too

Importing this file registers the env type "gym_manipulator_extended" and the teleop type
"so_leader_follower". A config that uses them needs these types in its "env" and "teleop" sections,
and the script that loads it must import this file first.
"""

from dataclasses import dataclass, field

from lerobot.envs.configs import (
    EnvConfig,
    HILSerlProcessorConfig,
    HILSerlRobotEnvConfig,
    InverseKinematicsConfig,
    ObservationConfig,
    ResetConfig,
)
from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot.teleoperators.so_leader.config_so_leader import SOLeaderTeleopConfig


@dataclass
class ExtendedObservationConfig(ObservationConfig):
    """The "observation" section under env.processor.

    Inherited from LeRobot:
        add_joint_velocity_to_observation: Joint velocities, gripper included.
        add_ee_pose_to_observation: Tip position and orientation.
        add_current_to_observation: Motor currents, appended after all other values.
        display_cameras: Show the camera images while running.

    With the defaults, the state is LeRobot's own: the motor positions only.

    Changing a flag changes the size of observation.state. The demos store the finished state, so they
    must be recorded again and the policy trained from scratch.

    Attributes:
        add_joint_positions_to_observation: Motor positions, gripper included. If False, the gripper
            opening (0..1) is added on its own.
        add_ee_velocity_to_observation: Tip linear and angular velocity.
        joint_velocity_limit: Joint velocities are clipped to +- this value (deg/s; 0..100 units/s for
            the gripper). None means no clipping.
        ee_velocity_limits: +- limits for the tip velocity [vx, vy, vz, wx, wy, wz], in m/s and rad/s.
            Use the range from dataset_stats in the train config. None means no clipping.
    """

    add_joint_positions_to_observation: bool = True
    add_ee_velocity_to_observation: bool = False
    joint_velocity_limit: float | None = None
    ee_velocity_limits: list[float] | None = None


@dataclass
class ExtendedInverseKinematicsConfig(InverseKinematicsConfig):
    """The "inverse_kinematics" section under env.processor, with the wrist roll.

    Inherited from LeRobot:
        urdf_path, target_frame_name: Robot model and the frame that is moved (the tip).
        end_effector_bounds: Box the tip target is clipped to. None: the scene's workspace.
        end_effector_step_sizes: Tip step per tick at an action of 1, in m, for x, y, z.
        max_joint_step_deg: No joint moves more than this per tick.

    roll_step_deg is to roll what end_effector_step_sizes is to x, y, z: it says what an action of 1
    means. It must be the same in the env and the train config, and must not change under a trained
    policy or for demos already recorded.

    Attributes:
        roll_step_deg: Wrist roll per tick at droll = 1, in degrees.
        roll_limits_deg: [min, max] the commanded wrist roll is clipped to, in degrees.
        roll_collision_margin_m: A roll is refused if it brings the gripper closer than this to the
            arm (and doesn't move it away), in m.
    """

    roll_step_deg: float = 7.0
    roll_limits_deg: list[float] = field(default_factory=lambda: [-160.0, 160.0])
    roll_collision_margin_m: float = 0.005


@dataclass
class ExtendedResetConfig(ResetConfig):
    """The "reset" section under env.processor.

    Inherited from LeRobot:
        fixed_reset_joint_positions: Joint positions the arms move to between episodes.
        reset_time_s: Time from the end of one episode to the start of the next, in s.
        control_time_s: Episode length, in s.
        terminate_on_success: End the episode when it is marked as a success.

    Attributes:
        reset_move_fraction: Share of reset_time_s spent moving both arms to the reset pose; the rest
            is waiting with the arms still.
    """

    reset_move_fraction: float = 0.45


@TeleoperatorConfig.register_subclass("so_leader_follower")
@dataclass
class SOLeaderFollowerConfig(SOLeaderTeleopConfig):
    """The "teleop" section for SOLeaderFollower: an SO leader arm that also follows the follower.

    Inherited from LeRobot: port, id, use_degrees, calibration_dir, num_read_retries.

    A config with the plain "so101_leader" type still works and gets these defaults.

    Attributes:
        p_gain, i_gain, d_gain: Leader motor gains while it follows.
        ramp_s: When following starts, the leader glides from where it is to the follower's pose
            over this time, in s.
        grip_close_below: When you squeeze the leader's gripper below this (0 = shut, 100 = open),
            the follower closes its gripper.
        grip_open_above: When you open the leader's gripper above this, the follower opens its
            gripper. In between, the follower keeps its last command, so a relaxed finger
            doesn't drop the cube.
    """

    p_gain: int = 16
    i_gain: int = 0
    d_gain: int = 16
    ramp_s: float = 1.5
    grip_close_below: float = 8.0
    grip_open_above: float = 25.0


@dataclass
class ExtendedProcessorConfig(HILSerlProcessorConfig):
    """LeRobot's processor config with the extended sections."""

    observation: ExtendedObservationConfig | None = None
    inverse_kinematics: ExtendedInverseKinematicsConfig | None = None
    reset: ExtendedResetConfig | None = None


@EnvConfig.register_subclass("gym_manipulator_extended")
@dataclass
class ExtendedEnvConfig(HILSerlRobotEnvConfig):
    """LeRobot's real-robot env config with the extended processor sections."""

    processor: ExtendedProcessorConfig = field(default_factory=ExtendedProcessorConfig)
