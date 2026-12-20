"""Config flags that choose what observation.state contains (see RobotStateStep).

LeRobot's ObservationConfig has flags for the joint velocity and the tip pose, but none for the tip
velocity or for leaving out the joint positions. ExtendedObservationConfig adds them. The other two
classes only make LeRobot's env config use it.

Importing this file registers the env type "gym_manipulator_extended". A train config that uses it needs
"type": "gym_manipulator_extended" in its "env" section, and the script that loads it must import this file first.
"""

from dataclasses import dataclass, field

from lerobot.envs.configs import EnvConfig, HILSerlProcessorConfig, HILSerlRobotEnvConfig, ObservationConfig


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
class ExtendedProcessorConfig(HILSerlProcessorConfig):
    """LeRobot's processor config with the additional observation flags."""

    observation: ExtendedObservationConfig | None = None


@EnvConfig.register_subclass("gym_manipulator_extended")
@dataclass
class ExtendedEnvConfig(HILSerlRobotEnvConfig):
    """LeRobot's real-robot env config with the additional observation flags."""

    processor: ExtendedProcessorConfig = field(default_factory=ExtendedProcessorConfig)
