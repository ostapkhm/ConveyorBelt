"""HIL-SERL gym_manipulator with ConveyorBelt additions, injected without editing LeRobot:

1. EE bounds computed from the MuJoCo scene's workspace geom.
2. SOLeaderFollower used for "so_leader_follower" teleop configs; LeaderFollowerProcessorStep inserted
   after AddTeleopEventsAsInfoStep.
3. 5-D action [dx, dy, dz, droll, gripper]: LeRobot's 4-value neutral action is padded with
   droll = 0, and the delta / IK steps are swapped for the roll version in delta_roll_steps.
4. IK: gripper self-collision avoidance, wrist roll set directly (masked in placo) and refused if
   it would collide.
5. Reset moves the follower and the leader together over a share of reset_time_s, which is taken
   from the config (upstream make_robot_env doesn't pass it on).
6. TickLogger: one JSON line per tick in debug_ticks.jsonl, with the state, the action and every stage
   in between (set DEBUG = False to disable).

Shared state lives in Session, whose methods replace the gm functions.

Run from the repo root:
    uv run experiments/hil-serl/run_env.py --config_path=experiments/hil-serl/configs/env_config.json
"""

from dataclasses import dataclass, fields, replace
from pathlib import Path

import gymnasium as gym
import numpy as np

import lerobot.rl.gym_manipulator as gm
from lerobot.configs import parser
from lerobot.datasets import LeRobotDataset
from lerobot.robots.so_follower.robot_kinematic_processor import (
    EEReferenceAndDelta,
    InverseKinematicsRLStep,
    EEBoundsAndSafety
)
from lerobot.teleoperators.so_leader.config_so_leader import SOLeaderTeleopConfig
from lerobot.utils.constants import ACTION
from lerobot.utils.robot_utils import precise_sleep
from lerobot.model.kinematics import RobotKinematics

from lerobot.processor import (
    AddTeleopEventsAsInfoStep,
    InterventionActionProcessorStep,
    MapDeltaActionToRobotActionStep,
    MapTensorToDeltaActionDictStep,
    VanillaObservationProcessorStep
)

from tick_logger import TickLogger

from padding_roll_step import PaddingRollProcessorStep
import delta_roll_steps as drs
from extended_config import (
    ExtendedEnvConfig,
    ExtendedObservationConfig,
    ExtendedProcessorConfig,
    ExtendedResetConfig,
    SOLeaderFollowerConfig,
)
from robot_state_step import RobotStateStep
from gripper_collision import add_collision_checks, make_roll_check

from conveyor.safety import workspace_bounds
from conveyor.test_scene import build_model
from leader_follower import SOLeaderFollower
from leader_follower_step import LeaderFollowerProcessorStep



MODEL = build_model()
DEBUG = True
SIM_VIEW = False
LOG_PATH = Path(__file__).resolve().parent / "debug_ticks.jsonl"
TICKS_PER_REV = 4096  # STS3215 encoder resolution
RESET_DT = 0.015  # one interpolation step of the reset motion

_orig_make_processors = gm.make_processors
_orig_make_teleoperator_from_config = gm.make_teleoperator_from_config
_orig_reset_follower_position = gm.reset_follower_position


def make_teleoperator_from_config(cfg):
    # Not cfg.type: so100_leader/so101_leader are aliases of one class and .type returns "so100_leader".
    if isinstance(cfg, SOLeaderTeleopConfig):
        if not isinstance(cfg, SOLeaderFollowerConfig):
            cfg = SOLeaderFollowerConfig(**{f.name: getattr(cfg, f.name) for f in fields(cfg)})
        return SOLeaderFollower(cfg)
    return _orig_make_teleoperator_from_config(cfg)

def insert_roll_padding(action_proc, use_gripper):
    action_steps = action_proc.steps
    i = next(i for i, s in enumerate(action_proc.steps) if isinstance(s, InterventionActionProcessorStep))
    action_steps.insert(i, PaddingRollProcessorStep(use_gripper=use_gripper))

def insert_leader_follower_step(action_proc, teleop_device, env, cfg, use_gripper) -> None:
    """Put LeaderFollowerProcessorStep right after AddTeleopEventsAsInfoStep."""
    steps = action_proc.steps
    ee_ref = next(s for s in steps if isinstance(s, EEReferenceAndDelta))
    ik = cfg.processor.inverse_kinematics
    sizes = ik.end_effector_step_sizes
    step = LeaderFollowerProcessorStep(
        leader_device=teleop_device,
        motor_names=list(env.robot.bus.motors),
        kinematics=ee_ref.kinematics,
        end_effector_step_sizes=np.array([sizes[k] for k in "xyz"], dtype=float),
        use_gripper=use_gripper,
        use_roll=True,
        roll_step_deg=ik.roll_step_deg,
        grip_close_below=teleop_device.config.grip_close_below,
        grip_open_above=teleop_device.config.grip_open_above,
    )
    i = next(i for i, s in enumerate(steps) if isinstance(s, AddTeleopEventsAsInfoStep))
    steps.insert(i + 1, step)

def swap_step(action_proc, old_cls, new_step):
    """Replace the first step of type old_cls with new_step, keeping its position."""
    i = next(i for i, s in enumerate(action_proc.steps) if isinstance(s, old_cls))
    action_proc.steps[i] = new_step

class RollActionDataset(LeRobotDataset):
    """gm.control_loop hard-codes a 3/4-D action feature for recording (since LeRobot #5584).

    Record the 5-D roll layout declared by SOLeaderFollower.action_features instead, the same
    names as the existing demos.
    """

    @classmethod
    def create(cls, *args, features, **kwargs):
        features = {**features, ACTION: SOLeaderFollower.action_features.fget(None)}
        return super().create(*args, features=features, **kwargs)


class Session:
    """State shared by the patched gym_manipulator functions.

    gm.main() creates the env and the teleop device itself and calls the patched functions with
    LeRobot's fixed signatures, so what they share (and what shutdown() needs) lives here.
    The bound methods keep those signatures and replace the gm functions in install().
    """

    def __init__(self):
        self.reset_move_fraction = ExtendedResetConfig.reset_move_fraction
        self.env = None
        self.teleop = None
        self.sim_view = None

    def install(self):
        gm.make_processors = self.make_processors
        gm.make_teleoperator_from_config = make_teleoperator_from_config
        gm.reset_follower_position = self.reset_follower_position
        gm.LeRobotDataset = RollActionDataset

    def make_processors(self, env, teleop_device, cfg, device="cpu"):
        self.env, self.teleop = env, teleop_device

        if not isinstance(cfg.processor, ExtendedProcessorConfig):
            raise TypeError('the config needs "type": "gym_manipulator_extended" in its env section')

        obs = cfg.processor.observation or ExtendedObservationConfig()
        reset = cfg.processor.reset or ExtendedResetConfig()
        ik = cfg.processor.inverse_kinematics

        if ik.end_effector_bounds is None:
            ik.end_effector_bounds = workspace_bounds(MODEL)

        # roll adds a 5th action: [dx, dy, dz, droll, gripper]
        env.action_space = gym.spaces.Box(
            low=np.array([-1, -1, -1, -1, 0]), high=np.array([1, 1, 1, 1, 2]), dtype=np.float32
        )

        
        lerobot_obs = replace(obs, add_joint_velocity_to_observation=False, add_ee_pose_to_observation=False)
        lerobot_cfg = replace(cfg, processor=replace(cfg.processor, observation=lerobot_obs))
        env_proc, action_proc = _orig_make_processors(env, teleop_device, lerobot_cfg, device)

        # Own kinematics for the state: sharing the IK solver's would move its robot model
        fk = RobotKinematics(urdf_path=ik.urdf_path, target_frame_name=ik.target_frame_name,
                            joint_names=list(env.robot.bus.motors))

        state_step = RobotStateStep(
            motor_names=list(env.robot.bus.motors),
            dt=1.0 / cfg.fps,
            kinematics=fk,
            joint_positions=obs.add_joint_positions_to_observation,
            joint_velocity=obs.add_joint_velocity_to_observation,
            ee_pose=obs.add_ee_pose_to_observation,
            ee_velocity=obs.add_ee_velocity_to_observation,
            joint_velocity_limit=obs.joint_velocity_limit,
            ee_velocity_limits=obs.ee_velocity_limits,
        )
        i = next(i for i, s in enumerate(env_proc.steps) if isinstance(s, VanillaObservationProcessorStep))
        env_proc.steps.insert(i + 1, state_step)

        bounds = next(s for s in action_proc.steps if isinstance(s, EEBoundsAndSafety))
        bounds.raise_on_jump = False

        if cfg.processor.reset is not None:  # upstream make_robot_env doesn't pass it to RobotEnv
            env.reset_time_s = reset.reset_time_s
        self.reset_move_fraction = reset.reset_move_fraction

        use_gripper = cfg.processor.gripper.use_gripper if cfg.processor.gripper is not None else True

        insert_roll_padding(action_proc, use_gripper)
        if cfg.processor.control_mode == "leader":
            insert_leader_follower_step(action_proc, teleop_device, env, cfg, use_gripper)

        kin = next(s for s in action_proc.steps if isinstance(s, EEReferenceAndDelta)).kinematics
        # the IK solves the arm only: gripper and wrist roll are set directly by the IK step
        kin.solver.mask_dof("gripper")
        kin.solver.mask_dof("wrist_roll")
        add_collision_checks(kin)

        # gripper command 0..100 -> jaw angle in degrees, over the calibrated range
        cal = env.robot.bus.calibration["gripper"]
        gripper_deg_per_unit = (cal.range_max - cal.range_min) * 360.0 / TICKS_PER_REV / 100

        swap_step(action_proc, MapTensorToDeltaActionDictStep,
                drs.RollTensorToDeltaActionDictStep(use_gripper=use_gripper))
        swap_step(action_proc, MapDeltaActionToRobotActionStep,
                drs.RollDeltaActionToRobotActionStep())
        swap_step(action_proc, InverseKinematicsRLStep, drs.InverseKinematicsRLStep(
                kinematics=kin, motor_names=list(env.robot.bus.motors),
                initial_guess_current_joints=False, roll_joint="wrist_roll",
                roll_step_deg=ik.roll_step_deg,
                roll_limits=tuple(ik.roll_limits_deg),
                roll_allowed=make_roll_check(kin, margin=ik.roll_collision_margin_m),
                gripper_deg_per_unit=gripper_deg_per_unit))

        if DEBUG:
            tick_logger = TickLogger(
                action_proc, env_proc, state_step.state_names, kin, list(env.robot.bus.motors), LOG_PATH
            )
            action_proc.register_after_step_hook(tick_logger)
            env_proc.register_after_step_hook(tick_logger.on_env_step)
        if SIM_VIEW:
            from sim_view import SimView
            self.sim_view = SimView(action_proc, env.robot, teleop_device, MODEL, kin)
            action_proc.register_after_step_hook(self.sim_view)

        print("Action pipeline:", [type(s).__name__ for s in action_proc.steps])
        return env_proc, action_proc

    def reset_follower_position(self, robot_arm, target_position):
        """Replaces gm.reset_follower_position: moves the follower AND the leader to the reset pose together.

        LeRobot calls it from RobotEnv.reset() as reset_follower_position(self.robot, reset_pose):
          robot_arm        the follower robot (env.robot)
          target_position  fixed_reset_joint_positions, follower motor order, LeRobot units
        The motion takes reset_move_fraction of reset_time_s; RobotEnv.reset() waits out the rest.
        """
        leader = self.teleop
        if not isinstance(leader, SOLeaderFollower):  # gamepad, keyboard, offline fakes: unchanged
            return _orig_reset_follower_position(robot_arm, target_position)
        steps = max(int(self.reset_move_fraction * self.env.reset_time_s / RESET_DT), 2)

        leader.start_episode()
        leader.clear_events()

        names = list(robot_arm.bus.motors)
        target = dict(zip(names, np.asarray(target_position, dtype=float)))
        f0 = robot_arm.bus.sync_read("Present_Position")
        l0 = leader.bus.sync_read("Present_Position")

        for a in np.linspace(0.0, 1.0, steps):
            robot_arm.bus.sync_write("Goal_Position", {m: (1 - a) * f0[m] + a * target[m] for m in names})
            leader.bus.sync_write("Goal_Position", {m: (1 - a) * l0[m] + a * target[m] for m in names})
            precise_sleep(RESET_DT)

    def shutdown(self):
        def attempt(name, fn):
            try:
                fn()
            except Exception as e:
                print(f"shutdown: {name} failed: {e!r}")

        if self.sim_view is not None:
            attempt("viewer", self.sim_view.close)
        if self.teleop is not None:
            attempt("leader", self.teleop.disconnect)
        if self.env is not None:
            env = self.env
            attempt("follower", lambda: env.robot.bus.disconnect(disable_torque=False))


@dataclass
class ExtendedGymConfig(gm.GymManipulatorConfig):
    """LeRobot's gym_manipulator config, with the env section read as ExtendedEnvConfig."""

    env: ExtendedEnvConfig


@parser.wrap()
def main(cfg: ExtendedGymConfig) -> None:
    gm.main.__wrapped__(cfg)


session = Session()
session.install()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nCtrl+C, shutting down")
    finally:
        session.shutdown()
