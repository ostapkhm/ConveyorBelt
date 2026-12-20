"""HIL-SERL gym_manipulator with ConveyorBelt additions, injected without editing LeRobot:

1. EE bounds computed from the MuJoCo scene's workspace geom.
2. SOLeaderFollower used for "so101_leader" teleop configs; LeaderFollowerProcessorStep inserted
   after AddTeleopEventsAsInfoStep.
3. 5-D action [dx, dy, dz, droll, gripper]: the policy action is padded with droll = 0, and the
   delta / IK steps are swapped for the roll-aware versions in delta_roll_steps.
4. IK: gripper self-collision avoidance, wrist roll set directly (masked in placo) and refused if
   it would collide.
5. Reset moves the follower and the leader together over a share of reset_time_s, which is taken
   from the config (upstream make_robot_env doesn't pass it on).
6. TickLogger: one JSON line per tick in debug_ticks.jsonl (set DEBUG = False to disable).

Shared state lives in Session, whose methods replace the gm functions.

Run from the repo root:
    uv run --no-sync experiments/hil-serl/run_env.py --config_path=experiments/hil-serl/configs/env_config.json
"""

import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pinocchio as pin

import lerobot.rl.gym_manipulator as gm
from lerobot.datasets import LeRobotDataset
from lerobot.robots.so_follower.robot_kinematic_processor import EEReferenceAndDelta
from lerobot.teleoperators.so_leader.config_so_leader import SOLeaderTeleopConfig
from lerobot.robots.so_follower.robot_kinematic_processor import InverseKinematicsRLStep
from lerobot.robots.so_follower.robot_kinematic_processor import EEBoundsAndSafety
from lerobot.utils.constants import ACTION
from lerobot.utils.robot_utils import precise_sleep
from lerobot.model.kinematics import RobotKinematics

from padding_roll_step import PaddingRollProcessorStep
import delta_roll_steps as drs
from tcp_state_step import TcpStateStep

from conveyor.safety import workspace_bounds
from conveyor.test_scene import build_model
from leader_follower import SOLeaderFollower
from leader_follower_step import LeaderFollowerProcessorStep

from lerobot.processor import (
    AddTeleopEventsAsInfoStep,
    InterventionActionProcessorStep,
    MapDeltaActionToRobotActionStep,
    MapTensorToDeltaActionDictStep,
)

from tick_logger import TickLogger

MODEL = build_model()
DEBUG = True
SIM_VIEW = False
LOG_PATH = Path(__file__).resolve().parent / "debug_ticks.jsonl"
ROLL_STEP_DEG = 7.0  # roll per tick at droll = 1; shared by the leader step (encode) and the IK step (decode)
TRAIN_CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "train_config.json"


def tcp_velocity_limits(path=TRAIN_CONFIG_PATH):
    """Velocity clip limits for TcpStateStep, from policy.dataset_stats["observation.state"] in the
    train config, so the clip matches what the learner normalizes with. Values 6-8 are the linear
    and 9-11 the angular velocities; each limit is the larger of |min| and |max|.
    Returns {} (TcpStateStep's defaults apply) if the file or the 13-value stats are missing."""
    try:
        stats = json.loads(path.read_text())["policy"]["dataset_stats"]["observation.state"]
        lo, hi = np.abs(np.asarray(stats["min"], float)), np.abs(np.asarray(stats["max"], float))
        if lo.shape != (13,) or hi.shape != (13,):
            raise ValueError(f"expected 13 values, got {lo.shape[0]} / {hi.shape[0]}")
    except (OSError, KeyError, TypeError, ValueError) as e:
        print(f"TCP velocity limits: TcpStateStep defaults ({path.name} unusable: {e!r})")
        return {}
    lim = np.maximum(lo, hi)
    limits = {"max_lin_vel": tuple(lim[6:9].tolist()), "max_ang_vel": tuple(lim[9:12].tolist())}
    print(f"TCP velocity limits from {path.name}: {limits}")
    return limits

_orig_make_processors = gm.make_processors
_orig_make_teleoperator_from_config = gm.make_teleoperator_from_config
_orig_reset_follower_position = gm.reset_follower_position


def make_teleoperator_from_config(cfg):
    # Not cfg.type: so100_leader/so101_leader are aliases of one class and .type returns "so100_leader".
    if isinstance(cfg, SOLeaderTeleopConfig):
        return SOLeaderFollower(cfg)
    return _orig_make_teleoperator_from_config(cfg)

def insert_roll_padding(action_proc, use_gripper):
    steps = action_proc.steps
    i = next(i for i, s in enumerate(action_proc.steps) if isinstance(s, InterventionActionProcessorStep))
    steps.insert(i, PaddingRollProcessorStep(use_gripper=use_gripper))

def insert_leader_follower_step(action_proc, teleop_device, env, cfg, use_gripper) -> None:
    """Put LeaderFollowerProcessorStep right after AddTeleopEventsAsInfoStep."""
    steps = action_proc.steps
    ee_ref = next(s for s in steps if isinstance(s, EEReferenceAndDelta))
    sizes = cfg.processor.inverse_kinematics.end_effector_step_sizes
    step = LeaderFollowerProcessorStep(
        leader_device=teleop_device,
        motor_names=list(env.robot.bus.motors),
        kinematics=ee_ref.kinematics,
        end_effector_step_sizes=np.array([sizes[k] for k in "xyz"], dtype=float),
        use_gripper=use_gripper,
        use_roll=True,
        roll_step_deg=ROLL_STEP_DEG,
    )
    i = next(i for i, s in enumerate(steps) if isinstance(s, AddTeleopEventsAsInfoStep))
    steps.insert(i + 1, step)

def swap_step(action_proc, old_cls, new_step):
    """Replace the first step of type old_cls with new_step, keeping its position."""
    i = next(i for i, s in enumerate(action_proc.steps) if isinstance(s, old_cls))
    action_proc.steps[i] = new_step

def add_collision_checks(kinematics):
    # adding collision checks (convex hulls) for wrist camera and gripper
    cm = kinematics.robot.collision_model
    for g in cm.geometryObjects:
        if hasattr(g.geometry, "buildConvexHull"):
            g.geometry.buildConvexHull(True, "Qt")
            g.geometry = g.geometry.convex

    link_of = lambda g: g.name.rsplit("_", 1)[0]
    gripper = ("gripper_link", "moving_jaw_so101_v1_link")
    targets = ("upper_arm_link", "shoulder_link", "base_link")

    cm.removeAllCollisionPairs()
    for i, a in enumerate(cm.geometryObjects):
        if link_of(a) not in gripper:
            continue
        for j, b in enumerate(cm.geometryObjects):
            if link_of(b) in targets:
                cm.addCollisionPair(pin.CollisionPair(i, j))

    kinematics.solver.mask_dof("gripper")
    avoid = kinematics.solver.add_avoid_self_collisions_constraint()

    # raising weight on soft constraints to avoid intersections
    avoid.configure("self_collisions", "soft", 1e3)

    # masking wrist roll to control it directly (the same as gripper)
    kinematics.solver.mask_dof("wrist_roll")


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

    def __init__(self, reset_move_fraction: float = 0.45, reset_dt: float = 0.015):
        self.reset_move_fraction = reset_move_fraction  # share of reset_time_s spent moving
        self.reset_dt = reset_dt  # one interpolation step, as in gm.reset_follower_position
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

        # roll adds a 5th action: [dx, dy, dz, droll, gripper]
        env.action_space = gym.spaces.Box(
            low=np.array([-1, -1, -1, -1, 0]), high=np.array([1, 1, 1, 1, 2]), dtype=np.float32
        )
        cfg.processor.inverse_kinematics.end_effector_bounds = workspace_bounds(MODEL)
        print("EE bounds from scene:", cfg.processor.inverse_kinematics.end_effector_bounds)
        env_proc, action_proc = _orig_make_processors(env, teleop_device, cfg, device)

        # Changing observation space as in paper
        ik = cfg.processor.inverse_kinematics
        fk = RobotKinematics(urdf_path=ik.urdf_path, target_frame_name=ik.target_frame_name,
                            joint_names=list(env.robot.bus.motors))
        assert type(env_proc.steps[0]).__name__ == "VanillaObservationProcessorStep"
        env_proc.steps.insert(1, TcpStateStep(kinematics=fk, dt=1.0 / cfg.fps, **tcp_velocity_limits()))
        print("Env pipeline:", [type(s).__name__ for s in env_proc.steps])


        bounds = next(s for s in action_proc.steps if isinstance(s, EEBoundsAndSafety))
        bounds.raise_on_jump = False
        bounds.max_ee_step_m = 0.1

        if cfg.processor.reset is not None:  # upstream make_robot_env doesn't pass it to RobotEnv
            env.reset_time_s = cfg.processor.reset.reset_time_s

        use_gripper = cfg.processor.gripper.use_gripper if cfg.processor.gripper is not None else False

        insert_roll_padding(action_proc, use_gripper)
        if cfg.processor.control_mode == "leader":
            insert_leader_follower_step(action_proc, teleop_device, env, cfg, use_gripper)

        kin = next(s for s in action_proc.steps if isinstance(s, EEReferenceAndDelta)).kinematics
        add_collision_checks(kin)

        cal = env.robot.bus.calibration["gripper"]
        gripper_deg_per_unit = (cal.range_max - cal.range_min) * 360 / 4096 / 100

        swap_step(action_proc, MapTensorToDeltaActionDictStep,
                drs.MapTensorToDeltaActionDictStep(use_gripper=use_gripper, use_roll=True))
        swap_step(action_proc, MapDeltaActionToRobotActionStep,
                drs.MapDeltaActionToRobotActionStep())
        swap_step(action_proc, InverseKinematicsRLStep, drs.InverseKinematicsRLStep(
                kinematics=kin, motor_names=list(env.robot.bus.motors),
                initial_guess_current_joints=False, roll_joint="wrist_roll",
                roll_step_deg=ROLL_STEP_DEG, roll_allowed=drs.make_roll_check(kin),
                gripper_deg_per_unit=gripper_deg_per_unit))

        if DEBUG:
            action_proc.register_after_step_hook(TickLogger(action_proc, kin, list(env.robot.bus.motors), LOG_PATH))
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
        steps = max(int(self.reset_move_fraction * self.env.reset_time_s / self.reset_dt), 2)

        leader.start_episode()
        leader.clear_events()

        names = list(robot_arm.bus.motors)
        target = dict(zip(names, np.asarray(target_position, dtype=float)))
        f0 = robot_arm.bus.sync_read("Present_Position")
        l0 = leader.bus.sync_read("Present_Position")

        for a in np.linspace(0.0, 1.0, steps):
            robot_arm.bus.sync_write("Goal_Position", {m: (1 - a) * f0[m] + a * target[m] for m in names})
            leader.bus.sync_write("Goal_Position", {m: (1 - a) * l0[m] + a * target[m] for m in names})
            precise_sleep(self.reset_dt)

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


session = Session()
session.install()

if __name__ == "__main__":
    try:
        gm.main()
    except KeyboardInterrupt:
        print("\nCtrl+C, shutting down")
    finally:
        session.shutdown()
