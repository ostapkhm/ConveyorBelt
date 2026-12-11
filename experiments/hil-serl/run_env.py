"""HIL-SERL gym_manipulator with ConveyorBelt additions, injected without editing LeRobot:

1. EE bounds computed from the MuJoCo scene's workspace geom.
2. SOLeaderFollower used for "so101_leader" teleop configs.
3. LeaderFollowerProcessorStep inserted after AddTeleopEventsAsInfoStep.
4. TickLogger: one JSON line per tick in debug_ticks.jsonl (set DEBUG = False to disable).

Run from the repo root:
    uv run experiments/hil-serl/run_env.py --config_path=experiments/hil-serl/configs/env_config.json
"""

import json
import time
from pathlib import Path
import functools

import numpy as np
import pinocchio as pin

import lerobot.rl.gym_manipulator as gm
from lerobot.lerobot_types import TransitionKey
from lerobot.processor.hil_processor import AddTeleopEventsAsInfoStep, InterventionActionProcessorStep
from lerobot.robots.so_follower.robot_kinematic_processor import EEReferenceAndDelta
from lerobot.teleoperators.so_leader.config_so_leader import SOLeaderTeleopConfig
from lerobot.robots.so_follower.robot_kinematic_processor import InverseKinematicsRLStep
from lerobot.teleoperators.utils import TeleopEvents as E
from lerobot.robots.so_follower.robot_kinematic_processor import EEBoundsAndSafety
from lerobot.utils.robot_utils import precise_sleep

from roll import RollState, install_roll_ik, RollActionStep
from padding_5dstep import Padding5DProcessorStep

from conveyor.safety import workspace_bounds
from conveyor.test_scene import build_model
from leader_follower import SOLeaderFollower
from leader_follower_step import LeaderFollowerProcessorStep

MODEL = build_model()
DEBUG = True
SIM_VIEW = False
LOG_PATH = Path(__file__).resolve().parent / "debug_ticks.jsonl"

_orig_make_processors = gm.make_processors
_orig_make_teleoperator_from_config = gm.make_teleoperator_from_config
_orig_reset_follower_position = gm.reset_follower_position


def _r(x, n=4):
    return np.round(np.asarray(x, dtype=float), n).tolist()


class TickLogger:
    """after_step hook: collects what each stage did and writes one JSON record per tick.

    follower_q / follower_ee   follower joints (deg) and FK position (m), arm base frame
    leader_q / leader_ee       leader joints and FK position
    policy_action              action entering the pipeline (neutral [0,0,0,1] with mode: null)
    intervening                IS_INTERVENTION after AddTeleopEventsAsInfoStep
    executed                   action after InterventionActionProcessorStep (what gets stored)
    ee_target / ee_clipped     EE target before / after the scene box
    ik_q                       joint targets sent to the follower (held joints if the IK guard held)
    ik_guard                   IKGuardProcessorStep diagnostics: reason (None = accepted), residual,
                               sigma, jump, bound
    """

    def __init__(self, action_proc, kinematics, motors, path=LOG_PATH):
        self.steps = action_proc.steps
        self.kin = kinematics
        self.motors = motors
        self.file = open(path, "w")
        self.tick = {}
        self.failed = False
        print(f"TickLogger -> {path}")

    def _fk(self, q):
        return _r(self.kin.forward_kinematics(np.asarray(q, dtype=float))[:3, 3])

    def _joints(self, d):
        return _r([d.get(f"{m}.pos", np.nan) for m in self.motors], 1)

    def __call__(self, idx, tr):
        try:
            self._record(idx, tr)
        except Exception as e:
            if not self.failed:
                print(f"TickLogger error at step {idx} ({type(self.steps[idx]).__name__}): {e!r}")
                self.failed = True

    def _record(self, idx, tr):
        step = type(self.steps[idx]).__name__
        a = tr.get(TransitionKey.ACTION)
        info = tr.get(TransitionKey.INFO) or {}
        comp = tr.get(TransitionKey.COMPLEMENTARY_DATA) or {}
        t = self.tick

        if idx == 0:  # after AddTeleopActionAsComplimentaryDataStep: leader joints are in teleop_action
            t.clear()
            t["t"] = round(time.perf_counter(), 3)
            obs = tr[TransitionKey.OBSERVATION]
            t["follower_q"] = self._joints(obs)
            t["follower_ee"] = self._fk(t["follower_q"])
            t["policy_action"] = _r(a)
            ik_prev = comp.get("IK_solution")
            if ik_prev is not None:
                t["ref_ee"] = self._fk(ik_prev)
            lead = comp.get("teleop_action")
            if isinstance(lead, dict):
                t["leader_q"] = self._joints(lead)
                t["leader_ee"] = self._fk(t["leader_q"])
        elif step == "AddTeleopEventsAsInfoStep":
            t["intervening"] = bool(info.get(E.IS_INTERVENTION, False))
        elif step == "InterventionActionProcessorStep":
            t["executed"] = _r(a)
        elif step == "EEReferenceAndDelta":
            t["ee_target"] = _r([a["ee.x"], a["ee.y"], a["ee.z"]])
        elif step == "EEBoundsAndSafety":
            t["ee_clipped"] = _r([a["ee.x"], a["ee.y"], a["ee.z"]])
        elif step in ("InverseKinematicsRLStep", "IKGuardProcessorStep"):
            t["ik_q"] = self._joints(a)
            guard = comp.get("ik_guard")
            if guard is not None:
                t["ik_guard"] = {k: v if k == "reason" else round(float(v), 6) for k, v in guard.items()}
        elif step == "RollActionStep":
            t["roll_cmd"] = comp.get("roll_cmd")

        if idx == len(self.steps) - 1:
            self.file.write(json.dumps(t) + "\n")
            self.file.flush()
            reason = (t.get("ik_guard") or {}).get("reason")
            roll_cmd = t.get("roll_cmd")
            roll_meas = (t.get("follower_q") or [None] * 5)[4]  # measured wrist_roll (deg)
            print(
                f"int={t.get('intervening')!s:5} exec={t.get('executed')} "
                f"f_ee={t.get('follower_ee')} l_ee={t.get('leader_ee')} tgt={t.get('ee_clipped')}"
                + (f" roll cmd={roll_cmd:.1f} meas={roll_meas}" if roll_cmd is not None else "")
                + (f"  HOLD({reason})" if reason else "")
            )


def make_teleoperator_from_config(cfg):
    # Not cfg.type: so100_leader/so101_leader are aliases of one class and .type returns "so100_leader".
    if isinstance(cfg, SOLeaderTeleopConfig):
        return SOLeaderFollower(cfg)
    return _orig_make_teleoperator_from_config(cfg)


def insert_leader_follower_step(action_proc, teleop_device, env, cfg, roll_state) -> None:
    """Put LeaderFollowerProcessorStep right after AddTeleopEventsAsInfoStep."""
    steps = action_proc.steps
    ee_ref = next(s for s in steps if isinstance(s, EEReferenceAndDelta))
    sizes = cfg.processor.inverse_kinematics.end_effector_step_sizes
    step = LeaderFollowerProcessorStep(
        leader_device=teleop_device,
        motor_names=list(env.robot.bus.motors),
        kinematics=ee_ref.kinematics,
        end_effector_step_sizes=np.array([sizes[k] for k in "xyz"], dtype=float),
        use_gripper=cfg.processor.gripper.use_gripper if cfg.processor.gripper is not None else False,
        roll_state=roll_state
    )
    i = next(i for i, s in enumerate(steps) if isinstance(s, AddTeleopEventsAsInfoStep))
    steps.insert(i + 1, step)


def insert_roll_action_step(action_proc, cfg, state):
    steps = action_proc.steps
    use_gripper = cfg.processor.gripper.use_gripper if cfg.processor.gripper is not None else False
    i = next(i for i, s in enumerate(action_proc.steps) if isinstance(s, InterventionActionProcessorStep))
    steps.insert(i + 1, RollActionStep(state=state, use_gripper=use_gripper))

def insert_5d_padding(action_proc, cfg):
    steps = action_proc.steps
    use_gripper = cfg.processor.gripper.use_gripper if cfg.processor.gripper is not None else False

    i = next(i for i, s in enumerate(action_proc.steps) if isinstance(s, InterventionActionProcessorStep))
    steps.insert(i, Padding5DProcessorStep(use_gripper=use_gripper))

RUNTIME = {}

RESET_STEPS, RESET_DT = 50, 0.015

def reset_follower_position(robot_arm, target_position):
    """Replaces gm.reset_follower_position: moves the follower AND the leader to the reset pose together.

    LeRobot calls it from RobotEnv.reset() as reset_follower_position(self.robot, reset_pose):
      robot_arm        the follower robot (env.robot)
      target_position  fixed_reset_joint_positions, follower motor order, LeRobot units
    The leader is not passed in, so it comes from RUNTIME (set in make_processors).
    """
    leader = RUNTIME.get("teleop")
    if not isinstance(leader, SOLeaderFollower): # gamepad, keyboard, offline fakes: unchanged
        return _orig_reset_follower_position(robot_arm, target_position)

    leader.start_episode()
    leader.clear_events()

    names = list(robot_arm.bus.motors)
    target = dict(zip(names, np.asarray(target_position, dtype=float)))
    f0 = robot_arm.bus.sync_read("Present_Position")
    l0 = leader.bus.sync_read("Present_Position")

    for a in np.linspace(0.0, 1.0, RESET_STEPS):
        robot_arm.bus.sync_write("Goal_Position", {m: (1 - a) * f0[m] + a * target[m] for m in names})
        leader.bus.sync_write("Goal_Position", {m: (1 - a) * l0[m] + a * target[m] for m in names})
        precise_sleep(RESET_DT)

def make_processors(env, teleop_device, cfg, device="cpu"):
    cfg.processor.inverse_kinematics.end_effector_bounds = workspace_bounds(MODEL)
    print("EE bounds from scene:", cfg.processor.inverse_kinematics.end_effector_bounds)
    env_proc, action_proc = _orig_make_processors(env, teleop_device, cfg, device)

    bounds = next(s for s in action_proc.steps if isinstance(s, EEBoundsAndSafety))
    bounds.raise_on_jump = False
    bounds.max_ee_step_m = 0.1

    RUNTIME["env"] = env
    RUNTIME["teleop"] = teleop_device

    roll_state = RollState()
    RUNTIME["roll_state"] = roll_state
    
    if cfg.processor.control_mode == "leader":
        insert_leader_follower_step(action_proc, teleop_device, env, cfg, roll_state)

    kin = next(s for s in action_proc.steps if isinstance(s, EEReferenceAndDelta)).kinematics
    kin.robot.set_velocity_limits(np.deg2rad(80.0))
    kin.solver.enable_velocity_limits(True)
    kin.solver.dt = 1.0 / cfg.fps
    kin.inverse_kinematics = functools.partial(kin.inverse_kinematics, max_iters=1)

    # adding collision checks (convex hulls) for wrist camera and gripper
    cm = kin.robot.collision_model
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

    kin.solver.mask_dof("gripper")
    avoid = kin.solver.add_avoid_self_collisions_constraint()

    # raising weight on soft constraints to avoid intersections
    avoid.configure("self_collisions", "soft", 1e3)
    
    install_roll_ik(kin, roll_state)
    insert_roll_action_step(action_proc, cfg, roll_state)

    insert_5d_padding(action_proc, cfg)
    
    if DEBUG:
        kin = next(s for s in action_proc.steps if isinstance(s, EEReferenceAndDelta)).kinematics
        action_proc.register_after_step_hook(TickLogger(action_proc, kin, list(env.robot.bus.motors)))
    if SIM_VIEW:
        from sim_view import SimView

        kin = next(s for s in action_proc.steps if isinstance(s, EEReferenceAndDelta)).kinematics
        view = SimView(action_proc, env.robot, teleop_device, MODEL, kin)
        action_proc.register_after_step_hook(view)
        RUNTIME["sim_view"] = view

    print("Action pipeline:", [type(s).__name__ for s in action_proc.steps])
    return env_proc, action_proc


def shutdown():
    def attempt(name, fn):
        try:
            fn()
        except Exception as e:
            print(f"shutdown: {name} failed: {e!r}")

    view = RUNTIME.get("sim_view")
    if view is not None:
        attempt("viewer", view.close)
    teleop = RUNTIME.get("teleop")
    if teleop is not None:
        attempt("leader", teleop.disconnect)
    env = RUNTIME.get("env")
    if env is not None:
        attempt("follower", lambda: env.robot.bus.disconnect(disable_torque=False))

gm.make_processors = make_processors
gm.make_teleoperator_from_config = make_teleoperator_from_config
gm.reset_follower_position = reset_follower_position

if __name__ == "__main__":
    try:
        gm.main()
    except KeyboardInterrupt:
        print("\nCtrl+C, shutting down")
    finally:
        shutdown()
