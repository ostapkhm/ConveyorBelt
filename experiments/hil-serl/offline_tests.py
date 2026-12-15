"""Level 2: the full HIL-SERL action pipeline offline, no robot.

Uses the real pieces: your env_config.json, run_env.make_processors (scene EE bounds +
LeaderFollowerProcessorStep), the real URDF FK/IK. Only the hardware is faked:
a stub env (motor names only) and a FakeLeader.

Each tick feeds the pipeline's joint targets back as the next follower observation,
i.e. it assumes the follower tracks perfectly.

Run from anywhere:
    uv run experiments/hil-serl/04_pipeline_offline.py
"""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import draccus
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
os.chdir(HERE.parents[1])  # urdf_path in the config is relative to the repo root
sys.path.insert(0, str(HERE))

import lerobot.rl.gym_manipulator as gm  # noqa: E402
from lerobot.lerobot_types import TransitionKey as K  # noqa: E402
from lerobot.processor.hil_processor import AddTeleopEventsAsInfoStep  # noqa: E402
from lerobot.robots.so_follower.robot_kinematic_processor import EEReferenceAndDelta  # noqa: E402
from lerobot.teleoperators.utils import TeleopEvents as E  # noqa: E402

import run_env  # noqa: E402  (patches gm.make_processors)
from leader_follower_step import LeaderFollowerProcessorStep  # noqa: E402

CONFIG = HERE / "configs" / "env_config.json"
MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
TOL = 0.002  # m

failures = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def finish():
    print()
    print("ALL PASSED" if not failures else f"{len(failures)} FAILED: {failures}")
    sys.exit(1 if failures else 0)


def jd(q):
    """joint array -> {"<motor>.pos": value}"""
    return {f"{m}.pos": float(v) for m, v in zip(MOTORS, q)}


class FakeLeader:
    """Stands in for SOLeaderFollower: no bus, no keyboard."""

    def __init__(self):
        self.joints = np.zeros(len(MOTORS))
        self.intervening = False
        self.followed = []
        self.episodes = 0

    def get_action(self):
        return jd(self.joints)

    def get_teleop_events(self):
        return {
            E.IS_INTERVENTION: self.intervening,
            E.SUCCESS: False,
            E.FAILURE: False,
            E.RERECORD_EPISODE: False,
            E.TERMINATE_EPISODE: False,
        }

    def follow(self, pos):
        self.followed.append(dict(pos))

    def start_episode(self):
        self.episodes += 1


# --- build the pipeline exactly as run_env does -------------------------------------------
cfg = draccus.parse(gm.GymManipulatorConfig, config_path=str(CONFIG), args=[])
# the follower's real calibration: run_env reads the gripper range from it (jaw angle in the collision model)
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION  # noqa: E402

calibration_file = HF_LEROBOT_CALIBRATION / "robots" / "so_follower" / f"{cfg.env.robot.id}.json"
calibration = {m: NS(**c) for m, c in json.loads(calibration_file.read_text()).items()}
env = NS(robot=NS(bus=NS(motors={m: None for m in MOTORS}, calibration=calibration)))
leader = FakeLeader()
run_env.DEBUG = False  # TickLogger would overwrite the hardware debug_ticks.jsonl
run_env.SIM_VIEW = False  # no viewer on a stub robot
_, action_proc = gm.make_processors(env, leader, cfg.env, cfg.device)

steps = action_proc.steps
kin = next(s for s in steps if isinstance(s, EEReferenceAndDelta)).kinematics
bounds = cfg.env.processor.inverse_kinematics.end_effector_bounds
lo, hi = np.array(bounds["min"]), np.array(bounds["max"])
step_m = np.array([cfg.env.processor.inverse_kinematics.end_effector_step_sizes[k] for k in "xyz"])
GRIP_HOME = cfg.env.processor.max_gripper_pos / 2  # mid-range, so "open" and "close" can both move it


def fk(q):
    return kin.forward_kinematics(np.asarray(q, dtype=float))[:3, 3]


def ik_to(xyz, q0):
    """Joint pose whose EE is at xyz (iterates the solver, keeps q0's orientation and gripper)."""
    target = kin.forward_kinematics(q0).copy()
    target[:3, 3] = xyz
    q = q0.copy()
    for _ in range(300):  # differential IK: each call is one velocity-limited step
        q[:5] = kin.inverse_kinematics(q, target)[:5]
    return q


def tick(policy_action, follower_q):
    """One env tick through the action pipeline. Returns (joint targets, executed action)."""
    tr = {
        K.OBSERVATION: jd(follower_q),
        K.ACTION: torch.tensor(policy_action, dtype=torch.float32),
        K.REWARD: 0.0,
        K.DONE: False,
        K.TRUNCATED: False,
        K.INFO: {},
        K.COMPLEMENTARY_DATA: {},
    }
    out = action_proc(tr)
    return out[K.ACTION].numpy().astype(float), out[K.COMPLEMENTARY_DATA]["teleop_action"]


def new_episode():
    leader.intervening = False
    action_proc.reset()


def settle(q, n=30):
    """Neutral ticks so the differential IK can finish converging to the last commanded target."""
    for _ in range(n):
        q, _ = tick([0, 0, 0, 1], q)
    return q


# --- 0. setup sanity -------------------------------------------------------------------------
print("EE bounds (arm base frame):", np.round(lo, 3), np.round(hi, 3))
names = [type(s).__name__ for s in steps]
print("pipeline:", names)
i_events = next(i for i, s in enumerate(steps) if isinstance(s, AddTeleopEventsAsInfoStep))
check(
    "LeaderFollowerProcessorStep right after AddTeleopEventsAsInfoStep",
    isinstance(steps[i_events + 1], LeaderFollowerProcessorStep),
)

q0 = np.zeros(len(MOTORS))
q0[-1] = GRIP_HOME
home = ik_to((lo + hi) / 2, q0)  # a pose with the EE in the middle of the box
ee_home = fk(home)
inside = bool(np.all(ee_home > lo) and np.all(ee_home < hi))
check("home EE inside the scene box", inside, f"home ee = {np.round(ee_home, 3)}  joints = {np.round(home, 1)}")
if not inside:
    sys.exit("Can't reach the box centre. Check that the MuJoCo arm_base frame matches the URDF base frame.")

# --- 1. policy, no intervention --------------------------------------------------------------
new_episode()
check("reset() reaches the leader (start_episode)", leader.episodes == 1)

q, executed = tick([0, 0, 0, 1], home)
check("policy [0,0,0,1] keeps the EE still", np.allclose(fk(q), ee_home, atol=TOL), f"moved {np.round(fk(q) - ee_home, 4)}")
check("gripper class 1 keeps the gripper", abs(q[-1] - GRIP_HOME) < 1.0, f"gripper {q[-1]:.1f}")
check("mimicking: leader.follow() got the follower pose", leader.followed[-1] == jd(home))
check("executed action = policy action padded to 5-D (droll 0 at index 3)",
      torch.allclose(executed, torch.tensor([0.0, 0, 0, 0, 1])), f"{executed}")

new_episode()
q, _ = tick([1, 0, 0, 1], home)
q = settle(q)  # differential IK reaches the target over a few ticks
d = fk(q) - ee_home
check("policy dx=+1 moves the EE +1 step in x", np.allclose(d, [step_m[0], 0, 0], atol=TOL), f"moved {np.round(d, 4)}")

# --- 2. intervention: the near-0 test --------------------------------------------------------
new_episode()
leader.intervening = True
# Grab with the arms 9 mm apart (like on the hardware): the clutch must absorb it.
leader.joints = ik_to(ee_home + [-0.006, -0.004, -0.005], home)
n_follow = len(leader.followed)
q, executed = tick([-1, 0, 0, 1], home)  # policy says -x, human holds still
check(
    "clutch: mismatch at grab time produces no motion",
    np.allclose(executed.numpy()[:3], 0, atol=1e-3) and np.allclose(fk(q), ee_home, atol=TOL),
    f"executed {np.round(executed.numpy(), 3)}, moved {np.round(fk(q) - ee_home, 4)}",
)

leader.joints = ik_to(fk(leader.joints) + [0.05, 0, 0], leader.joints)  # now move the leader 5 cm in x
q, executed = tick([-1, 0, 0, 1], q)  # policy says -x; the human must win
ex = executed.numpy()
check("executed action is 5-D (xyz, droll, gripper)", ex.shape == (5,), f"shape {ex.shape}")
check("executed action in [-1, 1] (xyz)", bool(np.all(np.abs(ex[:3]) <= 1.0 + 1e-6)), f"{np.round(ex, 3)}")
check("human +x overrides policy -x (dx = 1, not 0)", abs(ex[0] - 1.0) < 1e-3, f"{np.round(ex, 3)}")
d = fk(q) - ee_home
check(
    "follower EE moves toward the leader (+x), at most one step",  # differential IK: partial step per tick
    d[0] > 0 and np.linalg.norm(d) <= np.linalg.norm(step_m) + TOL,
    f"moved {np.round(d, 4)}",
)
check("no follow() while intervening", len(leader.followed) == n_follow)

# --- 3. gripper: intent with hysteresis (leader opening 0-100, absolute) ----------------------
lf_step = next(s for s in steps if isinstance(s, LeaderFollowerProcessorStep))
lo_g, hi_g = lf_step.grip_close_below, lf_step.grip_open_above
mid_g = (lo_g + hi_g) / 2
for g, cls, sign in [(hi_g + 20, 0, +1), (lo_g - 5, 2, -1)]:
    new_episode()
    leader.intervening = True
    leader.joints = home.copy()
    leader.joints[-1] = g
    q, executed = tick([0, 0, 0, 1], home)
    check(
        f"leader gripper {g:.0f} -> class {cls} -> follower gripper moves {'up' if sign > 0 else 'down'}",
        int(executed[-1]) == cls and np.sign(q[-1] - GRIP_HOME) == sign,
        f"class {int(executed[-1])}, follower gripper {GRIP_HOME} -> {q[-1]:.1f}",
    )

# hysteresis: inside the band the previous intent is kept, so a closed grip keeps squeezing
new_episode()
leader.intervening = True
leader.joints = home.copy()
classes = []
for g in [lo_g - 5, mid_g, mid_g, hi_g + 5, mid_g]:  # close, band, band, open, band
    leader.joints[-1] = g
    _, executed = tick([0, 0, 0, 1], home)
    classes.append(int(executed[-1]))
check("hysteresis: band keeps the previous intent", classes == [2, 2, 2, 0, 0], f"classes {classes}")
check("after OPEN, band still means open", lf_step.gripper_class(mid_g) == 0)

new_episode()
leader.intervening = True
leader.joints = home.copy()
leader.joints[-1] = mid_g
_, executed = tick([0, 0, 0, 1], home)
check("new episode, grab inside the band -> stay (1)", int(executed[-1]) == 1, f"class {int(executed[-1])}")


# --- 4. scene box: push toward each face -------------------------------------------------------
for axis, sgn in [(a, s) for a in range(3) for s in (+1, -1)]:
    new_episode()
    q = home.copy()
    a = [0.0, 0.0, 0.0, 1.0]
    a[axis] = float(sgn)
    for _ in range(150):
        q, _ = tick(a, q)
    ee = fk(q)
    face = hi[axis] if sgn > 0 else lo[axis]
    beyond = (ee[axis] - face) * sgn
    label = f"{'+-'[sgn < 0]}{'xyz'[axis]}"
    check(
        f"push {label}: EE never leaves the box",
        beyond <= TOL,
        f"stopped at {ee[axis]:.3f}, face at {face:.3f}"
        + ("" if beyond > -0.01 else "  (stopped short of the face: arm reach / IK limit)"),
    )

# --- 6. wrist roll: droll rides in the action and drives the wrist_roll joint directly ---------
# The IK step writes the roll into the wrist_roll joint itself (masked in placo); every check reads it
# from q, the joint targets sent to the robot.
ROLL = MOTORS.index("wrist_roll")
DEG = 1e-3  # deg; the pipeline output is float32
ik_step = next(s for s in steps if type(s).__name__ == "InverseKinematicsRLStep")
ROLL_STEP, (ROLL_LO, ROLL_HI) = ik_step.roll_step_deg, ik_step.roll_limits
check("the IK step drives wrist_roll and has the collision check",
      ik_step.roll_joint == "wrist_roll" and ik_step.roll_allowed is not None)
check("leader step sends droll (use_roll=True) for the same joint",
      lf_step.use_roll and lf_step.roll_joint == ik_step.roll_joint, f"use_roll {lf_step.use_roll}")
check("leader step and roll joint use the same step size", lf_step.roll_step_deg == ROLL_STEP,
      f"leader {lf_step.roll_step_deg}, joint {ROLL_STEP}")

# The roll mechanics are tested at a pose where a full +-160 deg roll stays clear of the arm,
# with the tip near the box centre. Section 8 tests a pose where it does not.
roll_home = np.array([0.0, -30.0, 20.0, 90.0, 0.0, GRIP_HOME])


def at_roll(q, r):
    return np.r_[q[:ROLL], r, q[ROLL + 1 :]]


new_episode()
q, _ = tick([0, 0, 0, 1], roll_home)  # 4-D action: no roll channel
r0 = roll_home[ROLL]
check("4-D action leaves the wrist roll where it is", abs(q[ROLL] - r0) < DEG, f"wrist_roll out {q[ROLL]:.2f}")
q = settle(q)
ee0, g0 = fk(q), q[-1]

N = min(20, int((ROLL_HI - r0) // ROLL_STEP))  # stay below the roll limit, so the way back is exact
max_dev, max_step, prev = 0.0, 0.0, q[ROLL]
for _ in range(N):
    # roll +1 and gripper class 2 (close). If droll leaked into the gripper, index 3 (= 1)
    # would be read as the gripper class "stay" and the gripper would not close.
    q, executed = tick([0, 0, 0, +1, 2], q)
    max_step, prev = max(max_step, abs(q[ROLL] - prev)), q[ROLL]
    max_dev = max(max_dev, float(np.linalg.norm(fk(q) - ee0)))
check(f"droll=+1 x{N} turns wrist_roll by {N} steps", abs(q[ROLL] - (r0 + N * ROLL_STEP)) < DEG,
      f"roll {r0:.1f} -> {q[ROLL]:.1f} (expected {r0 + N * ROLL_STEP:.1f})")
check("wrist_roll moves at most one step per tick", max_step <= ROLL_STEP + DEG, f"largest step {max_step:.2f} deg")
check("gripper obeys index 4 (class 2 closes), droll did not leak into the gripper", q[-1] < g0 - 1.0,
      f"gripper {g0:.1f} -> {q[-1]:.1f}")
check("stored (executed) action keeps droll: 5-D with droll at index 3",
      tuple(executed.shape) == (5,) and abs(float(executed[3]) - 1.0) < 1e-6, f"{executed}")
check("tip stays put while rolling (8 mm off-axis, IK compensates)", max_dev < 0.005,
      f"max deviation {max_dev * 1000:.1f} mm")

for _ in range(N):
    q, _ = tick([0, 0, 0, -1, 1], q)
check(f"droll=-1 x{N} brings the roll back", abs(q[ROLL] - r0) < DEG, f"roll {q[ROLL]:.1f}")
q = settle(q)
check("tip back on its spot after settling", float(np.linalg.norm(fk(q) - ee0)) < 0.001,
      f"{np.linalg.norm(fk(q) - ee0) * 1000:.2f} mm")

for sgn, limit in ((+1, ROLL_HI), (-1, ROLL_LO)):
    new_episode()
    q = at_roll(roll_home, limit - sgn * 1.0)  # 1 deg before the limit
    ee0 = fk(q)
    for _ in range(10):
        q, _ = tick([0, 0, 0, sgn, 1], q)
    check(f"roll stops at {limit:+.0f} deg and the tip does not drift",
          abs(q[ROLL] - limit) < DEG and float(np.linalg.norm(fk(q) - ee0)) < 0.001,
          f"roll {q[ROLL]:.1f}, tip moved {np.linalg.norm(fk(q) - ee0) * 1000:.2f} mm")

new_episode()
q, _ = tick([0, 0, 0, 1], at_roll(roll_home, 30.0))
check("new episode: roll starts from the observed wrist, not from the last episode", abs(q[ROLL] - 30.0) < DEG,
      f"roll {q[ROLL]:.1f}")

# --- 7. leader roll: joint-space clutch, rate limit, unwrapping, re-grab --------------------
new_episode()
q, _ = tick([0, 0, 0, 1], roll_home)  # not intervening: the roll starts from the observed wrist
r0 = q[ROLL]
leader.intervening = True
leader.joints = roll_home.copy()
leader.joints[ROLL] = roll_home[ROLL] + 40.0  # wrists 40 deg apart at the grab
q, executed = tick([0, 0, 0, 1], q)
check("leader action is 5-D (xyz, droll, gripper)", tuple(executed.shape) == (5,), f"{executed}")
check("roll clutch: wrists 40 deg apart at grab -> droll 0, roll unchanged",
      abs(float(executed[3])) < 1e-6 and abs(q[ROLL] - r0) < DEG,
      f"droll {float(executed[3]):.3f}, roll {q[ROLL]:.1f}")

for twist in (+30.0, -50.0):  # the human twists the leader, then holds still
    start = q[ROLL]
    leader.joints[ROLL] += twist
    drolls, rolls = [], []
    for _ in range(12):
        q, executed = tick([0, 0, 0, 1], q)
        drolls.append(round(float(executed[3]), 3))
        rolls.append(q[ROLL])
    inside = min(start, start + twist) - DEG <= min(rolls) and max(rolls) <= max(start, start + twist) + DEG
    check(f"leader {twist:+.0f} deg -> follower roll {twist:+.0f} deg, then stops (no runaway, no overshoot)",
          abs(q[ROLL] - (start + twist)) < DEG and inside and all(abs(d) <= 1 + 1e-6 for d in drolls),
          f"roll {start:.1f} -> {q[ROLL]:.1f}, droll per tick {drolls}")
for _ in range(20):  # let the position catch up: the leader tip moved a few mm with the twist (8 mm lever)
    q, _ = tick([0, 0, 0, 1], q)
err = float(np.linalg.norm(fk(q) - (fk(leader.joints) + lf_step._offset)))
check("follower tip follows the leader tip (+ clutch offset) after the twist", err < 0.002, f"{err * 1000:.2f} mm")

# unwrapping: the leader encoder jumps from +170 to -170 deg, which is a +20 deg twist
new_episode()
q, _ = tick([0, 0, 0, 1], roll_home)
r0 = q[ROLL]
leader.intervening = True
leader.joints = roll_home.copy()
leader.joints[ROLL] = 170.0
q, _ = tick([0, 0, 0, 1], q)  # grab
leader.joints[ROLL] = -170.0
for _ in range(10):
    q, _ = tick([0, 0, 0, 1], q)
check("unwrap: leader +170 -> -170 deg is a +20 deg twist, not -340", abs(q[ROLL] - (r0 + 20.0)) < DEG,
      f"roll {r0:.1f} -> {q[ROLL]:.1f}")

# re-grab: release, then grab again with the leader wrist somewhere else -> no motion
leader.intervening = False
q, _ = tick([0, 0, 0, 1], q)
roll_before = q[ROLL]
leader.intervening = True
leader.joints[ROLL] = -90.0
q, executed = tick([0, 0, 0, 1], q)
check("re-grab with a different leader roll: clutch re-captures, no jump",
      abs(float(executed[3])) < 1e-6 and abs(q[ROLL] - roll_before) < DEG,
      f"droll {float(executed[3]):.3f}, roll {roll_before:.1f} -> {q[ROLL]:.1f}")
leader.intervening = False

# --- 8. roll vs the arm: the IK never moves the roll, so each roll is checked before it happens ---
import placo  # noqa: E402

MARGIN = 0.005  # collision margin of the roll check (= placo's default self_collisions_margin)
MARGIN_TOL = 1e-4  # the other joints settle by a few um after the roll was checked
GRIPPER_LINKS = {"gripper_link", "moving_jaw_so101_v1_link"}
ARM_LINKS = {"upper_arm_link", "shoulder_link", "base_link"}

cm = kin.robot.collision_model
link = [g.name.rsplit("_", 1)[0] for g in cm.geometryObjects]
pairs = {(p.first, p.second) for p in cm.collisionPairs}
expected = {(i, j) for i, a in enumerate(link) for j, b in enumerate(link) if a in GRIPPER_LINKS and b in ARM_LINKS}
check("collision pairs: the whole gripper and the jaw against the upper arm, shoulder and base",
      len(pairs) > 0 and pairs == expected, f"{len(pairs)} pairs")


def gap(q):
    """Smallest gripper-to-arm distance [m] at joint pose q (LeRobot degrees)."""
    kin.forward_kinematics(np.asarray(q, dtype=float))
    return min(d.min_distance for d in kin.robot.distances())


# the IK's robot uses convex hulls for speed; a second one with the original meshes checks them
meshes = placo.RobotWrapper(cfg.env.processor.inverse_kinematics.urdf_path)
meshes.collision_model.removeAllCollisionPairs()
for p in cm.collisionPairs:
    meshes.collision_model.addCollisionPair(p)


def mesh_gap(q):
    for m, v in zip(MOTORS, q):
        meshes.set_joint(m, float(np.deg2rad(v)))
    meshes.update_kinematics()
    return min(d.min_distance for d in meshes.distances())


# A fixed pose (independent of the scene box) where rolling swings the camera into the upper arm:
# 0 deg 31 mm, 40 deg 9 mm, 45 deg 3 mm, 50 deg -3 mm, 60 deg -16 mm.
crash_pose = np.array([0.0, -60.0, 50.0, 90.0, 0.0, GRIP_HOME])
CRASH_ROLL = 50.0
check("test setup: the gripper is clear at roll 0 and inside the upper arm at roll 50",
      gap(crash_pose) > 4 * MARGIN and gap(at_roll(crash_pose, CRASH_ROLL)) < 0,
      f"{gap(crash_pose) * 1000:.1f} mm at roll 0, {gap(at_roll(crash_pose, CRASH_ROLL)) * 1000:.1f} mm at roll 50")

samples = [at_roll(p, r) for p in (home, roll_home, crash_pose) for r in (-120.0, -40.0, 0.0, 30.0, 45.0)]
over = max(gap(p) - mesh_gap(p) for p in samples)
check("convex hulls never report more distance than the real meshes", over < 1e-4, f"worst {over * 1000:+.3f} mm")

reset_pose = np.array(cfg.env.processor.reset.fixed_reset_joint_positions, dtype=float)
check("the reset pose is clear of the margin", gap(reset_pose) > 2 * MARGIN, f"{gap(reset_pose) * 1000:.1f} mm")

# 8a. rolling toward the arm one step per tick: goes as far as it safely can, then stops
new_episode()
q, closest = crash_pose.copy(), np.inf
for _ in range(30):
    q, executed = tick([0, 0, 0, +1, 1], q)
    closest = min(closest, gap(q))
check("rolling toward the arm: never closer than the margin", closest >= MARGIN - MARGIN_TOL, f"closest {closest * 1000:.1f} mm")
check("rolling toward the arm: rolls part of the way, stops short of the collision",
      10.0 < q[ROLL] < CRASH_ROLL, f"wrist_roll {crash_pose[ROLL]:.0f} -> {q[ROLL]:.1f}")
check("the stored action still says droll=+1 (what was asked, as with box clipping)",
      abs(float(executed[3]) - 1.0) < 1e-6, f"{executed}")

# 8b. the refused rolls did not pile up: the first step back moves the wrist at once
stopped = q[ROLL]
q, _ = tick([0, 0, 0, -1, 1], q)
check("after stopping, rolling back works on the first tick", abs(q[ROLL] - (stopped - ROLL_STEP)) < DEG,
      f"wrist_roll {stopped:.1f} -> {q[ROLL]:.1f}")

# 8c. already in contact (e.g. started there): a roll that increases the distance passes, a deeper one does not
IN_CONTACT, HALF = 60.0, 0.5 * ROLL_STEP
inside_pose = at_roll(crash_pose, IN_CONTACT)
d_away, d_in, d_deep = (gap(at_roll(crash_pose, IN_CONTACT + d)) for d in (-HALF, 0.0, HALF))
check("test setup: half a step more roll goes deeper into the arm", d_away > d_in > d_deep and d_in < 0,
      f"{d_away * 1000:.1f} / {d_in * 1000:.1f} / {d_deep * 1000:.1f} mm")
new_episode()
q_away, _ = tick([0, 0, 0, -0.5, 1], inside_pose)
new_episode()
q_deep, _ = tick([0, 0, 0, +0.5, 1], inside_pose)
check("in contact: a roll that moves away passes, one that goes deeper is refused",
      abs(q_away[ROLL] - (IN_CONTACT - HALF)) < DEG and abs(q_deep[ROLL] - IN_CONTACT) < DEG,
      f"away -> {q_away[ROLL]:.1f}, deeper -> {q_deep[ROLL]:.1f}")

# 8d. full rolls both ways from random poses in the box. With the IK constraint alone, some of these hit the arm.
rng = np.random.default_rng(1)
closest, drift, n_poses, n_stopped = np.inf, 0.0, 0, 0
while n_poses < 100:
    p = np.array([rng.uniform(-60, 60), rng.uniform(-100, 40), rng.uniform(-60, 95), rng.uniform(-20, 95), 0.0,
                  rng.uniform(0, 40)])
    ee0 = fk(p)
    if np.any(ee0 <= lo) or np.any(ee0 >= hi) or gap(p) < 2 * MARGIN:
        continue
    n_poses += 1
    for sgn in (+1, -1):
        new_episode()
        q = p.copy()
        for _ in range(int(ROLL_HI // ROLL_STEP)):
            q, _ = tick([0, 0, 0, sgn, 1], q)
            closest = min(closest, gap(q))
            drift = max(drift, float(np.linalg.norm(fk(q) - ee0)))
        n_stopped += abs(q[ROLL]) < ROLL_HI - ROLL_STEP
check("full rolls from 100 random poses: never closer than the margin", closest >= MARGIN - MARGIN_TOL,
      f"closest {closest * 1000:.1f} mm, {n_stopped} of {2 * n_poses} rolls stopped early")
check("full rolls from 100 random poses: the tip stays within 5 mm", drift < 0.005, f"worst {drift * 1000:.1f} mm")
new_episode()

finish()
