"""Keeps the gripper from hitting the arm: collision pairs for the IK solver, and a check for roll.

add_collision_checks() sets up the robot's collision model and adds a self-collision constraint
to the placo IK solver, so the IK steers the gripper around the arm. make_roll_check() returns the
check InverseKinematicsRLStep runs before a roll, which the solver can't refuse by itself because
the wrist roll is masked (set directly, not solved for).

Link names are those of the SO-101 URDF (models/SO101/my_arm.urdf).
"""

import numpy as np
import pinocchio as pin

GRIPPER_LINKS = ("gripper_link", "moving_jaw_so101_v1_link")  # the gripper body and its jaw
ARM_LINKS = ("upper_arm_link", "shoulder_link", "base_link")  # with what the gripper can collide
SELF_COLLISION_WEIGHT = 1e3  # weight of the soft self-collision constraint in the IK
ROLL_MARGIN_M = 0.005  # a roll may not bring the gripper closer than this to ARM_LINKS


def add_collision_checks(kinematics) -> None:
    """Check the gripper against the arm in `kinematics` and make its IK avoid contact.

    Every mesh is replaced by its convex hull (the distance queries need convex shapes), and the
    only collision pairs are GRIPPER_LINKS x ARM_LINKS. The pairs are also what make_roll_check
    measures.
    """
    cm = kinematics.robot.collision_model
    for g in cm.geometryObjects:
        if hasattr(g.geometry, "buildConvexHull"):
            g.geometry.buildConvexHull(True, "Qt")
            g.geometry = g.geometry.convex

    def link_of(geom):
        return geom.name.rsplit("_", 1)[0]

    cm.removeAllCollisionPairs()
    for i, a in enumerate(cm.geometryObjects):
        if link_of(a) not in GRIPPER_LINKS:
            continue
        for j, b in enumerate(cm.geometryObjects):
            if link_of(b) in ARM_LINKS:
                cm.addCollisionPair(pin.CollisionPair(i, j))

    avoid = kinematics.solver.add_avoid_self_collisions_constraint()
    avoid.configure("self_collisions", "soft", SELF_COLLISION_WEIGHT)


def make_roll_check(kinematics, margin: float = ROLL_MARGIN_M):
    """Returns allowed(q_new, q_prev) for the IK step's roll check (needs add_collision_checks first).

    A roll is refused if it brings the gripper closer than `margin` [m] to ARM_LINKS and doesn't
    increase the distance; rolling away from contact is always allowed.
    """

    def min_distance(q):
        kinematics.forward_kinematics(np.asarray(q, dtype=float))
        return min(d.min_distance for d in kinematics.robot.distances())

    def allowed(q_new, q_prev):
        d_new = min_distance(q_new)
        return d_new >= margin or d_new > min_distance(q_prev)

    return allowed
