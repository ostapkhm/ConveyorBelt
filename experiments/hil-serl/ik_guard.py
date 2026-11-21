import numpy as np

def ee_pos(kin, q):
    return kin.forward_kinematics(q)[:3, 3]

def position_jacobian(kin, q):
    kin.forward_kinematics(np.asarray(q, dtype=float))
    J = kin.robot.frame_jacobian(kin.target_frame_name, "local_world_aligned")

    arm = [n for n in kin.joint_names if n != "gripper"]
    cols = [kin.robot.get_joint_v_offset(n) for n in arm]
    
    Jp = J[:3, cols] * np.pi / 180 # convert to m/deg
    return Jp

def sigma_min(J):
    return np.linalg.svd(J, compute_uv=False)[-1]
