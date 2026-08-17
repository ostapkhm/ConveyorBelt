import os
import time
import numpy as np
import pybullet as p
import pybullet_data


def create_box(dims, position, color=[0.6, 0.6, 0.6, 1]):
    """Creates a static box in PyBullet using full dimensions (LxWxH)."""
    half_extents = np.array(dims) / 2.0
    col_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
    vis_id = p.createVisualShape(p.GEOM_BOX, halfExtents=half_extents, rgbaColor=color)
    return p.createMultiBody(
        baseMass=0,
        baseCollisionShapeIndex=col_id,
        baseVisualShapeIndex=vis_id,
        basePosition=position
    )


def set_up_environment():
    p.connect(p.GUI)
    p.setGravity(0, 0, -9.81)

    # Load Ground Plane
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.loadURDF("plane.urdf")


    # Full dimensions (Length, Width, Height)
    box1_dims = np.array([0.05, 0.09, 0.075])   # Motor section
    box2_dims = np.array([0.5, 0.16, 0.075])    # Belt
    box3_dims = np.array([0.14, 0.13, 0.085])   # Basement

    pos1 = box1_dims / 2.0
    pos2 = box2_dims / 2.0 + np.array([0.02, box1_dims[1], 0])
    pos3 = pos2 + np.array([0, -box2_dims[1]/2 -box3_dims[1]/2, -pos2[2] + box3_dims[2] / 2.0])

    box1_id = create_box(box1_dims, pos1, color=[0.2, 0.2, 0.2, 1])
    box2_id = create_box(box2_dims, pos2, color=[0.1, 0.5, 0.2, 1])
    box3_id = create_box(box3_dims, pos3, color=[0.4, 0.4, 0.4, 1])

    obstacle_ids = [box1_id, box2_id, box3_id]

    # Load the SO-101 Arm
    urdf_path = "urdfs/SO101/so101_new_calib.urdf"  
    urdf_dir = os.path.dirname(os.path.abspath(urdf_path))
    p.setAdditionalSearchPath(urdf_dir)  
    
    robot_id = p.loadURDF(
        urdf_path,
        basePosition=[pos3[0], pos3[1] - box3_dims[1] / 3, pos3[2] + box3_dims[2] / 2],
        baseOrientation=p.getQuaternionFromEuler([0, 0, np.pi/2]),
        useFixedBase=True,
        flags=p.URDF_USE_INERTIA_FROM_FILE | p.URDF_USE_SELF_COLLISION_EXCLUDE_PARENT
    )
    
    return robot_id, obstacle_ids


def main():
    robot_id, obstacle_ids = set_up_environment()
    
    joint_id = 0
    j_lower = p.getJointInfo(robot_id, joint_id)[8]
    j_upper = p.getJointInfo(robot_id, joint_id)[9]

    target_pos = j_upper

    
    p.setJointMotorControlArray(
        robot_id, 
        [joint_id], 
        p.POSITION_CONTROL, 
        targetPositions=[target_pos]
    )

    # Step simulation to allow physics/PD controller to settle
    for _ in range(5000):
        p.stepSimulation()
        time.sleep(0.5)

if __name__ == "__main__":
    main()
