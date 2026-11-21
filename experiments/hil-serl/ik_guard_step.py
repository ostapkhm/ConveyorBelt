from dataclasses import dataclass, field

import numpy as np
import ik_guard

from lerobot.lerobot_types import TransitionKey
from lerobot.robots.so_follower.robot_kinematic_processor import InverseKinematicsRLStep
from lerobot.processor.pipeline import ProcessorStep, ProcessorStepRegistry

@ProcessorStepRegistry.register("ik_guard_processor")
@dataclass
class IKGuardProcessorStep(ProcessorStep):
    inner: InverseKinematicsRLStep
    step_sizes: np.ndarray            # m
    residual_tol: float = 0.003       # m
    sigma_floor: float = 0.0002       # m / deg
    jump_factor: float = 1.0          # multiplier on the legit-motion bound
    jump_cap_deg: float = 45.0
    n_holds: int = field(default=0, init=False)

    def __call__(self, transition):
        if self.inner.q_curr is None:
            return self.inner(transition)
        
        q_prev = np.array(self.inner.q_curr, dtype=float)

        action = transition[TransitionKey.ACTION]
        target = np.array([action["ee.x"], action["ee.y"], action["ee.z"]])

        out = self.inner(transition)
        comp_data = out[TransitionKey.COMPLEMENTARY_DATA]
        q_new = np.asarray(comp_data["IK_solution"], dtype=float)

        kin = self.inner.kinematics

        residual = np.linalg.norm(ik_guard.ee_pos(kin, q_new) - target)
        sigma_new = ik_guard.sigma_min(ik_guard.position_jacobian(kin, q_new))
        jump = np.max(np.abs(q_new[:5] - q_prev[:5]))

        sigma_prev = ik_guard.sigma_min(ik_guard.position_jacobian(kin, q_prev))
        bound = min(self.jump_cap_deg, self.jump_factor * np.linalg.norm(self.step_sizes) / sigma_prev)

        reason = None
        if residual > self.residual_tol:
            reason = "residual"
        elif jump > bound:
            reason = "jump"
        elif sigma_new < self.sigma_floor:
            reason = "sigma"

        if reason is not None:
            # hold the state
            self.inner.q_curr = q_prev.copy()

            for i, motor_name in enumerate(self.inner.motor_names):
                if motor_name != "gripper":
                    out[TransitionKey.ACTION][f"{motor_name}.pos"] = float(q_prev[i])

            comp_data["IK_solution"] = q_prev.copy()
            self.n_holds += 1

        comp_data["ik_guard"] = {"reason": reason, "residual": residual, 
                                 "sigma": sigma_new, "jump": jump, "bound": bound}
        return out

    def reset(self):
        return self.inner.reset()

    def transform_features(self, features):
        return self.inner.transform_features(features)

    def get_config(self) -> dict:
        # inner (with its kinematics) is not serializable; it is rebuilt by make_processors
        return {
            "step_sizes": np.asarray(self.step_sizes, dtype=float).tolist(),
            "residual_tol": self.residual_tol,
            "sigma_floor": self.sigma_floor,
            "jump_factor": self.jump_factor,
            "jump_cap_deg": self.jump_cap_deg,
        }
