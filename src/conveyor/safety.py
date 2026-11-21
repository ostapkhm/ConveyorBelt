import mujoco
import numpy as np
import itertools

def workspace_bounds(model, geom="workspace", base="arm_base"):
    """Get workspace bounds w.r.t. SO-101 arm frame."""

    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    g, b = model.geom(geom).id, model.body(base).id
    c, h = data.geom_xpos[g], model.geom_size[g]
    corners = np.array(list(itertools.product(*zip(c - h, c + h))))
    R, p = data.xmat[b].reshape(3, 3), data.xpos[b]
    local = (corners - p) @ R
    return {"min": local.min(0).tolist(), "max": local.max(0).tolist()}
