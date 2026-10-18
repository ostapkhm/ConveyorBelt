import os
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist, squareform
from collections import defaultdict
from a_star import AStarAlgorithm

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco

from recorder import Recorder
from build_scene import build_model
from time_scaling_experiment import move_to
import utils
 
np.set_printoptions(precision=3, suppress=True, linewidth=100)

def does_collide(model, data, q):
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    mujoco.mj_collision(model, data)
    return data.ncon != 0

def path_collides(model, data, q_start, q_goal, n_steps=1_000):
    """Local planner that checks for collision."""
    delta = q_goal - q_start
    for u in np.linspace(0, 1, n_steps):
        data.qpos[:] = q_start + u * delta
        mujoco.mj_kinematics(model, data)
        mujoco.mj_collision(model, data)
        if data.ncon:
            return True
    return False


def sample_configurations(model, data, n_sampled_points, seed=42):
    low = model.jnt_range[:, 0].copy()
    high = model.jnt_range[:, 1].copy()
    rng = np.random.default_rng(seed)
    sampled_configurations = rng.uniform(low, high, size=(n_sampled_points, model.njnt))

    in_collision_mask = np.zeros(n_sampled_points).astype(bool)

    for i in range(n_sampled_points):
        data.qpos[:] = sampled_configurations[i]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_collision(model, data)
        in_collision_mask[i] = (data.ncon !=0) 

    return sampled_configurations[~in_collision_mask]


def build_knn_graph(model, data, n_sampled_points, W, k = 5, n_interpolation_steps = 1_000):
    sampled_configurations = sample_configurations(model, data, n_sampled_points)
    pairwise_distances = squareform(pdist(sampled_configurations * W))

    sorted_indexes = np.argsort(pairwise_distances, axis=1)
    k_sorted_indexes = sorted_indexes[:, 1:k + 1]

    m = len(sampled_configurations)
    knn_graph = defaultdict(list)
    seen = set()
    for i in range(m):
        for j in k_sorted_indexes[i]:
            j = int(j)
            key = (min(i, j), max(i, j))
            if key in seen:
                continue
            seen.add(key)
            if not path_collides(model, data, sampled_configurations[i],
                                sampled_configurations[j], n_interpolation_steps):
                d = float(pairwise_distances[i, j])
                knn_graph[i].append((j, d))
                knn_graph[j].append((i, d))

    return knn_graph, sampled_configurations


def save_roadmap(path, samples, knn_graph, W):
    edges = np.array(sorted({(min(i, j), max(i, j))
                             for i, nbrs in knn_graph.items()
                             for j, _ in nbrs}), dtype=np.int32)
    np.savez_compressed(path, samples=samples, edges=edges, W=W)


def load_roadmap(path, W_expected=None):
    z = np.load(path)
    samples, edges, W = z["samples"], z["edges"], z["W"]

    if W_expected is not None and not np.allclose(W, W_expected):
        raise ValueError(
            f"roadmap built with W={W}, current W={W_expected}. "
            "Edge costs and the A* heuristic must use the same metric."
        )

    graph = defaultdict(list)
    for i, j in edges:
        d = float(np.linalg.norm(W * (samples[i] - samples[j])))
        graph[int(i)].append((int(j), d))
        graph[int(j)].append((int(i), d))

    return graph, samples, W

def weighted_dist(qa, qb, W):
    return np.linalg.norm(W * (qa - qb), axis=-1)

def final_error(model, q_goal, q_reached, site="arm_gripperframe"):
    """Report joint-space and end-effector error between a goal and a reached pose.

    Works for simulated and hardware poses alike (both in MuJoCo radians).
    """
    data = mujoco.MjData(model)
    sid = model.site(site).id

    def tip(q):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        return data.site_xpos[sid].copy()

    q_goal, q_reached = np.asarray(q_goal), np.asarray(q_reached)
    err = q_reached - q_goal
    names = [model.joint(j).name.removeprefix("arm_") for j in range(model.njnt)]

    print(f"{'joint':<14}{'goal':>9}{'reached':>9}{'error':>9}{'ticks':>7}")
    for n, g, r, e in zip(names, q_goal, q_reached, err):
        print(f"{n:<14}{g:+9.4f}{r:+9.4f}{e:+9.4f}{e * utils.TICKS_PER_RAD:+7.1f}")

    tip_err = tip(q_reached) - tip(q_goal)
    print(f"max |joint error| {np.abs(err).max():.4f} rad "
          f"({np.abs(err).max() * utils.TICKS_PER_RAD:.1f} ticks)")
    print(f"{site} position error {np.linalg.norm(tip_err) * 1e3:.2f} mm "
          f"(dx, dy, dz = {np.round(tip_err * 1e3, 2)} mm)")
    return err, tip_err


def correct_sim(model, data, q_goal, iters=3, settle=0.3, tol_ticks=2):
    cmd = q_goal.copy()
    for _ in range(iters):
        err = q_goal - data.qpos
        if np.all(np.abs(err) * utils.TICKS_PER_RAD < tol_ticks):
            break
        cmd += err
        data.ctrl[:] = cmd
        for _ in range(int(settle / model.opt.timestep)):
            mujoco.mj_step(model, data)


def main():
    model = build_model()
    plan_data = mujoco.MjData(model)
    sim_data  = mujoco.MjData(model)

    q_initial = np.array([1.91, 0.55, 0.2, 0.658, 1.1, 0])
    
    q_target = np.array([
      -0.95874,
      0.26384,
      -0.31753,
      0.72573,
      2.18592,
      -0.16414
    ])
    
    print("q_initial:", q_initial)
    print("q_target:", q_target)

    if does_collide(model, plan_data, q_target):
        raise RuntimeError("Target is unreachable")

    quintic = lambda u: u**3 * (10 - 15*u + 6*u**2)
    T = 1

    mujoco.mj_resetData(model, sim_data)
    sim_data.qpos[:] = q_initial
    mujoco.mj_forward(model, sim_data)

    if not path_collides(model, plan_data, q_initial, q_target):
        waypoints = [q_target]
        print("No collision!")

    else:
        W = np.array([1.0,  1.0,  1.0, 1.0, 1.0, 1.0]) 
        roadmap_path = Path("assets/unweighted_roadmap.npz")
    
        if roadmap_path.exists():
            knn_graph, sampled_configurations, W = load_roadmap(roadmap_path, W)
        else:
            knn_graph, sampled_configurations = build_knn_graph(
                model, plan_data, n_sampled_points=10_000, W=W, k=5
            )
            save_roadmap(roadmap_path, sampled_configurations, knn_graph, W)
    
        # search for starting and ending node
        potential_start_indexes = np.argsort(np.linalg.norm(W * (sampled_configurations - q_initial), axis=-1))
        for start_idx in potential_start_indexes:
            collision_free = not path_collides(model, plan_data, q_start=q_initial, q_goal=sampled_configurations[start_idx])
            if collision_free:
                q_start_idx = int(start_idx)
                break
        else:
            raise RuntimeError("q_initial cannot connect to the roadmap")
    
        potential_end_indexes = np.argsort(np.linalg.norm(W*(sampled_configurations - q_target), axis=-1))
        for end_idx in potential_end_indexes:
            collision_free = not path_collides(model, plan_data, q_start=sampled_configurations[end_idx], q_goal=q_target)
            if collision_free:
                q_end_idx = int(end_idx)
                break
        else:
            raise RuntimeError("q_target cannot connect to the roadmap")
        
        # calculate optimistic cost to go
        optimistic_ctgs = np.linalg.norm(W*(sampled_configurations - sampled_configurations[q_end_idx]), axis=-1)
    
        a_star = AStarAlgorithm(knn_graph, optimistic_ctgs, start_node = q_start_idx)
        success, path = a_star.search(q_end_idx)
    
        print(f"{len(sampled_configurations)} of 10000 samples collision-free")
        print(f"{sum(len(v) for v in knn_graph.values()) // 2} edges")
        print(f"{len(knn_graph)} of {len(sampled_configurations)} nodes have edges")
    
        print(q_start_idx, q_end_idx)
        print(success, path)

        # skip q_initial
        waypoints = [sampled_configurations[i] for i in path] + [q_target]

    with Recorder(model, camera="back", fps=30) as rec:
        for q_next in waypoints:
            move_to(model, sim_data, q_next, T, quintic, recorder=rec, profile=False)

        correct_sim(model, sim_data, q_next, iters=3, settle=0.3, tol_ticks=2)

        rec.save("assets/motion_prm.mp4", fps=30)

    print("Final position:", sim_data.qpos)
    final_error(model, q_target, sim_data.qpos.copy())



if __name__ == "__main__":
    main()