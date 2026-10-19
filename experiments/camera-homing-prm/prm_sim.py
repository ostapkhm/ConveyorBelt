"""Roadmap planning videos in simulation: with pruning, or without it (--detour).

Run: uv run python experiments/camera-homing-prm/prm_sim.py [--detour]
"""

import argparse
import os
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco

from conveyor.paths import ASSETS
from conveyor.planning.a_star import AStarAlgorithm
from conveyor.planning.prm import PRM
from conveyor.scene import build_model
from conveyor.sim import Recorder, final_error, move_to
from conveyor.time_scaling import quintic

np.set_printoptions(precision=3, suppress=True, linewidth=100)

ROADMAP_PATH = ASSETS / "unweighted_roadmap.npz"


def plan_through_roadmap(prm, q_initial, q_target, prune):
    """Search the roadmap even when the straight line is free (no direct shortcut).

    Pruning starts at the first roadmap vertex, so the start pose is always
    followed by a roadmap configuration.
    """
    prm.load_or_build(ROADMAP_PATH)

    q_start_idx = prm._connect(q_initial)
    q_end_idx = prm._connect(q_target, reverse=True)
    if q_start_idx is None or q_end_idx is None:
        raise RuntimeError("start or target cannot connect to the roadmap")

    optimistic_ctgs = prm.weighted_dist(
        prm.sampled_configurations, prm.sampled_configurations[q_end_idx])
    a_star = AStarAlgorithm(prm.knn_graph, optimistic_ctgs, start_node=q_start_idx)
    success, path = a_star.search(q_end_idx)
    if not success:
        raise RuntimeError("q_initial and q_target are not connected in the roadmap")

    waypoints = [prm.sampled_configurations[i] for i in path] + [q_target]
    if prune:
        waypoints = prm._prune(waypoints)
    return [q_initial] + waypoints


def main(detour=False, out_dir=ASSETS):
    model = build_model()
    plan_data = mujoco.MjData(model)
    sim_data = mujoco.MjData(model)

    q_initial = np.array([0.8, 0.3, 0.0, 0.2, -0.1, 0.0])
    q_target = np.array([0.0, 0.3, 0.0, 0.2, -0.1, 0.0])

    print("q_initial:", q_initial)
    print("q_target:", q_target)

    T = 1

    mujoco.mj_resetData(model, sim_data)
    sim_data.qpos[:] = q_initial
    mujoco.mj_forward(model, sim_data)

    prm = PRM(model, plan_data, W=np.ones(6), k=5, n_sampled_points=10_000)
    waypoints = plan_through_roadmap(prm, q_initial, q_target, prune=not detour)
    print(f"{len(waypoints) - 2} intermediate configurations")

    name = "motion_prm_redundant.mp4" if detour else "motion_prm_pruned.mp4"
    with Recorder(model, camera="back", fps=30) as rec:
        for q_next in waypoints[1:]:
            move_to(model, sim_data, q_next, T, quintic, recorder=rec, profile=False)
        rec.save(out_dir / name, fps=30)

    print("Final position:", sim_data.qpos)
    final_error(model, q_target, sim_data.qpos.copy())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--detour", action="store_true",
                        help="skip pruning (the roadmap detour figure)")
    main(detour=parser.parse_args().detour)
