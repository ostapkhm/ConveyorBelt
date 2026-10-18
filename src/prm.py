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

np.set_printoptions(precision=3, suppress=True, linewidth=100)


class PRM:
    """Probabilistic roadmap planner over a MuJoCo model's joint space."""

    def __init__(self, model, data, W=None, k=5,
                 n_sampled_points=10_000, n_interpolation_steps=1_000, seed=42):
        self.model = model
        self.data = data
        self.W = np.ones(model.njnt) if W is None else np.asarray(W, dtype=float)
        self.k = k
        self.n_sampled_points = n_sampled_points
        self.n_interpolation_steps = n_interpolation_steps
        self.seed = seed

        self.knn_graph = None
        self.sampled_configurations = None

        # the only contact a start pose may have (convex-hull overlap, not real)
        self.start_pair = tuple(sorted((model.body("arm_shoulder").id,
                                        model.body("arm_lower_arm").id)))

    def weighted_dist(self, qa, qb):
        return np.linalg.norm(self.W * (qa - qb), axis=-1)

    def does_collide(self, q):
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_collision(self.model, self.data)
        return self.data.ncon != 0

    def _contact_pairs(self):
        """Body pairs currently in contact, as a set of sorted (body1, body2)."""
        bodies = self.model.geom_bodyid
        return {tuple(sorted((int(bodies[c.geom1]), int(bodies[c.geom2]))))
                for c in self.data.contact[:self.data.ncon]}

    def path_collides(self, q_start, q_goal, n_steps=None, skip_start=False):
        """Local planner that checks for collision.

        skip_start: ignore the shoulder <-> lower_arm contact; any other
        contact along the way (e.g. with the belt) is still a collision.
        """
        n_steps = self.n_interpolation_steps if n_steps is None else n_steps
        delta = q_goal - q_start
        allowed = {self.start_pair} if skip_start else set()
        for u in np.linspace(0, 1, n_steps):
            self.data.qpos[:] = q_start + u * delta
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_collision(self.model, self.data)
            if self._contact_pairs() - allowed:
                return True
        return False

    def sample_configurations(self):
        low = self.model.jnt_range[:, 0].copy()
        high = self.model.jnt_range[:, 1].copy()
        rng = np.random.default_rng(self.seed)
        sampled_configurations = rng.uniform(
            low, high, size=(self.n_sampled_points, self.model.njnt))

        in_collision_mask = np.zeros(self.n_sampled_points).astype(bool)

        for i in range(self.n_sampled_points):
            in_collision_mask[i] = self.does_collide(sampled_configurations[i])

        return sampled_configurations[~in_collision_mask]

    def build_knn_graph(self):
        sampled_configurations = self.sample_configurations()
        pairwise_distances = squareform(pdist(sampled_configurations * self.W))

        sorted_indexes = np.argsort(pairwise_distances, axis=1)
        k_sorted_indexes = sorted_indexes[:, 1:self.k + 1]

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
                if not self.path_collides(sampled_configurations[i],
                                          sampled_configurations[j]):
                    d = float(pairwise_distances[i, j])
                    knn_graph[i].append((j, d))
                    knn_graph[j].append((i, d))

        self.knn_graph = knn_graph
        self.sampled_configurations = sampled_configurations
        return knn_graph, sampled_configurations

    def save_roadmap(self, path):
        edges = np.array(sorted({(min(i, j), max(i, j))
                                 for i, nbrs in self.knn_graph.items()
                                 for j, _ in nbrs}), dtype=np.int32)
        np.savez_compressed(path, samples=self.sampled_configurations,
                            edges=edges, W=self.W)

    def load_roadmap(self, path):
        z = np.load(path)
        samples, edges, W = z["samples"], z["edges"], z["W"]

        if not np.allclose(W, self.W):
            raise ValueError(
                f"roadmap built with W={W}, current W={self.W}. "
                "Edge costs and the A* heuristic must use the same metric."
            )

        graph = defaultdict(list)
        for i, j in edges:
            d = float(np.linalg.norm(W * (samples[i] - samples[j])))
            graph[int(i)].append((int(j), d))
            graph[int(j)].append((int(i), d))

        self.knn_graph = graph
        self.sampled_configurations = samples
        self.W = W
        return graph, samples

    def load_or_build(self, roadmap_path):
        roadmap_path = Path(roadmap_path)
        if roadmap_path.exists():
            self.load_roadmap(roadmap_path)
        else:
            self.build_knn_graph()
            roadmap_path.parent.mkdir(parents=True, exist_ok=True)
            self.save_roadmap(roadmap_path)
        return self.knn_graph, self.sampled_configurations

    def _connect(self, q, reverse=False, skip_start=False):
        order = np.argsort(self.weighted_dist(self.sampled_configurations, q))
        for idx in order:
            node = self.sampled_configurations[idx]
            pair = (node, q) if reverse else (q, node)
            if not self.path_collides(*pair, skip_start=skip_start):
                return int(idx)
        return None

    def _prune(self, waypoints, skip_start=False):
        """Greedy shortcutting: from each kept waypoint, jump to the furthest
        later waypoint reachable by a collision-free straight line."""
        pruned = [waypoints[0]]
        i = 0
        while i < len(waypoints) - 1:
            j = len(waypoints) - 1
            while j > i + 1 and self.path_collides(waypoints[i], waypoints[j],
                                                   skip_start=skip_start and i == 0):
                j -= 1
            pruned.append(waypoints[j])
            i = j
        return pruned

    
    def plan(self, q_initial, q_target, roadmap_path="assets/roadmap.npz", prune=True, verbose=False):
        """Returns the waypoints to traverse from q_initial to q_target."""
        self.does_collide(q_initial)
        start_pairs = self._contact_pairs()

        if start_pairs - {self.start_pair}:
            raise RuntimeError("Start is in collision")
        # only shoulder <-> lower_arm touching
        skip_start = bool(start_pairs)       

        if self.does_collide(q_target):
            raise RuntimeError("Target is unreachable")

        if not self.path_collides(q_initial, q_target, skip_start=skip_start):
            return [q_initial, q_target]

        self.load_or_build(roadmap_path)

        q_start_idx = self._connect(q_initial, skip_start=skip_start)
        if q_start_idx is None:
            raise RuntimeError("q_initial cannot connect to the roadmap")

        q_end_idx = self._connect(q_target, reverse=True)
        if q_end_idx is None:
            raise RuntimeError("q_target cannot connect to the roadmap")

        # calculate optimistic cost to go
        optimistic_ctgs = self.weighted_dist(
            self.sampled_configurations, self.sampled_configurations[q_end_idx])

        a_star = AStarAlgorithm(self.knn_graph, optimistic_ctgs,
                                start_node=q_start_idx)
        success, path = a_star.search(q_end_idx)

        if verbose:
            print(f"{len(self.sampled_configurations)} of "
                f"{self.n_sampled_points} samples collision-free")
            print(f"{sum(len(v) for v in self.knn_graph.values()) // 2} edges")
            print(f"{len(self.knn_graph)} of "
                f"{len(self.sampled_configurations)} nodes have edges")

            print(q_start_idx, q_end_idx)
            print(success, path)

        if not success:
            raise RuntimeError("q_initial and q_target are not connected "
                               "in the roadmap")

        waypoints = ([q_initial]
                     + [self.sampled_configurations[i] for i in path]
                     + [q_target])

        if prune:
            n_before = len(waypoints)
            waypoints = self._prune(waypoints, skip_start=skip_start)
            if verbose:
                print(f"pruned {n_before} -> {len(waypoints)} waypoints")

        return waypoints

def main():
    model = build_model()
    plan_data = mujoco.MjData(model)
    sim_data = mujoco.MjData(model)

    q_initial = np.array([0.5, 0.3, 0.0, 0.2, -0.1, 0.0])
    q_target = np.array([0.0, 0.3, 0.0, 0.2, -0.1, 0.0])

    print("q_initial:", q_initial)
    print("q_target:", q_target)

    quintic = lambda u: u**3 * (10 - 15*u + 6*u**2)
    T = 1

    mujoco.mj_resetData(model, sim_data)
    sim_data.qpos[:] = q_initial
    mujoco.mj_forward(model, sim_data)

    prm = PRM(model, plan_data, W=np.ones(6), k=5, n_sampled_points=10_000)
    waypoints = prm.plan(q_initial, q_target,
                         roadmap_path="assets/unweighted_roadmap.npz")

    with Recorder(model, camera="back", fps=30) as rec:
        for q_next in waypoints[1:]:
            move_to(model, sim_data, q_next, T, quintic, recorder=rec, profile=False)
        rec.save("assets/motion_prm.mp4", fps=30)

    print("Final position:", sim_data.qpos)


if __name__ == "__main__":
    main()
