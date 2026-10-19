"""A* search over the roadmap graph."""

from heapq import heappop, heappush
from typing import List
from collections import defaultdict


class AStarAlgorithm:
    """A* pathfinding algorithm on a weighted graph using heuristics."""

    def __init__(self, adjacency_list: defaultdict[List], optimistic_ctgs, start_node = None):
        self.graph = adjacency_list
        self.open = []
        self.closed = set()

        # Progress table depicted in the lecture
        self.past_costs = [float('inf')] * len(optimistic_ctgs)
        self.optimistic_ctgs = optimistic_ctgs
        self.total_costs = [float('inf')] * len(optimistic_ctgs)
        self.parent_nodes = [None] * len(optimistic_ctgs)

        # Track first node
        if start_node is not None:
            self.past_costs[start_node] = 0
            self.total_costs[start_node] = self.optimistic_ctgs[start_node]
            heappush(self.open, (self.total_costs[start_node], start_node))

    def _trace_path(self, node):
        """Reconstruct the optimal path from the start node to the target node."""

        history = [node]
        node = self.parent_nodes[node]

        while node is not None:
            history.append(node)
            node = self.parent_nodes[node]

        return history[::-1]

    def search(self, goal_node):
        """Search for the shortest path from the start node to the goal node."""

        while self.open:
            _, current_id = heappop(self.open)
            self.closed.add(current_id)

            if current_id == goal_node:
                return True, self._trace_path(current_id)

            for (nbr, edge_weight) in self.graph.get(current_id, []):
                if nbr not in self.closed:
                    tentative_past_cost = self.past_costs[current_id] + edge_weight

                    if tentative_past_cost < self.past_costs[nbr]:
                        self.past_costs[nbr] = tentative_past_cost
                        self.parent_nodes[nbr] = current_id
                        nbr_ctg = self.optimistic_ctgs[nbr]
                        heappush(self.open, (tentative_past_cost + nbr_ctg, nbr))

        return False, None
