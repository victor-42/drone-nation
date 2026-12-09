"""Small open-tour TSP: nearest neighbour construction + 2-opt improvement."""
from __future__ import annotations

import numpy as np


def open_tour(cost: np.ndarray, start: int = 0, iters: int = 50) -> list[int]:
    """Order all nodes of a symmetric cost matrix starting at `start`, not returning.
    Returns the node order (start first)."""
    n = cost.shape[0]
    if n <= 2:
        return [start] + [i for i in range(n) if i != start]
    unvisited = set(range(n)) - {start}
    tour = [start]
    while unvisited:
        last = tour[-1]
        nxt = min(unvisited, key=lambda j: cost[last, j])
        tour.append(nxt)
        unvisited.remove(nxt)
    improved, it = True, 0
    while improved and it < iters:
        improved, it = False, it + 1
        for i in range(1, n - 1):
            for k in range(i + 1, n):
                a, b = tour[i - 1], tour[i]
                c = tour[k]
                d = tour[k + 1] if k + 1 < n else None
                old = cost[a, b] + (cost[c, d] if d is not None else 0.0)
                new = cost[a, c] + (cost[b, d] if d is not None else 0.0)
                if new < old - 1e-9:
                    tour[i:k + 1] = reversed(tour[i:k + 1])
                    improved = True
    return tour


def tour_cost(cost: np.ndarray, tour: list[int]) -> float:
    return float(sum(cost[a, b] for a, b in zip(tour[:-1], tour[1:])))
