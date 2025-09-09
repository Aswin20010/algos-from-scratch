from collections import deque
from typing import Dict, List, Set

def bfs(graph: Dict[int, List[int]], start: int) -> List[int]:
    """
    Breadth-First Search (BFS) traversal of a graph.

    Args:
        graph (dict): adjacency list representation {node: [neighbors]}
        start (int): starting node

    Returns:
        list: order of visited nodes
    """
    visited: Set[int] = set()
    queue = deque([start])
    order = []

    while queue:
        node = queue.popleft()
        if node not in visited:
            visited.add(node)
            order.append(node)
            queue.extend(graph.get(node, []))

    return order


def dfs(graph: Dict[int, List[int]], start: int) -> List[int]:
    """
    Depth-First Search (DFS) traversal of a graph (iterative).

    Args:
        graph (dict): adjacency list {node: [neighbors]}
        start (int): starting node

    Returns:
        list: order of visited nodes
    """
    visited: Set[int] = set()
    stack = [start]
    order = []

    while stack:
        node = stack.pop()
        if node not in visited:
            visited.add(node)
            order.append(node)
            # reverse neighbors for deterministic order
            stack.extend(reversed(graph.get(node, [])))

    return order

import heapq

def dijkstra(graph: Dict[int, List[tuple]], start: int) -> Dict[int, float]:
    """
    Dijkstra's algorithm for shortest paths from a start node.

    Args:
        graph (dict): adjacency list {node: [(neighbor, weight), ...]}
        start (int): source node

    Returns:
        dict: shortest distances {node: distance}
    """
    distances = {node: float('inf') for node in graph}
    distances[start] = 0
    pq = [(0, start)]  # (distance, node)

    while pq:
        current_dist, node = heapq.heappop(pq)
        if current_dist > distances[node]:
            continue

        for neighbor, weight in graph.get(node, []):
            distance = current_dist + weight
            if distance < distances[neighbor]:
                distances[neighbor] = distance
                heapq.heappush(pq, (distance, neighbor))

    return distances
