from algos_from_scratch.graph import bfs, dfs, dijkstra

def test_bfs_and_dfs():
    graph = {
        0: [1, 2],
        1: [2],
        2: [0, 3],
        3: [3]
    }

    bfs_order = bfs(graph, 2)
    dfs_order = dfs(graph, 2)

    assert bfs_order == [2, 0, 3, 1] or bfs_order == [2, 0, 1, 3]  # order may vary
    assert set(dfs_order) == {0, 1, 2, 3}

def test_dijkstra():
    graph = {
        0: [(1, 4), (2, 1)],
        1: [(3, 1)],
        2: [(1, 2), (3, 5)],
        3: []
    }

    distances = dijkstra(graph, 0)
    assert distances[0] == 0
    assert distances[1] == 3   # 0 → 2 → 1
    assert distances[2] == 1   # 0 → 2
    assert distances[3] == 4   # 0 → 2 → 1 → 3
