import numpy as np


def adjacency_matrix(edges, num_nodes, directed=False):
    A = np.zeros((num_nodes, num_nodes), dtype=np.float64)
    for i, j in edges:
        if not (0 <= i < num_nodes and 0 <= j < num_nodes):
            raise ValueError(f"edge ({i}, {j}) is outside 0..{num_nodes - 1}")
        if i == j:
            raise ValueError(f"self-loop on node {i}: A must not contain self-loops")
        A[i, j] = 1.0
        if not directed:
            A[j, i] = 1.0
    return A


def degrees(A):
    return A.sum(axis=1)


def degree_matrix(A):
    return np.diag(degrees(A))


def laplacian(A):
    return degree_matrix(A) - A


def four_node_graph():
    return adjacency_matrix([(0, 1), (0, 2), (1, 2), (2, 3)], num_nodes=4)
