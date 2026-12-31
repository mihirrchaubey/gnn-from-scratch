import numpy as np
import pytest

from src.numpy_impl.graph import (
    adjacency_matrix, degree_matrix, degrees, four_node_graph, laplacian,
)

A_HAND = np.array([[0, 1, 1, 0],
                   [1, 0, 1, 0],
                   [1, 1, 0, 1],
                   [0, 0, 1, 0]], dtype=float)
D_HAND = np.diag([2.0, 2.0, 3.0, 1.0])
L_HAND = np.array([[2, -1, -1, 0],
                   [-1, 2, -1, 0],
                   [-1, -1, 3, -1],
                   [0, 0, -1, 1]], dtype=float)


def random_graph(n, p, seed):
    rng = np.random.default_rng(seed)
    upper = np.triu(rng.random((n, n)) < p, k=1).astype(float)
    return upper + upper.T


def test_adjacency_matches_hand():
    np.testing.assert_array_equal(four_node_graph(), A_HAND)


def test_degree_matches_hand():
    np.testing.assert_array_equal(degree_matrix(A_HAND), D_HAND)


def test_laplacian_matches_hand():
    np.testing.assert_array_equal(laplacian(A_HAND), L_HAND)


def test_degree_sum_is_twice_the_edges():
    assert degrees(A_HAND).sum() == 2 * 4


@pytest.mark.parametrize("seed", range(5))
def test_laplacian_symmetric_and_psd(seed):
    L = laplacian(random_graph(20, 0.2, seed))
    np.testing.assert_array_equal(L, L.T)
    assert np.linalg.eigvalsh(L).min() > -1e-10


def test_laplacian_quadratic_form_is_sum_over_edges():
    x = np.array([1.0, 2.0, 4.0, 7.0])
    by_edges = (1 - 2) ** 2 + (1 - 4) ** 2 + (2 - 4) ** 2 + (4 - 7) ** 2
    assert x @ L_HAND @ x == pytest.approx(by_edges)


def test_two_step_walks():
    A2 = A_HAND @ A_HAND
    assert A2[0, 3] == 1
    np.testing.assert_array_equal(np.diag(A2), degrees(A_HAND))


def test_directed_edge_is_one_way():
    A = adjacency_matrix([(0, 1)], num_nodes=2, directed=True)
    np.testing.assert_array_equal(A, [[0, 1], [0, 0]])


def test_repeated_edge_counts_once():
    A = adjacency_matrix([(0, 1), (1, 0), (0, 1)], num_nodes=2)
    np.testing.assert_array_equal(A, [[0, 1], [1, 0]])


def test_isolated_node_gives_zero_row():
    A = adjacency_matrix([(0, 1)], num_nodes=3)
    assert degrees(A)[2] == 0
    np.testing.assert_array_equal(laplacian(A)[2], np.zeros(3))


@pytest.mark.parametrize("edge", [(0, 0), (0, 4), (-1, 2)])
def test_bad_edges_are_rejected(edge):
    with pytest.raises(ValueError):
        adjacency_matrix([edge], num_nodes=4)
