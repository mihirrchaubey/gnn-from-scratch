import numpy as np
import pytest

from src.numpy_impl.graph import adjacency_matrix, four_node_graph, laplacian
from src.numpy_impl.normalization import (
    add_self_loops, gcn_normalize, normalized_laplacian, row_normalize,
    symmetric_normalize,
)
from tests.test_graph import random_graph

a, b = 1 / np.sqrt(12), 1 / np.sqrt(8)
A_HAT_HAND = np.array([[1 / 3, 1 / 3, a, 0],
                       [1 / 3, 1 / 3, a, 0],
                       [a, a, 1 / 4, b],
                       [0, 0, b, 1 / 2]])

ALL = [row_normalize, symmetric_normalize, gcn_normalize, normalized_laplacian]


def test_a_hat_matches_hand():
    np.testing.assert_allclose(gcn_normalize(four_node_graph()), A_HAT_HAND, atol=1e-15)


def test_a_hat_matches_matrix_formula():
    A_tilde = add_self_loops(random_graph(15, 0.3, seed=0))
    D_inv_sqrt = np.diag(A_tilde.sum(axis=1) ** -0.5)
    np.testing.assert_allclose(gcn_normalize(A_tilde - np.eye(15)),
                               D_inv_sqrt @ A_tilde @ D_inv_sqrt, atol=1e-14)


def test_row_normalized_rows_sum_to_one():
    P = row_normalize(four_node_graph())
    np.testing.assert_allclose(P.sum(axis=1), np.ones(4))
    np.testing.assert_allclose(P[2], [1 / 3, 1 / 3, 0, 1 / 3])


@pytest.mark.parametrize("seed", range(5))
def test_a_hat_eigenvalues_are_in_range(seed):
    eig = np.linalg.eigvalsh(gcn_normalize(random_graph(20, 0.2, seed)))
    assert eig.max() == pytest.approx(1.0)
    assert eig.min() > -1.0


@pytest.mark.parametrize("seed", range(5))
def test_normalized_laplacian_eigenvalues_are_in_range(seed):
    L_sym = normalized_laplacian(random_graph(20, 0.2, seed))
    np.testing.assert_allclose(L_sym, L_sym.T, atol=1e-15)
    eig = np.linalg.eigvalsh(L_sym)
    assert eig.min() > -1e-10
    assert eig.max() < 2 + 1e-10


def test_laplacian_eigenvalues_match_hand():
    np.testing.assert_allclose(np.linalg.eigvalsh(laplacian(four_node_graph())),
                               [0, 1, 3, 4], atol=1e-12)


def test_zero_eigenvalues_count_components():
    A = adjacency_matrix([(0, 1), (1, 2), (0, 2), (3, 4)], num_nodes=6)
    for L in (laplacian(A), normalized_laplacian(A)):
        assert np.sum(np.abs(np.linalg.eigvalsh(L)) < 1e-10) == 3


@pytest.mark.parametrize("fn", ALL)
def test_isolated_node_stays_finite(fn):
    A = adjacency_matrix([(0, 1)], num_nodes=3)
    with np.errstate(all="raise"):
        out = fn(A)
    assert np.isfinite(out).all()
    expected = 1.0 if fn is gcn_normalize else 0.0
    np.testing.assert_array_equal(out[2], [0, 0, expected])


@pytest.mark.parametrize("fn", ALL)
def test_graph_without_edges_stays_finite(fn):
    assert np.isfinite(fn(np.zeros((4, 4)))).all()


@pytest.mark.parametrize("fn", ALL)
def test_relabelling_nodes(fn):
    A = random_graph(12, 0.3, seed=1)
    p = np.random.default_rng(2).permutation(12)
    np.testing.assert_allclose(fn(A[np.ix_(p, p)]), fn(A)[np.ix_(p, p)], atol=1e-14)
