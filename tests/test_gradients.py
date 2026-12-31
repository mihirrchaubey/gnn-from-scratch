import numpy as np
import pytest

from src.numpy_impl.backprop import cross_entropy, loss_and_gradients, train
from src.numpy_impl.gcn import GCN
from src.numpy_impl.graph import adjacency_matrix, four_node_graph
from src.numpy_impl.normalization import gcn_normalize, row_normalize, add_self_loops
from tests.test_graph import random_graph


def numerical_gradient(f, param, eps=1e-6):
    grad = np.zeros_like(param)
    for idx in np.ndindex(param.shape):
        old = param[idx]
        param[idx] = old + eps
        up = f()
        param[idx] = old - eps
        down = f()
        param[idx] = old
        grad[idx] = (up - down) / (2 * eps)
    return grad


def relative_error(a, b):
    return np.linalg.norm(a - b) / max(np.linalg.norm(a) + np.linalg.norm(b), 1e-12)


def make_problem(n=10, features=5, classes=3, seed=0):
    rng = np.random.default_rng(seed)
    A = random_graph(n, 0.3, seed)
    X = rng.normal(size=(n, features))
    labels = rng.integers(0, classes, size=n)
    mask = np.zeros(n, dtype=bool)
    mask[: n // 2] = True
    return A, X, labels, mask


def check_gradients(model, A_hat, X, labels, mask):
    assert X.dtype == np.float64
    _, dW, db = loss_and_gradients(model, A_hat, X, labels, mask)

    def loss():
        return cross_entropy(model.forward(A_hat, X)[0], labels, mask)

    for l in range(len(dW)):
        assert np.linalg.norm(dW[l]) > 0
        assert relative_error(dW[l], numerical_gradient(loss, model.weights[l])) < 1e-6
        assert relative_error(db[l], numerical_gradient(loss, model.biases[l])) < 1e-6


@pytest.mark.parametrize("sizes", [[5, 3], [5, 8, 3], [5, 8, 6, 3]])
@pytest.mark.parametrize("seed", range(3))
def test_gradients_match_finite_differences(sizes, seed):
    A, X, labels, mask = make_problem(seed=seed)
    check_gradients(GCN(sizes, seed=seed), gcn_normalize(A), X, labels, mask)


def test_gradients_when_the_matrix_is_not_symmetric():
    A, X, labels, mask = make_problem(seed=1)
    S = row_normalize(add_self_loops(A))
    assert not np.allclose(S, S.T)
    check_gradients(GCN([5, 8, 3], seed=1), S, X, labels, mask)


def test_gradients_with_an_isolated_node():
    A = adjacency_matrix([(0, 1), (1, 2)], num_nodes=4)
    X = np.random.default_rng(0).normal(size=(4, 5))
    check_gradients(GCN([5, 8, 2], seed=0), gcn_normalize(A), X,
                    np.array([0, 1, 0, 1]), np.array([True, False, True, True]))


def test_labels_outside_the_mask_do_not_matter():
    A, X, labels, mask = make_problem()
    model, A_hat = GCN([5, 8, 3]), gcn_normalize(A)
    changed = labels.copy()
    changed[~mask] = (changed[~mask] + 1) % 3
    one = loss_and_gradients(model, A_hat, X, labels, mask)
    two = loss_and_gradients(model, A_hat, X, changed, mask)
    assert one[0] == two[0]
    for g1, g2 in zip(one[1], two[1]):
        np.testing.assert_array_equal(g1, g2)


def test_loss_of_equal_scores_is_log_of_classes():
    loss = cross_entropy(np.zeros((4, 3)), np.array([0, 1, 2, 0]), np.ones(4, dtype=bool))
    assert loss == pytest.approx(np.log(3))


def test_loss_stays_finite_for_large_scores():
    loss = cross_entropy(np.array([[1000.0, 0.0]]), np.array([1]), np.array([True]))
    assert loss == pytest.approx(1000.0)


def test_empty_mask_is_rejected():
    A, X, labels, mask = make_problem()
    with pytest.raises(ValueError):
        loss_and_gradients(GCN([5, 3]), gcn_normalize(A), X, labels, np.zeros_like(mask))


def test_training_fits_the_four_node_graph():
    model = GCN([4, 8, 2], seed=0)
    labels, mask = np.array([0, 0, 1, 1]), np.ones(4, dtype=bool)
    A_hat = gcn_normalize(four_node_graph())
    losses = train(model, A_hat, np.eye(4), labels, mask, lr=0.5, steps=500)
    assert losses[-1] < 0.1 * losses[0]
    np.testing.assert_array_equal(model.predict(A_hat, np.eye(4)), labels)
