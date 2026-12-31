import numpy as np
import pytest
import torch

from src.numpy_impl.backprop import loss_and_gradients
from src.numpy_impl.gcn import GCN, gcn_layer, relu, softmax
from src.numpy_impl.graph import adjacency_matrix, four_node_graph
from src.numpy_impl.normalization import gcn_normalize
from src.torch_impl import gcn as torch_gcn
from tests.test_graph import random_graph

X_HAND = np.array([[1, 0], [0, 1], [1, 1], [2, 0]], dtype=float)
W_HAND = np.array([[1, -1], [0, 1]], dtype=float)


def test_one_layer_matches_hand():
    Z = gcn_layer(gcn_normalize(four_node_graph()), X_HAND, W_HAND, np.zeros(2))
    expected = [[0.6220, 0.0000],
                [0.6220, 0.0000],
                [1.2458, -0.7071],
                [1.3536, -1.0000]]
    np.testing.assert_allclose(Z, expected, atol=5e-5)


def test_output_shape():
    A_hat = gcn_normalize(random_graph(10, 0.3, seed=0))
    out, (inputs, pre) = GCN([5, 8, 6, 3]).forward(A_hat, np.ones((10, 5)))
    assert out.shape == (10, 3)
    assert [h.shape[1] for h in inputs] == [5, 8, 6]
    assert [z.shape[1] for z in pre] == [8, 6, 3]


def test_relabelling_nodes():
    rng = np.random.default_rng(0)
    A, X = random_graph(12, 0.3, seed=1), rng.normal(size=(12, 5))
    p = rng.permutation(12)
    model = GCN([5, 8, 3], seed=2)
    out, _ = model.forward(gcn_normalize(A), X)
    out_p, _ = model.forward(gcn_normalize(A[np.ix_(p, p)]), X[p])
    np.testing.assert_allclose(out_p, out[p], atol=1e-12)


def test_two_layers_see_two_steps():
    A_hat = gcn_normalize(adjacency_matrix([(0, 1), (1, 2), (2, 3)], 4))
    rng = np.random.default_rng(0)
    model = GCN([3, 16, 2], seed=0)
    X = rng.normal(size=(4, 3))
    X2 = X.copy()
    X2[3] += 1.0
    before, after = model.forward(A_hat, X)[0], model.forward(A_hat, X2)[0]
    np.testing.assert_array_equal(before[0], after[0])
    assert not np.allclose(before[1], after[1])


def test_isolated_node_is_finite_and_ignores_the_rest():
    A_hat = gcn_normalize(adjacency_matrix([(0, 1)], num_nodes=3))
    X = np.random.default_rng(0).normal(size=(3, 4))
    model = GCN([4, 8, 2], seed=0)
    out, _ = model.forward(A_hat, X)
    assert np.isfinite(out).all()
    alone, _ = model.forward(np.eye(1), X[2:])
    np.testing.assert_allclose(out[2:], alone, atol=1e-14)


def test_softmax_handles_large_scores():
    P = softmax(np.array([[1000.0, 0.0], [-1000.0, -1000.0]]))
    np.testing.assert_allclose(P, [[1, 0], [0.5, 0.5]])


def test_relu():
    np.testing.assert_array_equal(relu(np.array([-1.0, 0.0, 2.0])), [0, 0, 2])


def edges_of(A):
    receivers, senders = np.nonzero(A)
    return torch.tensor(np.stack([senders, receivers]))


def torch_copy_of(model):
    sizes = [model.weights[0].shape[0]] + [W.shape[1] for W in model.weights]
    copy = torch_gcn.GCN(sizes).double()
    with torch.no_grad():
        for layer, W, b in zip(copy.layers, model.weights, model.biases):
            layer.weight.copy_(torch.from_numpy(W))
            layer.bias.copy_(torch.from_numpy(b))
    return copy


def test_torch_a_hat_matches_numpy():
    A = random_graph(15, 0.2, seed=0)
    A_hat = torch_gcn.gcn_normalize(edges_of(A), 15, dtype=torch.float64)
    np.testing.assert_allclose(A_hat.to_dense().numpy(), gcn_normalize(A), atol=1e-15)


def test_torch_a_hat_directed_edge_goes_to_the_receiver():
    A = adjacency_matrix([(0, 1)], num_nodes=2, directed=True)
    A_hat = torch_gcn.gcn_normalize(torch.tensor([[1], [0]]), 2, dtype=torch.float64)
    np.testing.assert_allclose(A_hat.to_dense().numpy(), gcn_normalize(A), atol=1e-15)


def test_torch_a_hat_ignores_repeated_edges_and_given_self_loops():
    clean = torch.tensor([[0, 1], [1, 0]])
    messy = torch.tensor([[0, 1, 0, 2], [1, 0, 1, 2]])
    torch.testing.assert_close(torch_gcn.gcn_normalize(messy, 3).to_dense(),
                               torch_gcn.gcn_normalize(clean, 3).to_dense())


def test_torch_a_hat_without_edges_is_the_identity():
    A_hat = torch_gcn.gcn_normalize(torch.empty(2, 0, dtype=torch.long), 3)
    torch.testing.assert_close(A_hat.to_dense(), torch.eye(3))


@pytest.mark.parametrize("sizes", [[5, 3], [5, 8, 3], [5, 8, 6, 3]])
@pytest.mark.parametrize("sparse", [True, False])
def test_torch_and_numpy_agree(sizes, sparse):
    rng = np.random.default_rng(0)
    A, X = random_graph(12, 0.3, seed=1), rng.normal(size=(12, 5))
    labels, mask = rng.integers(0, 3, size=12), np.arange(12) < 6
    np_model = GCN(sizes, seed=3)
    model = torch_copy_of(np_model)
    A_hat = torch_gcn.gcn_normalize(edges_of(A), 12, dtype=torch.float64)
    if not sparse:
        A_hat = A_hat.to_dense()

    out = model(A_hat, torch.from_numpy(X))
    np.testing.assert_allclose(out.detach().numpy(),
                               np_model.forward(gcn_normalize(A), X)[0], atol=1e-12)

    loss = torch.nn.functional.cross_entropy(out[mask], torch.from_numpy(labels[mask]))
    loss.backward()
    np_loss, dW, db = loss_and_gradients(np_model, gcn_normalize(A), X, labels, mask)
    assert loss.item() == pytest.approx(np_loss)
    for layer, gW, gb in zip(model.layers, dW, db):
        np.testing.assert_allclose(layer.weight.grad.numpy(), gW, atol=1e-12)
        np.testing.assert_allclose(layer.bias.grad.numpy(), gb, atol=1e-12)


def test_torch_relabelling_nodes():
    A = random_graph(12, 0.3, seed=1)
    X = torch.randn(12, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    p = np.random.default_rng(0).permutation(12)
    model = torch_gcn.GCN([5, 8, 3]).double()
    out = model(torch_gcn.gcn_normalize(edges_of(A), 12, torch.float64), X)
    A_p = edges_of(A[np.ix_(p, p)])
    out_p = model(torch_gcn.gcn_normalize(A_p, 12, torch.float64), X[p])
    torch.testing.assert_close(out_p, out[p])


def test_torch_isolated_node_has_finite_output_and_gradients():
    A_hat = torch_gcn.gcn_normalize(torch.tensor([[0, 1], [1, 0]]), 3)
    model = torch_gcn.GCN([4, 8, 2])
    out = model(A_hat, torch.ones(3, 4))
    out.sum().backward()
    assert torch.isfinite(out).all()
    assert all(torch.isfinite(q.grad).all() for q in model.parameters())


def test_dropout_is_off_in_eval_mode():
    A_hat = torch_gcn.gcn_normalize(edges_of(four_node_graph()), 4)
    model = torch_gcn.GCN([2, 16, 2], dropout=0.5)
    X = torch.tensor(X_HAND, dtype=torch.float32)
    assert not torch.equal(model(A_hat, X), model(A_hat, X))
    model.eval()
    torch.testing.assert_close(model(A_hat, X), model(A_hat, X))


def test_torch_layer_matches_pyg():
    GCNConv = pytest.importorskip("torch_geometric.nn").GCNConv
    edge_index = edges_of(random_graph(12, 0.3, seed=4))
    X = torch.randn(12, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    ours, ref = torch_gcn.GCNLayer(5, 3).double(), GCNConv(5, 3).double()
    with torch.no_grad():
        ref.lin.weight.copy_(ours.weight.T)
        ref.bias.copy_(ours.bias)
    A_hat = torch_gcn.gcn_normalize(edge_index, 12, torch.float64)
    torch.testing.assert_close(ours(A_hat, X), ref(X, edge_index))
