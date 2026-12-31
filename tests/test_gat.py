import numpy as np
import pytest
import torch

from src.numpy_impl.graph import four_node_graph
from src.torch_impl.gat import GAT, GATLayer, neighbour_softmax
from tests.test_gcn import X_HAND, edges_of
from tests.test_graph import random_graph
from tests.test_graphsage import random_features


def dense_attention(edges, alpha, n):
    out = torch.zeros(n, n, alpha.shape[1], dtype=alpha.dtype)
    out[edges[1], edges[0]] = alpha.detach()
    return out


def test_layer_matches_hand():
    layer = GATLayer(2, 2).double()
    with torch.no_grad():
        layer.weight.copy_(torch.eye(2))
        layer.a_dst.copy_(torch.tensor([[-1.0, 0.0]]))
        layer.a_src.copy_(torch.tensor([[0.0, 1.0]]))
    Z, edges, alpha = layer(torch.from_numpy(X_HAND), edges_of(four_node_graph()),
                            return_attention=True)
    expected_alpha = [[0.2905, 0.3548, 0.3548, 0],
                      [0.1554, 0.4223, 0.4223, 0],
                      [0.2251, 0.2749, 0.2749, 0.2251],
                      [0, 0, 0.5498, 0.4502]]
    expected_Z = [[0.6452, 0.7095],
                  [0.5777, 0.8446],
                  [0.9502, 0.5498],
                  [1.4502, 0.5498]]
    np.testing.assert_allclose(dense_attention(edges, alpha, 4)[:, :, 0],
                               expected_alpha, atol=6e-5)
    np.testing.assert_allclose(Z.detach(), expected_Z, atol=6e-5)


@pytest.mark.parametrize("seed", range(3))
def test_attention_sums_to_one_and_ignores_non_neighbours(seed):
    A = random_graph(15, 0.2, seed)
    layer = GATLayer(5, 4, heads=3).double()
    _, edges, alpha = layer(random_features(15, 5, seed), edges_of(A), return_attention=True)
    att = dense_attention(edges, alpha, 15)
    torch.testing.assert_close(att.sum(dim=1), torch.ones(15, 3, dtype=torch.float64))
    allowed = torch.from_numpy(A + np.eye(15)) > 0
    assert (att[allowed] > 0).all()
    assert (att[~allowed] == 0).all()


def test_changing_a_non_neighbour_changes_nothing():
    A = random_graph(15, 0.2, seed=0)
    X = random_features(15, 5)
    j = next(j for j in range(1, 15) if A[0, j] == 0)
    X2 = X.clone()
    X2[j] += 10.0
    layer = GATLayer(5, 4, heads=2).double()
    before, after = layer(X, edges_of(A)), layer(X2, edges_of(A))
    torch.testing.assert_close(before[0], after[0], rtol=0, atol=0)
    assert not torch.allclose(before[j], after[j])


def test_layer_matches_a_plain_loop():
    A, H = random_graph(10, 0.3, seed=1), random_features(10, 5)
    layer = GATLayer(5, 3, heads=2).double()
    got = layer(H, edges_of(A)).view(10, 2, 3)
    for k in range(2):
        WH = H @ layer.weight[:, 3 * k:3 * (k + 1)]
        for i in range(10):
            nb = [j for j in range(10) if A[i, j] or i == j]
            a = torch.cat([layer.a_dst[k], layer.a_src[k]])
            e = torch.stack([torch.cat([WH[i], WH[j]]) @ a for j in nb])
            alpha = torch.softmax(torch.nn.functional.leaky_relu(e, 0.2), dim=0)
            torch.testing.assert_close(got[i, k], alpha @ WH[nb])


def test_softmax_handles_large_scores():
    scores = torch.tensor([[1000.0], [0.0], [-1000.0], [-1000.0]])
    out = neighbour_softmax(scores, torch.tensor([0, 0, 1, 1]), 3)
    torch.testing.assert_close(out, torch.tensor([[1.0], [0.0], [0.5], [0.5]]))


def test_zero_attention_vectors_give_a_plain_average():
    A, H = random_graph(10, 0.3, seed=0), random_features(10, 5)
    layer = GATLayer(5, 3).double()
    with torch.no_grad():
        layer.a_src.zero_()
        layer.a_dst.zero_()
    A_tilde = torch.from_numpy(A + np.eye(10))
    mean = A_tilde @ H / A_tilde.sum(dim=1, keepdim=True)
    torch.testing.assert_close(layer(H, edges_of(A)), mean @ layer.weight)


def test_messages_go_from_sender_to_receiver():
    layer = GATLayer(3, 2).double()
    X = random_features(2, 3)
    out = layer(X, torch.tensor([[1], [0]]))
    torch.testing.assert_close(out[1], X[1] @ layer.weight)
    assert not torch.allclose(out[0], X[0] @ layer.weight)


def test_output_shapes():
    edges, X = edges_of(random_graph(12, 0.3, seed=0)), torch.ones(12, 5)
    assert GATLayer(5, 4, heads=3)(X, edges).shape == (12, 12)
    assert GATLayer(5, 4, heads=3, concat=False)(X, edges).shape == (12, 4)
    assert GAT([5, 8, 8, 3], heads=4, output_heads=2)(X, edges).shape == (12, 3)


def test_relabelling_nodes():
    A, X = random_graph(12, 0.3, seed=1), random_features(12, 5)
    p = np.random.default_rng(0).permutation(12)
    model = GAT([5, 8, 3], heads=4, output_heads=2).double()
    out = model(X, edges_of(A))
    out_p = model(X[p], edges_of(A[np.ix_(p, p)]))
    torch.testing.assert_close(out_p, out[p])


@pytest.mark.parametrize("edges", [[[0, 1], [1, 0]], [[], []]])
def test_isolated_nodes_have_finite_output_and_gradients(edges):
    model = GAT([4, 8, 2], heads=2, dropout=0.5)
    out = model(torch.ones(3, 4), torch.tensor(edges, dtype=torch.long))
    out.sum().backward()
    assert torch.isfinite(out).all()
    assert all(torch.isfinite(q.grad).all() for q in model.parameters())


@pytest.mark.parametrize("concat", [True, False])
def test_autograd_matches_finite_differences(concat):
    edges, X = edges_of(random_graph(6, 0.5, seed=2)), random_features(6, 3)
    layer = GATLayer(3, 2, heads=2, concat=concat).double()
    names = [n for n, _ in layer.named_parameters()]

    def f(X, *params):
        return torch.func.functional_call(layer, dict(zip(names, params)), (X, edges))

    inputs = [t.detach().clone().requires_grad_() for t in (X, *layer.parameters())]
    assert torch.autograd.gradcheck(f, inputs)


def test_dropout_is_off_in_eval_mode():
    edges, X = edges_of(random_graph(12, 0.3, seed=0)), random_features(12, 5)
    model = GAT([5, 8, 3], heads=2, dropout=0.5).double()
    assert not torch.equal(model(X, edges), model(X, edges))
    model.eval()
    torch.testing.assert_close(model(X, edges), model(X, edges))


@pytest.mark.parametrize("concat", [True, False])
def test_layer_matches_pyg(concat):
    GATConv = pytest.importorskip("torch_geometric.nn").GATConv
    edges, X = edges_of(random_graph(12, 0.3, seed=4)), random_features(12, 5)
    ours = GATLayer(5, 3, heads=2, concat=concat).double()
    ref = GATConv(5, 3, heads=2, concat=concat).double()
    with torch.no_grad():
        ref.lin.weight.copy_(ours.weight.T)
        ref.att_src.copy_(ours.a_src.unsqueeze(0))
        ref.att_dst.copy_(ours.a_dst.unsqueeze(0))
        ours.bias.normal_()
        ref.bias.copy_(ours.bias)
    torch.testing.assert_close(ours(X, edges), ref(X, edges))
