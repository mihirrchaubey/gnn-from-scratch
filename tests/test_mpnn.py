import numpy as np
import pytest
import torch

from src.numpy_impl.graph import four_node_graph
from src.torch_impl.gat import GATLayer, add_self_loops
from src.torch_impl.gcn import GCNLayer, gcn_normalize
from src.torch_impl.graphsage import SAGELayer
from src.torch_impl.mpnn import AGGREGATE, MPNN, MPNNLayer, propagate
from tests.test_gcn import X_HAND, edges_of
from tests.test_graph import random_graph
from tests.test_graphsage import random_features


def test_layer_matches_hand():
    I = torch.eye(2, dtype=torch.float64)
    layer = MPNNLayer(2, 2).double()
    with torch.no_grad():
        layer.message_net.weight.copy_(torch.cat([-I, I], dim=1))
        layer.update_net.weight.copy_(torch.cat([I, 2 * I], dim=1))
        layer.message_net.bias.zero_()
        layer.update_net.bias.zero_()
    Z = layer(torch.from_numpy(X_HAND), edges_of(four_node_graph()))
    np.testing.assert_allclose(Z.detach(), [[1, 4], [4, 1], [3, 1], [2, 2]])


@pytest.mark.parametrize("aggregator", list(AGGREGATE))
def test_layer_matches_a_plain_loop(aggregator):
    A = random_graph(10, 0.3, seed=1)
    A[9, :] = A[:, 9] = 0
    edges, H = edges_of(A), random_features(10, 4)
    E = random_features(edges.shape[1], 2, seed=1)
    layer = MPNNLayer(4, 3, message_features=5, edge_features=2, aggregator=aggregator).double()
    got = layer(H, edges, E)
    for i in range(10):
        messages = [torch.relu(layer.message_net(torch.cat([H[i], H[s], E[k]])))
                    for k, (s, r) in enumerate(edges.T.tolist()) if r == i]
        if not messages:
            m = torch.zeros(5, dtype=torch.float64)
        elif aggregator == "sum":
            m = torch.stack(messages).sum(0)
        elif aggregator == "mean":
            m = torch.stack(messages).mean(0)
        else:
            m = torch.stack(messages).max(0).values
        torch.testing.assert_close(got[i], layer.update_net(torch.cat([H[i], m])))


def test_gcn_is_a_special_case():
    edges, H = edges_of(random_graph(12, 0.3, seed=0)), random_features(12, 5)
    layer = GCNLayer(5, 3).double()
    A_hat = gcn_normalize(edges, 12, torch.float64)
    receivers, senders = A_hat.indices()
    out = propagate(H, torch.stack([senders, receivers]),
                    message=lambda h_i, h_j, e: e * (h_j @ layer.weight),
                    update=lambda h, m: m + layer.bias,
                    edge_attr=A_hat.values().unsqueeze(1))
    torch.testing.assert_close(out, layer(A_hat, H))


@pytest.mark.parametrize("aggregator", ["mean", "sum"])
def test_graphsage_is_a_special_case(aggregator):
    edges, H = edges_of(random_graph(12, 0.3, seed=0)), random_features(12, 5)
    layer = SAGELayer(5, 3, aggregator).double()
    out = propagate(H, edges,
                    message=lambda h_i, h_j, e: h_j,
                    update=lambda h, m: h @ layer.W_self + m @ layer.W_neigh + layer.bias,
                    aggregator=aggregator)
    torch.testing.assert_close(out, layer(H, edges))


def test_gat_is_a_special_case():
    edges, H = edges_of(random_graph(12, 0.3, seed=0)), random_features(12, 5)
    layer = GATLayer(5, 3).double()

    def message(h_i, h_j, e):
        Wh_i, Wh_j = h_i @ layer.weight, h_j @ layer.weight
        score = Wh_i @ layer.a_dst.T + Wh_j @ layer.a_src.T
        weight = torch.exp(torch.nn.functional.leaky_relu(score, layer.slope))
        return torch.cat([weight * Wh_j, weight], dim=1)

    out = propagate(H, add_self_loops(edges, 12), message,
                    update=lambda h, m: m[:, :-1] / m[:, -1:] + layer.bias)
    torch.testing.assert_close(out, layer(H, edges))


@pytest.mark.parametrize("aggregator", list(AGGREGATE))
def test_relabelling_nodes(aggregator):
    edges, X = edges_of(random_graph(12, 0.3, seed=1)), random_features(12, 5)
    E = random_features(edges.shape[1], 2, seed=1)
    p = torch.randperm(12, generator=torch.Generator().manual_seed(0))
    new_label = torch.argsort(p)
    model = MPNN([5, 8, 3], edge_features=2, aggregator=aggregator).double()
    out = model(X, edges, E)
    out_p = model(X[p], new_label[edges], E)
    torch.testing.assert_close(out_p, out[p])


@pytest.mark.parametrize("aggregator", list(AGGREGATE))
def test_edge_order_does_not_matter(aggregator):
    edges, X = edges_of(random_graph(12, 0.3, seed=1)), random_features(12, 5)
    E = random_features(edges.shape[1], 2, seed=1)
    q = torch.randperm(edges.shape[1], generator=torch.Generator().manual_seed(0))
    model = MPNN([5, 8, 3], edge_features=2, aggregator=aggregator).double()
    torch.testing.assert_close(model(X, edges[:, q], E[q]), model(X, edges, E))


def test_edge_features_change_only_the_receiver():
    X, edges = random_features(3, 4), torch.tensor([[0, 1], [1, 2]])
    torch.manual_seed(0)
    layer = MPNNLayer(4, 3, message_features=16, edge_features=1).double()
    E = torch.zeros(2, 1, dtype=torch.float64)
    E2 = torch.tensor([[0.0], [5.0]], dtype=torch.float64)
    before, after = layer(X, edges, E), layer(X, edges, E2)
    torch.testing.assert_close(before[:2], after[:2], rtol=0, atol=0)
    assert not torch.allclose(before[2], after[2])


@pytest.mark.parametrize("aggregator", list(AGGREGATE))
@pytest.mark.parametrize("edges", [[[0, 1], [1, 0]], [[], []]])
def test_isolated_nodes_have_finite_output_and_gradients(aggregator, edges):
    model = MPNN([4, 8, 2], aggregator=aggregator)
    out = model(torch.ones(3, 4), torch.tensor(edges, dtype=torch.long))
    out.sum().backward()
    assert torch.isfinite(out).all()
    assert all(torch.isfinite(q.grad).all() for q in model.parameters())


@pytest.mark.parametrize("aggregator", list(AGGREGATE))
def test_autograd_matches_finite_differences(aggregator):
    torch.manual_seed(0)
    edges, X = edges_of(random_graph(6, 0.5, seed=2)), random_features(6, 3)
    E = random_features(edges.shape[1], 2, seed=1)
    layer = MPNNLayer(3, 2, message_features=4, edge_features=2, aggregator=aggregator).double()
    names = [n for n, _ in layer.named_parameters()]

    def f(X, E, *params):
        return torch.func.functional_call(layer, dict(zip(names, params)), (X, edges, E))

    inputs = [t.detach().clone().requires_grad_() for t in (X, E, *layer.parameters())]
    assert torch.autograd.gradcheck(f, inputs)


def test_bad_settings_are_rejected():
    edges, X = torch.tensor([[0, 1], [1, 0]]), torch.ones(2, 3)
    with pytest.raises(ValueError):
        MPNNLayer(3, 2, aggregator="median")
    with pytest.raises(ValueError):
        MPNNLayer(3, 2, edge_features=1)(X, edges)
    with pytest.raises(ValueError):
        MPNNLayer(3, 2)(X, edges, torch.ones(2, 1))
