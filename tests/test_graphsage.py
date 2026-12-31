import numpy as np
import pytest
import torch

from src.numpy_impl.graph import four_node_graph
from src.torch_impl.gcn import clean_edges
from src.torch_impl.graphsage import (
    AGGREGATORS, GraphSAGE, SAGELayer, aggregate_max, aggregate_mean, sample_neighbors,
)
from tests.test_gcn import W_HAND, X_HAND, edges_of
from tests.test_graph import random_graph


def random_features(n, f, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, f, dtype=torch.float64, generator=g)


def test_mean_layer_matches_hand():
    X, edges = torch.from_numpy(X_HAND), edges_of(four_node_graph())
    layer = SAGELayer(2, 2).double()
    with torch.no_grad():
        layer.W_self.copy_(torch.eye(2))
        layer.W_neigh.copy_(torch.from_numpy(W_HAND))
    mean = [[0.5, 1], [1, 0.5], [1, 1 / 3], [1, 1]]
    np.testing.assert_allclose(aggregate_mean(X[edges[0]], edges[1], 4), mean)
    out = [[1.5, 0.5], [1, 0.5], [2, 1 / 3], [3, 0]]
    np.testing.assert_allclose(layer(X, edges).detach(), out, atol=1e-15)


@pytest.mark.parametrize("aggregator", AGGREGATORS)
def test_aggregation_matches_a_plain_loop(aggregator):
    A = random_graph(12, 0.3, seed=0)
    A[11, :] = A[:, 11] = 0
    H = random_features(12, 5)
    layer = SAGELayer(5, 3, aggregator).double()
    got = layer.aggregate(H, edges_of(A))
    for i in range(12):
        nb = H[np.flatnonzero(A[i])]
        if len(nb) == 0:
            want = torch.zeros(5, dtype=torch.float64)
        elif aggregator == "mean":
            want = nb.mean(0)
        elif aggregator == "sum":
            want = nb.sum(0)
        else:
            want = torch.relu(layer.pool(nb)).max(0).values
        torch.testing.assert_close(got[i], want)


def test_max_keeps_negative_values():
    out = aggregate_max(torch.tensor([[-3.0], [-2.0]]), torch.tensor([0, 0]), 2)
    torch.testing.assert_close(out, torch.tensor([[-2.0], [0.0]]))


def test_messages_go_from_sender_to_receiver():
    H = torch.tensor([[1.0], [10.0]])
    edges = torch.tensor([[1], [0]])
    torch.testing.assert_close(aggregate_mean(H[edges[0]], edges[1], 2),
                               torch.tensor([[10.0], [0.0]]))


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("aggregator", AGGREGATORS)
def test_relabelling_nodes(aggregator, normalize):
    A, X = random_graph(12, 0.3, seed=1), random_features(12, 5)
    p = np.random.default_rng(0).permutation(12)
    model = GraphSAGE([5, 8, 3], aggregator, normalize=normalize).double()
    out = model(X, edges_of(A))
    out_p = model(X[p], edges_of(A[np.ix_(p, p)]))
    torch.testing.assert_close(out_p, out[p])


@pytest.mark.parametrize("aggregator", AGGREGATORS)
@pytest.mark.parametrize("edges", [[[0, 1], [1, 0]], [[], []]])
def test_isolated_nodes_have_finite_output_and_gradients(aggregator, edges):
    model = GraphSAGE([4, 8, 2], aggregator, normalize=True, fanout=2)
    out = model(torch.ones(3, 4), torch.tensor(edges, dtype=torch.long))
    out.sum().backward()
    assert torch.isfinite(out).all()
    assert all(torch.isfinite(q.grad).all() for q in model.parameters())


@pytest.mark.parametrize("aggregator", AGGREGATORS)
def test_autograd_matches_finite_differences(aggregator):
    edges, X = edges_of(random_graph(6, 0.5, seed=2)), random_features(6, 3)
    layer = SAGELayer(3, 2, aggregator).double()
    names = [n for n, _ in layer.named_parameters()]

    def f(X, *params):
        return torch.func.functional_call(layer, dict(zip(names, params)), (X, edges))

    inputs = [t.detach().clone().requires_grad_() for t in (X, *layer.parameters())]
    assert torch.autograd.gradcheck(f, inputs)


@pytest.mark.parametrize("k", [1, 3, 100])
def test_sampling_keeps_at_most_k_real_edges(k):
    A = random_graph(20, 0.4, seed=0)
    edges = edges_of(A)
    sampled = sample_neighbors(edges, 20, k, torch.Generator().manual_seed(0))
    pairs = set(map(tuple, sampled.T.tolist()))
    assert len(pairs) == sampled.shape[1]
    assert pairs <= set(map(tuple, edges.T.tolist()))
    got = torch.bincount(sampled[1], minlength=20).numpy()
    np.testing.assert_array_equal(got, np.minimum(A.sum(axis=1), k))


def test_sampling_is_uniform():
    edges = torch.tensor([[1, 2, 3, 4, 5], [0, 0, 0, 0, 0]])
    g, trials = torch.Generator().manual_seed(0), 5000
    count = torch.zeros(6)
    for _ in range(trials):
        count[sample_neighbors(edges, 6, 2, g)[0]] += 1
    tol = 5 * (0.4 * 0.6 / trials) ** 0.5
    np.testing.assert_allclose(count[1:] / trials, 0.4, atol=tol)


def test_sampling_is_used_only_in_training():
    edges, X = edges_of(random_graph(20, 0.5, seed=0)), random_features(20, 4)
    sampled = GraphSAGE([4, 8, 2], fanout=2).double()
    full = GraphSAGE([4, 8, 2]).double()
    full.load_state_dict(sampled.state_dict())
    torch.manual_seed(0)
    assert not torch.allclose(sampled(X, edges), full(X, edges))
    sampled.eval()
    torch.testing.assert_close(sampled(X, edges), full(X, edges))


def test_normalized_rows_have_length_one():
    out = SAGELayer(5, 3, normalize=True).double()(
        random_features(12, 5), edges_of(random_graph(12, 0.3, seed=0)))
    torch.testing.assert_close(out.norm(dim=1), torch.ones(12, dtype=torch.float64))


def test_clean_edges():
    messy = torch.tensor([[0, 1, 0, 2], [1, 0, 1, 2]])
    assert clean_edges(messy).tolist() == [[0, 1], [1, 0]]


def test_bad_settings_are_rejected():
    with pytest.raises(ValueError):
        SAGELayer(2, 2, "median")
    with pytest.raises(ValueError):
        GraphSAGE([2, 2], fanout=0)


@pytest.mark.parametrize("aggregator", ["mean", "sum"])
def test_layer_matches_pyg(aggregator):
    SAGEConv = pytest.importorskip("torch_geometric.nn").SAGEConv
    edges, X = edges_of(random_graph(12, 0.3, seed=4)), random_features(12, 5)
    ours, ref = SAGELayer(5, 3, aggregator).double(), SAGEConv(5, 3, aggr=aggregator).double()
    with torch.no_grad():
        ref.lin_l.weight.copy_(ours.W_neigh.T)
        ref.lin_l.bias.copy_(ours.bias)
        ref.lin_r.weight.copy_(ours.W_self.T)
    torch.testing.assert_close(ours(X, edges), ref(X, edges))
