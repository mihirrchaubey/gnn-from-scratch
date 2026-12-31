import torch
from torch import nn

AGGREGATORS = ("mean", "sum", "pool")


def aggregate_sum(messages, dst, num_nodes):
    out = messages.new_zeros(num_nodes, messages.shape[1])
    return out.index_add(0, dst, messages)


def aggregate_mean(messages, dst, num_nodes):
    count = torch.bincount(dst, minlength=num_nodes).to(messages.dtype)
    return aggregate_sum(messages, dst, num_nodes) / count.clamp(min=1).unsqueeze(1)


def aggregate_max(messages, dst, num_nodes):
    out = messages.new_zeros(num_nodes, messages.shape[1])
    index = dst.unsqueeze(1).expand_as(messages)
    return out.scatter_reduce(0, index, messages, reduce="amax", include_self=False)


def sample_neighbors(edge_index, num_nodes, k, generator=None):
    src, dst = edge_index
    if len(dst) == 0:
        return edge_index
    perm = torch.randperm(len(dst), generator=generator, device=dst.device)
    perm = perm[torch.argsort(dst[perm], stable=True)]
    grouped = dst[perm]
    count = torch.bincount(grouped, minlength=num_nodes)
    start = torch.cumsum(count, 0) - count
    position = torch.arange(len(dst), device=dst.device) - start[grouped]
    return edge_index[:, perm[position < k]]


class SAGELayer(nn.Module):
    def __init__(self, in_features, out_features, aggregator="mean", normalize=False):
        super().__init__()
        if aggregator not in AGGREGATORS:
            raise ValueError(f"aggregator must be one of {AGGREGATORS}, got {aggregator!r}")
        self.aggregator = aggregator
        self.normalize = normalize
        self.W_self = nn.Parameter(torch.empty(in_features, out_features))
        self.W_neigh = nn.Parameter(torch.empty(in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.xavier_uniform_(self.W_self)
        nn.init.xavier_uniform_(self.W_neigh)
        if aggregator == "pool":
            self.pool = nn.Linear(in_features, in_features)

    def aggregate(self, H, edge_index):
        src, dst = edge_index
        if self.aggregator == "mean":
            return aggregate_mean(H[src], dst, len(H))
        if self.aggregator == "sum":
            return aggregate_sum(H[src], dst, len(H))
        return aggregate_max(torch.relu(self.pool(H))[src], dst, len(H))

    def forward(self, H, edge_index):
        Z = H @ self.W_self + self.aggregate(H, edge_index) @ self.W_neigh + self.bias
        if self.normalize:
            Z = nn.functional.normalize(Z, dim=1)
        return Z


class GraphSAGE(nn.Module):
    def __init__(self, sizes, aggregator="mean", dropout=0.0, normalize=False, fanout=None):
        super().__init__()
        if fanout is not None and fanout < 1:
            raise ValueError("fanout must be at least 1, or None for all neighbours")
        last = len(sizes) - 2
        self.layers = nn.ModuleList(
            SAGELayer(i, o, aggregator, normalize and l < last)
            for l, (i, o) in enumerate(zip(sizes[:-1], sizes[1:])))
        self.dropout = nn.Dropout(dropout)
        self.fanout = fanout

    def forward(self, X, edge_index):
        H = X
        for l, layer in enumerate(self.layers):
            edges = edge_index
            if self.training and self.fanout is not None:
                edges = sample_neighbors(edge_index, len(X), self.fanout)
            H = layer(self.dropout(H), edges)
            if l < len(self.layers) - 1:
                H = torch.relu(H)
        return H
