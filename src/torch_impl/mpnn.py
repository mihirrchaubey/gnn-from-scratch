import torch
from torch import nn

from .graphsage import aggregate_max, aggregate_mean, aggregate_sum

AGGREGATE = {"sum": aggregate_sum, "mean": aggregate_mean, "max": aggregate_max}


def propagate(H, edge_index, message, update, edge_attr=None, aggregator="sum"):
    src, dst = edge_index
    messages = message(H[dst], H[src], edge_attr)
    M = AGGREGATE[aggregator](messages, dst, len(H))
    return update(H, M)


class MPNNLayer(nn.Module):
    def __init__(self, in_features, out_features, message_features=None,
                 edge_features=0, aggregator="sum"):
        super().__init__()
        if aggregator not in AGGREGATE:
            raise ValueError(f"aggregator must be one of {tuple(AGGREGATE)}, got {aggregator!r}")
        message_features = message_features or out_features
        self.aggregator = aggregator
        self.edge_features = edge_features
        self.message_net = nn.Linear(2 * in_features + edge_features, message_features)
        self.update_net = nn.Linear(in_features + message_features, out_features)

    def message(self, h_receiver, h_sender, edge_attr):
        parts = [h_receiver, h_sender]
        if edge_attr is not None:
            parts.append(edge_attr)
        return torch.relu(self.message_net(torch.cat(parts, dim=1)))

    def update(self, H, M):
        return self.update_net(torch.cat([H, M], dim=1))

    def forward(self, H, edge_index, edge_attr=None):
        given = 0 if edge_attr is None else edge_attr.shape[1]
        if given != self.edge_features:
            raise ValueError(f"expected {self.edge_features} edge features, got {given}")
        return propagate(H, edge_index, self.message, self.update, edge_attr, self.aggregator)


class MPNN(nn.Module):
    def __init__(self, sizes, edge_features=0, aggregator="sum", dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList(
            MPNNLayer(i, o, edge_features=edge_features, aggregator=aggregator)
            for i, o in zip(sizes[:-1], sizes[1:]))
        self.dropout = nn.Dropout(dropout)

    def forward(self, X, edge_index, edge_attr=None):
        H = X
        for l, layer in enumerate(self.layers):
            H = layer(self.dropout(H), edge_index, edge_attr)
            if l < len(self.layers) - 1:
                H = torch.relu(H)
        return H
