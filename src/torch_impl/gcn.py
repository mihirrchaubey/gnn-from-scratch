import torch
from torch import nn


def clean_edges(edge_index):
    keep = edge_index[0] != edge_index[1]
    return torch.unique(edge_index[:, keep], dim=1)


def gcn_normalize(edge_index, num_nodes, dtype=torch.float32):
    src, dst = clean_edges(edge_index)
    loops = torch.arange(num_nodes, device=edge_index.device)
    row, col = torch.cat([dst, loops]), torch.cat([src, loops])
    idx = torch.stack([row, col])

    ones = torch.ones(idx.shape[1], dtype=dtype, device=idx.device)
    deg = torch.zeros(num_nodes, dtype=dtype, device=idx.device).index_add_(0, row, ones)
    s = deg.pow(-0.5)
    return torch.sparse_coo_tensor(idx, s[row] * s[col], (num_nodes, num_nodes),
                                   check_invariants=True).coalesce()


class GCNLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, A_hat, H):
        return A_hat @ (H @ self.weight) + self.bias


class GCN(nn.Module):
    def __init__(self, sizes, dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList(
            GCNLayer(i, o) for i, o in zip(sizes[:-1], sizes[1:]))
        self.dropout = nn.Dropout(dropout)

    def forward(self, A_hat, X):
        H = X
        for l, layer in enumerate(self.layers):
            H = layer(A_hat, self.dropout(H))
            if l < len(self.layers) - 1:
                H = torch.relu(H)
        return H
