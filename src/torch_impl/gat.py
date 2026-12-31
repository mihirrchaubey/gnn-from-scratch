import torch
from torch import nn


def add_self_loops(edge_index, num_nodes):
    loops = torch.arange(num_nodes, device=edge_index.device)
    return torch.cat([edge_index, loops.expand(2, -1)], dim=1)


def neighbour_softmax(scores, dst, num_nodes):
    index = dst.unsqueeze(1).expand_as(scores)
    size = (num_nodes, scores.shape[1])
    largest = scores.new_zeros(size).scatter_reduce(
        0, index, scores.detach(), reduce="amax", include_self=False)
    e = torch.exp(scores - largest[dst])
    total = scores.new_zeros(size).index_add(0, dst, e)
    return e / total[dst]


class GATLayer(nn.Module):
    def __init__(self, in_features, out_features, heads=1, concat=True,
                 attention_dropout=0.0, slope=0.2):
        super().__init__()
        self.heads = heads
        self.out_features = out_features
        self.concat = concat
        self.slope = slope
        self.weight = nn.Parameter(torch.empty(in_features, heads * out_features))
        self.a_src = nn.Parameter(torch.empty(heads, out_features))
        self.a_dst = nn.Parameter(torch.empty(heads, out_features))
        self.bias = nn.Parameter(torch.zeros(heads * out_features if concat else out_features))
        self.attention_dropout = nn.Dropout(attention_dropout)
        nn.init.xavier_uniform_(self.weight)
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)

    def attention(self, WH, edge_index):
        src, dst = edge_index
        score_src = (WH * self.a_src).sum(dim=-1)
        score_dst = (WH * self.a_dst).sum(dim=-1)
        scores = nn.functional.leaky_relu(score_src[src] + score_dst[dst], self.slope)
        return neighbour_softmax(scores, dst, len(WH))

    def forward(self, H, edge_index, return_attention=False):
        num_nodes = len(H)
        edges = add_self_loops(edge_index, num_nodes)
        src, dst = edges
        WH = (H @ self.weight).view(num_nodes, self.heads, self.out_features)
        alpha = self.attention(WH, edges)
        messages = WH[src] * self.attention_dropout(alpha).unsqueeze(-1)
        Z = torch.zeros_like(WH).index_add(0, dst, messages)
        Z = Z.flatten(1) if self.concat else Z.mean(dim=1)
        Z = Z + self.bias
        if return_attention:
            return Z, edges, alpha
        return Z


class GAT(nn.Module):
    def __init__(self, sizes, heads=8, output_heads=1, dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList()
        in_features = sizes[0]
        for hidden in sizes[1:-1]:
            self.layers.append(GATLayer(in_features, hidden, heads,
                                        attention_dropout=dropout))
            in_features = hidden * heads
        self.layers.append(GATLayer(in_features, sizes[-1], output_heads, concat=False,
                                    attention_dropout=dropout))
        self.dropout = nn.Dropout(dropout)

    def forward(self, X, edge_index):
        H = X
        for l, layer in enumerate(self.layers):
            H = layer(self.dropout(H), edge_index)
            if l < len(self.layers) - 1:
                H = nn.functional.elu(H)
        return H
