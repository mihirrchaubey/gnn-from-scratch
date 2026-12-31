# 07. Deriving the GAT layer

GAT comes from Velickovic et al. (2018). The idea is to let the network decide how
much each neighbour matters.

## Starting from GCN and GraphSAGE

All the layers so far can be written as

    z_i = sum over j of alpha_ij h_j W,

where alpha_ij is the weight node i gives to node j.

- GCN: alpha_ij = 1 / sqrt(d_tilde_i d_tilde_j)
- mean of the neighbours: alpha_ij = 1 / d_i

These weights come only from the degrees. They do not look at the features and are
not learned. GAT computes alpha_ij from h_i and h_j instead.

## The layer

Let N[i] be the neighbours of i together with i itself.

Step 1. Transform the features: WH = H W.

Step 2. Score each edge. Here i receives and j sends:

    e_ij = LeakyReLU( a^T [ h_i W, h_j W ] ).

LeakyReLU(x) is x for x >= 0 and 0.2 x for x < 0.

Step 3. Turn the scores into weights with a softmax over N[i] only:

    alpha_ij = exp(e_ij) / sum over k in N[i] of exp(e_ik).

Step 4. Take the weighted sum:

    z_i = sum over j in N[i] of alpha_ij h_j W + b.

| Symbol | Shape | Meaning |
|---|---|---|
| H | (N, F_in) | input features |
| W | (F_in, F_out) | weights |
| WH | (N, F_out) | transformed features |
| a | (2 F_out,) | attention vector |
| alpha | (N, N) | attention weights, 0 where there is no edge |
| b | (F_out,) | bias |
| Z | (N, F_out) | output, before the activation |

In matrix form Z = alpha H W + b, with shapes (N, N)(N, F_in)(F_in, F_out) =
(N, F_out). This is the GCN formula with alpha in place of A_hat.

## Splitting the attention vector

Split a into a_dst (first half) and a_src (second half), each of shape (F_out,):

    a^T [ h_i W, h_j W ] = a_dst . (h_i W) + a_src . (h_j W).

So we need one number per node for each role, and then one addition per edge. The
code never builds the joined vectors.

## Properties of alpha

- Each row sums to 1, because of the softmax. So z_i - b is a weighted average of the
  transformed features.
- alpha_ij = 0 if j is not in N[i], because the softmax never sees that pair.
- alpha is not symmetric in general, even on an undirected graph. Node i can care
  about j more than j cares about i.
- An isolated node has N[i] = {i}, so alpha_ii = 1 and it keeps its own transformed
  features. Nothing is divided by zero.

## Softmax without overflow

exp(1000) is too big for a float. Taking the largest score m_i in N[i] away from
every score does not change the result:

    exp(e_ij - m_i) / sum of exp(e_ik - m_i)
      = exp(-m_i) exp(e_ij) / (exp(-m_i) sum of exp(e_ik)) = alpha_ij.

After this the largest exponent is 0. Since m_i cancels out, its gradient is zero
too, so the code does not track it.

## Worked example

Four-node graph, H from note 05, W = I, no bias, one head, and

    a_dst = [-1, 0],     a_src = [0, 1].

Then a^T [h_i, h_j] = -(first feature of i) + (second feature of j). The first
features are 1, 0, 1, 2 and the second features are 0, 1, 1, 0.

Node 0, with N[0] = {0, 1, 2}:

- before LeakyReLU: -1 + 0 = -1, -1 + 1 = 0, -1 + 1 = 0
- after LeakyReLU: -0.2, 0, 0
- exp: 0.8187, 1, 1, with sum 2.8187
- alpha: 0.2905, 0.3548, 0.3548

Node 1, with N[1] = {0, 1, 2}:

- scores: 0, 1, 1
- exp: 1, 2.7183, 2.7183, with sum 6.4366
- alpha: 0.1554, 0.4223, 0.4223

Doing the same for nodes 2 and 3 gives

```
alpha = [ 0.2905  0.3548  0.3548  0      ]
        [ 0.1554  0.4223  0.4223  0      ]
        [ 0.2251  0.2749  0.2749  0.2251 ]
        [ 0       0       0.5498  0.4502 ]
```

and Z = alpha H:

```
Z = [ 0.6452  0.7095 ]
    [ 0.5777  0.8446 ]
    [ 0.9502  0.5498 ]
    [ 1.4502  0.5498 ]
```

Nodes 0 and 1 have the same N[i], and GCN gave them the same output. Here they
differ, because the score also depends on the features of the receiving node.

## Several heads

One set of weights can only focus in one way. GAT runs K independent copies, called
heads, each with its own W and a.

- In hidden layers the outputs are placed side by side: shape (N, K F_out).
- In the last layer they are averaged: shape (N, F_out), because we need one score per
  class.

The next layer after a hidden one therefore has K F_out input features.

## A limit of this layer

For a fixed i, the term a_dst . (h_i W) is the same for every neighbour, and
LeakyReLU is increasing. So the order of the scores depends only on
a_src . (h_j W). If two nodes have the same neighbours, they always rank them the
same way, within one head. The receiving node can change how strong the preference
is, but not which neighbour comes first.

In the example, node 0 gives weights 0.2905, 0.3548, 0.3548 and node 1 gives 0.1554,
0.4223, 0.4223. The sizes differ but the order is the same.

Brody, Alon and Yahav (2022) call this static attention. Their version, GATv2, applies
a after the LeakyReLU, which removes the limit. It is not implemented here.

## Cost

With E edges, counting self-loops, one head needs N F_in F_out operations for H W
and about E F_out for the scores and sums. No (N, N) matrix is ever built.
