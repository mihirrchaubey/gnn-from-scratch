# 06. Deriving the GraphSAGE layer

GraphSAGE comes from Hamilton, Ying and Leskovec (2017). The name is short for
"sample and aggregate".

## Starting from GCN

For one node, GCN computes

    z_i = sum over j in N(i) and i itself of  h_j W / sqrt(d_tilde_i d_tilde_j).

Two things here are fixed:

1. The node itself and its neighbours share the same W. The layer cannot learn
   that a node's own features should count differently.
2. The way of combining neighbours is always the same weighted sum.

GraphSAGE changes both.

## The layer

For each node i:

    m_i = AGG({ h_j : j in N(i) })          collect from the neighbours
    z_i = [h_i, m_i] W + b                  join with own features

N(i) does not contain i here, because h_i has its own place. The paper leaves out
the bias; the code includes it, like the other layers.

| Symbol | Shape | Meaning |
|---|---|---|
| H | (N, F_in) | input features |
| M | (N, F_in) | aggregated neighbour features |
| [H, M] | (N, 2 F_in) | the two placed side by side |
| W | (2 F_in, F_out) | weights |
| b | (F_out,) | bias |
| Z | (N, F_out) | output, before the ReLU |

## Joining is the same as two weight matrices

Split W into its top and bottom halves, W_self and W_neigh, each of shape
(F_in, F_out). Block multiplication gives

    [H, M] W = H W_self + M W_neigh,     (N, F_in)(F_in, F_out) twice = (N, F_out).

The code uses this form because it avoids building the joined matrix.

## Aggregators

Neighbours have no natural order, so AGG must not depend on the order they come in.

- **mean**: m_i = (1 / d_i) sum over j in N(i) of h_j. In matrix form
  M = D^(-1) A H, shapes (N, N)(N, N)(N, F_in) = (N, F_in).
- **sum**: M = A H, shapes (N, N)(N, F_in) = (N, F_in). It keeps the number of
  neighbours, which the mean throws away, but the values grow with the degree.
- **pool**: m_i = max over j in N(i) of relu(h_j W_pool + b_pool), taken for each
  feature separately. W_pool has shape (F_in, F_in) and b_pool (F_in,). A feature
  is large if at least one neighbour has it.

The paper uses mean and pool, and also an LSTM. The LSTM depends on the order of
its inputs, so it is left out here. Sum is added so it can be compared later.

A node with no neighbours gets m_i = 0, so z_i = h_i W_self + b. For the mean this
means dividing by max(d_i, 1).

## Worked example

Use the mean on the four-node graph, with H from note 05, no bias, and

```
H = [ 1  0 ]    W_self = [ 1  0 ]    W_neigh = [ 1 -1 ]
    [ 0  1 ]             [ 0  1 ]              [ 0  1 ]
    [ 1  1 ]
    [ 2  0 ]
```

The averages, M with shape (4, 2):

- node 0 hears 1 and 2: ([0, 1] + [1, 1]) / 2 = [0.5, 1]
- node 1 hears 0 and 2: ([1, 0] + [1, 1]) / 2 = [1, 0.5]
- node 2 hears 0, 1 and 3: ([1, 0] + [0, 1] + [2, 0]) / 3 = [1, 0.3333]
- node 3 hears 2: [1, 1]

Then

```
M W_neigh = [ 0.5  0.5    ]     Z = H + M W_neigh = [ 1.5  0.5    ]
            [ 1   -0.5    ]                         [ 1    0.5    ]
            [ 1   -0.6667 ]                         [ 2    0.3333 ]
            [ 1    0      ]                         [ 3    0      ]
```

In the GCN example nodes 0 and 1 came out equal whatever W was, because their
rows in A_hat are the same. Here they are different, since each node's own
features are kept apart from the average.

## Sampling

On a big graph a node can have thousands of neighbours. GraphSAGE picks a random
set S_i of at most k neighbours and aggregates only those.

For the mean this is unbiased. If S_i has k nodes picked uniformly from the d_i
neighbours, each neighbour is picked with probability k / d_i, so

    E[(1/k) sum over j in S_i of h_j]
      = (1/k) sum over j in N(i) of (k / d_i) h_j
      = (1/d_i) sum over j in N(i) of h_j.

This is only for one linear step. After a ReLU, or for the max, the expected value
is not exactly the full result any more. The sum comes out too small by a factor
k / d_i.

With K layers and k samples each, one node needs at most 1 + k + k^2 + ... + k^K
nodes, no matter how big the graph is. The paper uses this to train in small
batches. The code here draws samples but still computes every node, because Cora
and CiteSeer fit in memory. So here sampling only adds noise during training. At
test time all neighbours are used.

The paper picks with replacement when a node has fewer than k neighbours. The code
simply keeps all of them.

## Scaling to length 1

The paper divides each output row by its length, z_i / ||z_i||. This is an option
in the code. It is not used on the last layer, since class scores between -1 and 1
would stop the softmax from ever being confident.

## New nodes

W_self and W_neigh do not depend on which nodes are in the graph, so a trained
layer works on nodes it has never seen, as long as they have features and edges.
This is called inductive learning.
