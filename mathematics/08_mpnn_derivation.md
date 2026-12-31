# 08. Message passing neural networks

Gilmer et al. (2017) noticed that many graph networks follow the same three steps.
They called the general form a message passing neural network, or MPNN.

## The three steps

For each node i:

    m_ij = M(h_i, h_j, e_ij)               a message on every edge from j to i
    m_i  = sum over j in N(i) of m_ij      add up the messages
    h_i' = U(h_i, m_i)                     update the node

M and U are any functions we like, usually small networks. e_ij is an optional
feature vector on the edge, for example the type of a chemical bond.

The sum can be replaced by a mean or a max. It must not depend on the order of the
messages, since neighbours have no natural order.

## The layer in the code

    M(h_i, h_j, e_ij) = relu([h_i, h_j, e_ij] W_m + b_m)
    U(h_i, m_i)       = [h_i, m_i] W_u + b_u

| Symbol | Shape | Meaning |
|---|---|---|
| H | (N, F_in) | node features |
| E_attr | (E, F_e) | edge features, one row per directed edge |
| W_m | (2 F_in + F_e, F_m) | message weights |
| b_m | (F_m,) | message bias |
| messages | (E, F_m) | one row per directed edge |
| M | (N, F_m) | added up messages |
| W_u | (F_in + F_m, F_out) | update weights |
| b_u | (F_out,) | update bias |
| Z | (N, F_out) | output, before the activation |

`nn.Linear` stores its weight transposed, so in the code W_m has shape
(F_m, 2 F_in + F_e).

A node with no neighbours gets m_i = 0, so its output is U(h_i, 0), which is finite.

## Worked example

Four-node graph, H from note 05, no edge features, no biases, and

    W_m = [ -I ]      W_u = [ I  ]
          [  I ]            [ 2I ]

where I is the (2, 2) identity, so both matrices have shape (4, 2). This means

    m_ij = relu(h_j - h_i),     z_i = h_i + 2 m_i.

The features are h_0 = [1, 0], h_1 = [0, 1], h_2 = [1, 1], h_3 = [2, 0].

- node 0: relu([-1, 1]) + relu([0, 1]) = [0, 1] + [0, 1] = [0, 2]
- node 1: relu([1, -1]) + relu([1, 0]) = [1, 0] + [1, 0] = [2, 0]
- node 2: relu([0, -1]) + relu([-1, 0]) + relu([1, -1]) = [0, 0] + [0, 0] + [1, 0] = [1, 0]
- node 3: relu([-1, 1]) = [0, 1]

```
M = [ 0  2 ]     Z = H + 2 M = [ 1  4 ]
    [ 2  0 ]                   [ 4  1 ]
    [ 1  0 ]                   [ 3  1 ]
    [ 0  1 ]                   [ 2  2 ]
```

Each message says how much larger the neighbour is, feature by feature. It depends
on both ends of the edge together. GCN and GraphSAGE cannot send a message like this
in one layer, because theirs use only the sender's features, and the receiver's
features are not part of the message.

## The other layers as special cases

**GCN.** Use edges with self-loops, and let the edge feature be the entry of A_hat:

    M = A_hat[i, j] h_j W,     U = m_i + b.

**GraphSAGE.** Use the mean or the sum, and

    M = h_j,     U = h_i W_self + m_i W_neigh + b.

**GAT.** This one needs a small trick. alpha_ij depends on all the neighbours of i
because of the softmax, but M may only see one edge. So send two things: the
weighted features and the weight itself. With self-loops, and s_ij = exp(e_ij):

    M = [ s_ij h_j W,  s_ij ],     m_i = [ sum of s_ij h_j W,  sum of s_ij ].

U divides the first part by the second and adds b. That is exactly the softmax.

The tests write each of these with the `propagate` function and check that the result
is the same as the separate layer.

## Relabelling the nodes

M only sees the features of the two ends and the edge, never the node numbers. The
sum does not depend on order. U is applied to each node in the same way. So
relabelling the nodes only reorders the rows of the output, whatever M and U are.

## Readout

To predict something about a whole graph, such as a property of a molecule, the paper
adds a last step that combines all nodes:

    y = R({ h_i : all nodes i }),

for example a sum followed by a small network. The experiments here predict one label
per node, so this step is not in the code.

## Cost

A message network runs once per directed edge, not once per node. This needs
E (2 F_in + F_e) F_m operations and stores E messages of size F_m. GCN can multiply by
W once per node, so an MPNN is slower and uses more memory on the same graph. It also
has more weights, which makes overfitting easier when there are few labels.
