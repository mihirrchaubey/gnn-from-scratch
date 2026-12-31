# 02. Adjacency, degree and normalisation

Every matrix in this note has shape (N, N), which is (4, 4) for the example
graph from note 01. H has shape (N, F).

## Degree matrix

The degree of a node is its number of neighbours, which is the row sum of A:

    d_i = sum over j of A[i, j],     D = diag(d_0, ..., d_{N-1}).

For the four-node graph D = diag(2, 2, 3, 1). The degrees add up to 8, twice the
number of edges, because each edge is counted once from each end.

## Why plain A is not enough

A H adds up the neighbours' features. There are two problems:

1. A node does not see its own features.
2. A node with many neighbours gets a large sum, and a node with few gets a small
   one. After several layers the difference in size keeps growing.

## Fix 1: self-loops

    A_tilde = A + I

```
[ 1  1  1  0 ]
[ 1  1  1  0 ]
[ 1  1  1  1 ]
[ 0  0  1  1 ]
```

Each degree goes up by one: D_tilde = diag(3, 3, 4, 2).

## Fix 2: divide by the degree

**Row normalisation**, D^(-1) A, divides row i by d_i, so each row sums to 1 and
the sum becomes an average. It is usually not symmetric.

**Symmetric normalisation**, D^(-1/2) A D^(-1/2), divides entry (i, j) by
sqrt(d_i d_j). It stays symmetric, so its eigenvalues are real and it has
orthogonal eigenvectors. It also makes messages from high-degree nodes weaker,
because the sender's degree is in the formula too. The rows do not sum to 1 in
general.

## A_hat by hand

GCN uses both fixes:

    A_hat = D_tilde^(-1/2) A_tilde D_tilde^(-1/2),
    A_hat[i, j] = A_tilde[i, j] / sqrt(d_tilde_i d_tilde_j).

With d_tilde = (3, 3, 4, 2):

- A_hat[0, 0] = A_hat[0, 1] = A_hat[1, 1] = 1 / sqrt(3 * 3) = 1/3
- A_hat[0, 2] = A_hat[1, 2] = 1 / sqrt(3 * 4) = 0.2887
- A_hat[2, 2] = 1 / sqrt(4 * 4) = 1/4
- A_hat[2, 3] = 1 / sqrt(4 * 2) = 0.3536
- A_hat[3, 3] = 1 / sqrt(2 * 2) = 1/2

```
[ 0.3333  0.3333  0.2887  0      ]
[ 0.3333  0.3333  0.2887  0      ]
[ 0.2887  0.2887  0.2500  0.3536 ]
[ 0       0       0.3536  0.5000 ]
```

`tests/test_normalization.py` checks the code against this matrix.

## Isolated nodes

If a node has no neighbours then d_i = 0, and d_i^(-1/2) is infinite. In code,
inf times the zeros in that row gives nan, and the nan then spreads through the
network. We define 0^(-1/2) to be 0, so the row stays zero.

With self-loops the problem goes away: d_tilde_i = 1, so A_hat[i, i] = 1 and the
node just keeps its own features.
