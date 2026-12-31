# 03. The graph Laplacian

    L = D - A,     shape (N, N).

For the four-node graph:

```
[  2 -1 -1  0 ]
[ -1  2 -1  0 ]
[ -1 -1  3 -1 ]
[  0  0 -1  1 ]
```

Every row sums to zero, because the diagonal holds the number of -1 entries in
that row.

## What L does

Let x be one number per node, shape (N, 1). Then

    (L x)[i] = d_i x_i - sum over neighbours j of x_j
             = sum over neighbours j of (x_i - x_j).

So L compares each node with its neighbours. If all the values are equal,
L x = 0.

## The quadratic form

For an undirected graph,

    x^T L x = sum over edges (i, j) of (x_i - x_j)^2,

with each edge counted once. The shapes are (1, N)(N, N)(N, 1) = (1, 1).

Proof. Expand the right-hand side:

    sum over edges of (x_i^2 + x_j^2 - 2 x_i x_j).

Node i appears in d_i edges, so the squares add up to
sum over i of d_i x_i^2 = x^T D x. Each edge appears twice in x^T A x, as (i, j)
and (j, i), so the cross terms add up to x^T A x. The difference is
x^T (D - A) x = x^T L x.

Example: x = [1, 2, 4, 7]^T gives

    (1-2)^2 + (1-4)^2 + (2-4)^2 + (4-7)^2 = 1 + 9 + 4 + 9 = 23.

This number says how much x changes along the edges. Small means neighbours have
similar values. The Dirichlet energy, used later to measure oversmoothing, comes
from the same idea.

## Properties for undirected graphs

- **Symmetric**, since D and A both are.
- **Positive semidefinite**, since x^T L x is a sum of squares and cannot be
  negative. So all eigenvalues are at least 0.
- **0 is always an eigenvalue**, with the all-ones vector, because rows sum to 0.
- **The number of zero eigenvalues is the number of connected components.** If
  x^T L x = 0 then every term (x_i - x_j)^2 is 0, so x is constant on each
  component. There is one independent vector like that per component.

## Eigenvalues by hand

For the four-node graph the eigenvalues are 0, 1, 3 and 4:

| Eigenvalue | Eigenvector | Check on one row |
|---|---|---|
| 0 | [1, 1, 1, 1] | row 0: 2 - 1 - 1 = 0 |
| 1 | [1, 1, 0, -2] | row 3: -0 + (-2) = 1 * (-2) |
| 3 | [1, -1, 0, 0] | row 0: 2 + 1 = 3 * 1 |
| 4 | [1, 1, -3, 1] | row 2: -1 - 1 - 9 - 1 = 4 * (-3) |

They add up to 8, the trace of L. There is one zero, so the graph is connected.

## Normalised Laplacian

    L_sym = D^(-1/2) L D^(-1/2) = I - D^(-1/2) A D^(-1/2),     shape (N, N).

The second form holds when no node is isolated. The quadratic form becomes

    x^T L_sym x = sum over edges of (x_i / sqrt(d_i) - x_j / sqrt(d_j))^2.

Its eigenvalues are between 0 and 2. The upper bound comes from
(a - b)^2 <= 2 a^2 + 2 b^2: summing over the edges gives at most
2 * sum over i of d_i (x_i^2 / d_i) = 2 x^T x.

For an isolated node we set the row and column to 0. It then counts as its own
component and gives a zero eigenvalue, like it does for L.

## Link to GCN

Using A_tilde in place of A gives I - A_hat. That is the normalised Laplacian of
the graph with self-loops, so A_hat H = H - (I - A_hat) H. A GCN layer takes H and
removes some of the difference between neighbours. In other words, it smooths.
