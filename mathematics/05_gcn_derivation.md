# 05. Deriving the GCN layer

The layer from Kipf and Welling (2017) is

    H' = relu(A_hat H W + b).

| Symbol | Shape | Meaning |
|---|---|---|
| A_hat | (N, N) | normalised adjacency with self-loops |
| H | (N, F_in) | input features, one row per node |
| W | (F_in, F_out) | weights, shared by all nodes |
| b | (F_out,) | bias, added to every row |
| H' | (N, F_out) | output features |

This note shows where A_hat comes from.

## Start: a filter on the graph

L_sym = I - D^(-1/2) A D^(-1/2) is symmetric, so L_sym = U Lambda U^T, where the
columns of U, shape (N, N), are eigenvectors and Lambda, shape (N, N), is diagonal
with the eigenvalues.

For a signal x, shape (N, 1), U^T x writes x in terms of the eigenvectors. A
filter g scales each part and transforms back:

    y = U g(Lambda) U^T x,     (N, N)(N, N)(N, N)(N, 1) = (N, 1).

There are three problems. Finding U costs about N^3 operations, U is dense, and a
free filter with N parameters is tied to one particular graph.

## Step 1: use a polynomial

Take g to be a polynomial in the eigenvalues. Since U^T U = I, the middle factors
cancel and (U Lambda U^T)^k = U Lambda^k U^T, so

    U (sum over k of c_k Lambda^k) U^T = sum over k of c_k L_sym^k.

U is gone. L_sym^k only joins nodes at most k steps apart, so the filter is local.
In practice the polynomial is written with Chebyshev polynomials T_k:

    y = sum over k = 0..K of theta_k T_k(L_scaled) x,
    L_scaled = (2 / lambda_max) L_sym - I.

The scaling moves the eigenvalues into [-1, 1], where the T_k stay bounded.

## Step 2: keep only K = 1

T_0(x) = 1 and T_1(x) = x. The largest eigenvalue of L_sym is at most 2, so use
lambda_max = 2, which gives L_scaled = L_sym - I = -D^(-1/2) A D^(-1/2). Then

    y = theta_0 x - theta_1 D^(-1/2) A D^(-1/2) x.

One layer now only looks one step away. To look further, stack layers.

## Step 3: share one parameter

Set theta = theta_0 = -theta_1:

    y = theta (I + D^(-1/2) A D^(-1/2)) x.

## Step 4: the renormalisation trick

The eigenvalues of I + D^(-1/2) A D^(-1/2) = 2I - L_sym are in [0, 2]. Applying a
matrix with eigenvalue 2 again and again doubles that part each time, so deep
networks become unstable. The authors replace it:

    I + D^(-1/2) A D^(-1/2)   ->   A_hat = D_tilde^(-1/2) (A + I) D_tilde^(-1/2).

This is a replacement, not an equality. The self-loop is added before normalising
instead of after. The eigenvalues of A_hat are in (-1, 1], so repeated
multiplication cannot blow up. It can still shrink things, which is where
oversmoothing comes from (note 10).

## Step 5: many features

With F_in input features and F_out filters, theta becomes the matrix W:

    Z = A_hat H W,     (N, N)(N, F_in)(F_in, F_out) = (N, F_out).

Adding a bias and a ReLU gives the layer.

## The same thing for one node

    z_i = sum over j in N(i) and i itself of  h_j W / sqrt(d_tilde_i d_tilde_j)  + b

Here h_j is a row, shape (1, F_in), and z_i has shape (1, F_out). Each node takes
a weighted sum of its neighbours and itself. W does not depend on i or j, so the
same layer works on a graph of any size.

## Worked example

Use the four-node graph with F_in = F_out = 2 and no bias:

```
H = [ 1  0 ]      W = [ 1 -1 ]
    [ 0  1 ]          [ 0  1 ]
    [ 1  1 ]
    [ 2  0 ]
```

A_hat H, shape (4, 2), using A_hat from note 02:

- node 0: 0.3333 [1, 0] + 0.3333 [0, 1] + 0.2887 [1, 1] = [0.6220, 0.6220]
- node 1: the same, since nodes 0 and 1 have the same row in A_hat
- node 2: 0.2887 [1, 0] + 0.2887 [0, 1] + 0.25 [1, 1] + 0.3536 [2, 0] = [1.2458, 0.5387]
- node 3: 0.3536 [1, 1] + 0.5 [2, 0] = [1.3536, 0.3536]

Multiply by W. The first column stays and the second becomes (second - first):

```
Z = [ 0.6220   0      ]
    [ 0.6220   0      ]
    [ 1.2458  -0.7071 ]
    [ 1.3536  -1.0000 ]
```

ReLU then sets the negative entries to 0.

Nodes 0 and 1 started with different features but end up identical. They have the
same neighbourhood once self-loops are included, so a GCN layer cannot tell them
apart. This is a small case of smoothing.

## Relabelling the nodes

If the nodes are relabelled by P, A_hat becomes P A_hat P^T and H becomes P H:

    (P A_hat P^T)(P H) W = P (A_hat H W).

The bias and ReLU treat every row the same way, so the whole layer just reorders
its rows.
