# 09. Backpropagation through a GCN

The goal is the gradient of the loss with respect to every W and b, worked out by
hand and then checked against finite differences.

## Forward pass

For layers l = 0, ..., K-1, with H_0 = X:

    Z_l = A_hat H_l W_l + b_l
    H_{l+1} = relu(Z_l)          (the last layer has no relu; S = Z_{K-1})

| Symbol | Shape |
|---|---|
| A_hat | (N, N) |
| H_l | (N, F_l) |
| W_l | (F_l, F_{l+1}) |
| b_l | (F_{l+1},) |
| Z_l | (N, F_{l+1}) |
| S, the scores | (N, C) |

## Loss

P = softmax(S) by row, shape (N, C). Only M nodes, the training mask, have labels
we may use:

    loss = -(1/M) sum over i in mask of log P[i, y_i].

## Step 1: gradient of the scores

For one node with scores s and correct class y,

    -log p_y = -s_y + log(sum over c of exp(s_c)).

The derivative with respect to s_c is -1 (only if c = y) plus
exp(s_c) / sum = p_c. With Y the one-hot labels, shape (N, C):

    delta_{K-1} = dloss/dS = (P - Y) / M    on mask rows,
                             0              on the other rows.

Shape (N, C). I write delta_l for dloss/dZ_l, which has the same shape as Z_l.

## Step 2: gradient of W

Write one entry of Z (dropping l):

    Z[i, c] = sum over j, f of A_hat[i, j] H[j, f] W[f, c] + b[c].

W[f, c] affects Z[i, c] for every node i, so the chain rule sums over i:

    dloss/dW[f, c] = sum over i of delta[i, c] (A_hat H)[i, f].

As matrices:

    dloss/dW_l = (A_hat H_l)^T delta_l = H_l^T A_hat^T delta_l
    (F_l, N)(N, N)(N, F_{l+1}) = (F_l, F_{l+1}).

This is the same shape as W_l, as it should be.

## Step 3: gradient of b

b[c] is added to every row, so

    dloss/db_l = sum over i of delta_l[i, :],     shape (F_{l+1},).

## Step 4: gradient of the layer input

H[j, f] affects Z[i, c] for every i that listens to j:

    dloss/dH[j, f] = sum over i, c of delta[i, c] A_hat[i, j] W[f, c]

    dloss/dH_l = A_hat^T delta_l W_l^T
    (N, N)(N, F_{l+1})(F_{l+1}, F_l) = (N, F_l).

The A_hat^T is the graph part. Going forward, node i collects from j. Going
backward, the error at i is sent to j along the same edge.

## Step 5: go through the relu

H_l = relu(Z_{l-1}), and the slope of relu is 1 for positive inputs and 0
otherwise, so

    delta_{l-1} = (A_hat^T delta_l W_l^T) * [Z_{l-1} > 0],     shape (N, F_l),

where * is entry by entry. Then repeat steps 2 to 5 for the layer below. At
exactly 0 relu has no derivative, and we use 0.

## Notes

- A_hat^T delta_l appears in both step 2 and step 4, so the code computes it once.
- A_hat is symmetric, so A_hat^T = A_hat and forgetting the transpose would not
  show up. One test uses D_tilde^(-1) A_tilde, which is not symmetric, to catch
  that mistake.
- Nodes without labels still affect the gradients. Their delta is 0 in the last
  layer, but A_hat^T passes error to them from labelled neighbours.

## Checking with finite differences

For one weight w and a small eps,

    dloss/dw  is about  (loss(w + eps) - loss(w - eps)) / (2 eps).

The Taylor expansion shows the error is proportional to eps^2 (for the one-sided
version it is proportional to eps). If eps is too small, rounding error takes
over, because we subtract two nearly equal numbers. With float64, eps = 1e-6 is a
good middle value. float32 has too few digits for this check.

To compare the two gradients g and n we use

    ||g - n|| / (||g|| + ||n||),

and the tests need it to be below 1e-6.
