# 01. Graph fundamentals

A graph is a set of N nodes and a set of edges between them. In a graph neural
network each node also has a feature vector, and the edges say which nodes are
allowed to share information.

## The four-node graph

All the notes use this small graph so that every matrix can be checked by hand.

```
0 --- 1
 \   /
   2 --- 3
```

The edges are (0,1), (0,2), (1,2) and (2,3). They have no direction.

## Adjacency matrix

A has shape (N, N) = (4, 4). A[i, j] = 1 if there is an edge between i and j,
otherwise 0.

```
      0  1  2  3
0  [  0  1  1  0 ]
1  [  1  0  1  0 ]
2  [  1  1  0  1 ]
3  [  0  0  1  0 ]
```

Two things to notice:

- The graph is undirected, so A is symmetric.
- The diagonal is zero, because here A never contains self-loops. When a node
  needs to see itself, we add the identity and call the result A_tilde.

For a directed graph we read A[i, j] = 1 as "i receives from j". That way row i
always lists the nodes that i listens to.

## Node features

H has shape (N, F): one row per node, one column per feature.

## What A does to H

The product A H has shape (N, N)(N, F) = (N, F). Row i is

    (A H)[i] = sum over j of A[i, j] H[j] = sum of the rows of i's neighbours.

So multiplying by A means "every node adds up its neighbours' features". This is
the main operation in a GNN, and the later notes mostly change how the sum is
weighted.

Example with one feature per node, H = [1, 2, 4, 7]^T, shape (4, 1):

```
node 0: 2 + 4     = 6
node 1: 1 + 4     = 5
node 2: 1 + 2 + 7 = 10
node 3: 4         = 4
```

Node 0's own value, 1, does not appear in its result. That is the reason for
adding self-loops later.

## Walks

(A^k)[i, j] counts the walks of length k from i to j. For example
(A^2)[0, 3] = 1, because the only two-step route from 0 to 3 goes through 2.
The diagonal of A^2 gives the degrees, since going out along an edge and back is
a walk of length 2.

This matters because k layers of message passing let a node see up to k steps
away.

## Node order does not matter

The numbers 0 to 3 are only labels. If P is a permutation matrix, shape (N, N),
relabelling the nodes changes A to P A P^T and H to P H. Then

    (P A P^T)(P H) = P A (P^T P) H = P (A H),

because P^T P = I. The output is the same, only with its rows reordered. This is
called permutation equivariance, and every layer in this project is tested for it.
