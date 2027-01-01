# gnn-from-scratch

**Note:Maths notes for machine learning: [math-for-ml](https://github.com/mihirrchaubey/math-for-ml)** 
**Computer Vision basic concepts reimplemented [ComputerVision](https://github.com/mihirrchaubey/ComputerVision)** 

## Experiments
**Experiments comparing these models with an MLP on homophilous and heterophilous graphs are in [when-do-gnns-help](https://github.com/mihirrchaubey/when-do-gnns-help)**

## Graphs
Graph neural networks built from basic matrix and tensor operations, with the maths
worked out in notes and checked by tests.

No ready-made GNN layers are used in the models. PyTorch Geometric appears only in the
tests, as a reference to compare outputs with.

## Where the implementations are

### NumPy

The forward and backward passes are both written by hand, with no autograd.

| File | What it contains |
|---|---|
| [graph.py](src/numpy_impl/graph.py) | adjacency matrix, degree matrix, Laplacian |
| [normalization.py](src/numpy_impl/normalization.py) | self-loops, row and symmetric normalisation, normalised Laplacian |
| [gcn.py](src/numpy_impl/gcn.py) | GCN forward pass, ReLU, softmax, weight initialisation |
| [backprop.py](src/numpy_impl/backprop.py) | cross-entropy loss, hand-derived gradients, gradient descent |

### PyTorch

The layers are written with tensor operations. PyTorch computes the gradients.

| File | What it contains |
|---|---|
| [gcn.py](src/torch_impl/gcn.py) | sparse normalised adjacency, GCN layer and model |
| [graphsage.py](src/torch_impl/graphsage.py) | mean, sum and pool aggregation, neighbour sampling, GraphSAGE layer and model |
| [gat.py](src/torch_impl/gat.py) | softmax over neighbours, multi-head attention, GAT layer and model |
| [mpnn.py](src/torch_impl/mpnn.py) | general message passing with optional edge features, MPNN layer and model |

## Maths notes

Each note gives the shape of every matrix. Most of them use the same four-node graph, so
the numbers can be checked by hand.

| Note | Topic |
|---|---|
| [01](mathematics/01_graph_fundamentals.md) | graphs, adjacency matrix, why node order does not matter |
| [02](mathematics/02_adjacency_and_degree.md) | degree, self-loops, normalisation |
| [03](mathematics/03_graph_laplacian.md) | graph Laplacian and its eigenvalues |
| [05](mathematics/05_gcn_derivation.md) | GCN, starting from filters on a graph |
| [06](mathematics/06_graphsage_derivation.md) | GraphSAGE, aggregators and sampling |
| [07](mathematics/07_gat_derivation.md) | GAT and attention weights |
| [08](mathematics/08_mpnn_derivation.md) | message passing, with GCN, GraphSAGE and GAT as special cases |
| [09](mathematics/09_backpropagation.md) | backpropagation through a GCN |

## Tests

The tests are in [tests](tests). They check that:

- the matrices and layer outputs match the examples worked by hand
- the hand-derived gradients match finite differences
- the NumPy and PyTorch GCN give the same outputs and gradients for the same weights
- relabelling the nodes only reorders the output, for every layer
- GAT attention weights sum to 1 over each node and its neighbours, and are 0 elsewhere
- isolated nodes never give inf or nan
- GCN, GraphSAGE (mean and sum) and GAT layers match PyTorch Geometric

## Setup

Developed with Python 3.13.

```bash
git clone https://github.com/mihirrchaubey/gnn-from-scratch.git
cd gnn-from-scratch
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
```

## Papers

- Kipf and Welling (2017), [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907)
- Hamilton, Ying and Leskovec (2017), [Inductive Representation Learning on Large Graphs](https://arxiv.org/abs/1706.02216)
- Velickovic et al. (2018), [Graph Attention Networks](https://arxiv.org/abs/1710.10903)
- Gilmer et al. (2017), [Neural Message Passing for Quantum Chemistry](https://arxiv.org/abs/1704.01212)

