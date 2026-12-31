import numpy as np

from .gcn import softmax


def cross_entropy(scores, labels, mask):
    s = scores[mask]
    s = s - s.max(axis=1, keepdims=True)
    log_p = s - np.log(np.exp(s).sum(axis=1, keepdims=True))
    return -log_p[np.arange(len(s)), labels[mask]].mean()


def loss_and_gradients(model, A_hat, X, labels, mask):
    if not mask.any():
        raise ValueError("mask selects no nodes, so the loss is undefined")

    scores, (inputs, pre) = model.forward(A_hat, X)
    loss = cross_entropy(scores, labels, mask)

    delta = np.zeros_like(scores)
    P = softmax(scores[mask])
    P[np.arange(len(P)), labels[mask]] -= 1.0
    delta[mask] = P / mask.sum()

    n_layers = len(model.weights)
    dW, db = [None] * n_layers, [None] * n_layers
    for l in reversed(range(n_layers)):
        back = A_hat.T @ delta
        dW[l] = inputs[l].T @ back
        db[l] = delta.sum(axis=0)
        if l > 0:
            delta = (back @ model.weights[l].T) * (pre[l - 1] > 0)
    return loss, dW, db


def train(model, A_hat, X, labels, mask, lr=0.1, steps=200):
    losses = []
    for _ in range(steps):
        loss, dW, db = loss_and_gradients(model, A_hat, X, labels, mask)
        losses.append(loss)
        for l in range(len(model.weights)):
            model.weights[l] -= lr * dW[l]
            model.biases[l] -= lr * db[l]
    return losses
