import numpy as np


def relu(Z):
    return np.maximum(Z, 0.0)


def softmax(Z):
    e = np.exp(Z - Z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def glorot(fan_in, fan_out, rng):
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=(fan_in, fan_out))


def gcn_layer(A_hat, H, W, b):
    return A_hat @ (H @ W) + b


class GCN:
    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        self.weights = [glorot(i, o, rng) for i, o in zip(sizes[:-1], sizes[1:])]
        self.biases = [np.zeros(o) for o in sizes[1:]]

    def forward(self, A_hat, X):
        H = X
        inputs, pre = [], []
        last = len(self.weights) - 1
        for l, (W, b) in enumerate(zip(self.weights, self.biases)):
            inputs.append(H)
            Z = gcn_layer(A_hat, H, W, b)
            pre.append(Z)
            H = Z if l == last else relu(Z)
        return H, (inputs, pre)

    def predict(self, A_hat, X):
        return self.forward(A_hat, X)[0].argmax(axis=1)
